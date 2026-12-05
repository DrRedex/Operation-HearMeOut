"""Stage 8 verification: ``live_spotter.py`` streaming engine end-to-end.

Builds a real ``model_a.onnx`` from scratch inside a temporary directory,
then drives a realistic continuous 30 FPS multi-segment replay stream
through :class:`LiveSpotter` and asserts the debounce engine's contract:

* initial IDLE rest -> 0 events
* clean sign (40 frames) -> exactly 1 event, with cooldown + re-arm
  duplicate suppression during a 90-frame held sign
* 2-frame glitch burst inside IDLE -> 0 events (min_streak rejection)
* re-arm after returning to IDLE -> exactly 1 event again
* NaN/Inf frames are rejected cleanly (ValueError), never a false event
* per-frame ONNX latency mean/p95/max all < 33 ms

The ONNX model is calibrated on ``headless-sim`` personal data (Stage 7
pipeline, 5 classes + IDLE, 25 takes per class). Calibration uses
``frames_per_take=100`` (covers every window alignment the 90-frame
stream hold exposes) plus a *contiguous ramp* augmentation: 30-frame
windows that mix a contiguous block of sign frames with a contiguous
block of IDLE frames (the exact structure real pre/post-sign rest and
stream transitions produce) are labeled IDLE below a sign-frame
threshold and with the sign gloss above it. Without this, the overfit
GRU confidently mislabels unseen mixtures and the debounce machine
cannot be exercised on spurious-event-free input.

Run: ``python -m model_a.verify_stage8``
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_a.calibrate import run_calibration
from model_a.dataset import ClipRecord, load_manifest_clips
from model_a.export_onnx import export_checkpoint_to_onnx, predict_with_onnx
from model_a.features import load_label_map
from model_a.live_spotter import LiveSpotter, SpotEvent, SpotterConfig
from model_a.model import SignSpotterBiGRU
from model_a.record_calibration import (
    raw_to_features,
    record_session,
    simulate_take,
)

HERE = Path(__file__).resolve().parent
SEED = 42
SUBJECT = "verify8"
SESSION = "STAGE8"
CLASSES = ["IDLE", "HELLO", "THANK_YOU", "HELP", "WATER"]
TAKES_PER_CLASS = 25
FRAMES_PER_TAKE = 100  # every window alignment of the 90-frame hold is seen
FPS = 30.0
WINDOW = 30

# Contiguous-ramp augmentation (see module docstring).
IDLE_K = (4, 10, 16, 20, 22)  # sign frames in a 30-frame window -> IDLE
SIGN_K = (26, 28, 29)         # sign frames in a 30-frame window -> sign
RAW_KEYS = (
    "left_hand_xy", "right_hand_xy", "left_present", "right_present",
    "left_imu", "right_imu", "semg_rms",
)

EXPECTED_EMISSIONS = ["HELLO", "THANK_YOU", "HELP", "HELLO"]
MAX_ALLOWED_LATENCY_MS = 33.0


def _clip_len(c: ClipRecord) -> int:
    for key in RAW_KEYS:
        arr = getattr(c, key)
        if arr is not None:
            return int(np.asarray(arr).shape[0])
    return 0


def _ramp(k: int, orientation: str, sign_c: ClipRecord, idle_c: ClipRecord,
          s_sign: int, s_idle: int) -> dict:
    """30-frame raw-modal ramp: ``entry`` = idle-then-sign, ``exit`` =
    sign-then-idle. Presence masks are ANDed."""
    fields = {}
    for key in RAW_KEYS:
        a = getattr(sign_c, key)
        b = getattr(idle_c, key)
        if a is None or b is None:
            fields[key] = None
            continue
        a = np.asarray(a)[s_sign: s_sign + k]
        b = np.asarray(b)[s_idle: s_idle + (WINDOW - k)]
        if key.endswith("present"):
            lo = a.astype(bool) if k else np.zeros(0, dtype=bool)
            hi = b.astype(bool) if (WINDOW - k) else np.zeros(0, dtype=bool)
            fields[key] = np.concatenate(
                [hi, lo] if orientation == "entry" else [lo, hi]
            )
        else:
            fields[key] = np.concatenate(
                [b, a] if orientation == "entry" else [a, b]
            ).astype(np.float32)
    return fields


def augment_manifest_with_ramps(manifest_path: Path,
                                label_to_id: dict, total_start_idx: int,
                                seed: int = SEED) -> tuple[int, dict]:
    """Append contiguous-ramp takes (labeled IDLE/sign) to the manifest.

    Returns ``(added, per_class_counts)``. The ramp windows are exactly
    the mixture structure the live stream produces at sign boundaries.
    """
    with open(manifest_path) as f:
        manifest = json.load(f)
    clips = load_manifest_clips(manifest_path)
    by_gloss: dict[str, list[ClipRecord]] = {}
    for c in clips:
        by_gloss.setdefault(c.gloss, []).append(c)
    idle_clips = by_gloss["IDLE"]

    rng = np.random.default_rng(seed + 1000)
    added = 0
    counts = Counter()
    idx = total_start_idx
    for c in clips:
        if c.gloss == "IDLE":
            continue
        for k in IDLE_K + SIGN_K:
            idle_c = idle_clips[int(rng.integers(0, len(idle_clips)))]
            t = _clip_len(c)
            s_sign = int(rng.integers(0, t - k + 1))
            s_idle = int(rng.integers(0, t - k + 1))
            for orientation in ("entry", "exit"):
                fields = _ramp(k, orientation, c, idle_c, s_sign, s_idle)
                gloss = "IDLE" if k in IDLE_K else c.gloss
                npz_path = manifest_path.parent / f"take_{idx:04d}.npz"
                np.savez(
                    npz_path,
                    label_id=int(label_to_id[gloss]),
                    gloss=gloss,
                    subject_id=SUBJECT,
                    session_id=SESSION,
                    fps=float(FPS),
                    **{key: v for key, v in fields.items() if v is not None},
                )
                manifest["clips"].append({
                    "clip_id": f"{SUBJECT}_{SESSION}_blend_{idx:04d}",
                    "subject_id": SUBJECT,
                    "session_id": SESSION,
                    "gloss": gloss,
                    "npz_path": npz_path.name,
                })
                counts[gloss] += 1
                added += 1
                idx += 1
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return added, dict(counts)


def build_replay_stream() -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """Deterministic 649-frame stream (21.6 s at 30 FPS) with layout:

    1. IDLE rest 90        -> no events
    2. HELLO 40            -> exactly 1 HELLO
    3. IDLE gap 75         -> no events
    4. THANK_YOU hold 90   -> exactly 1 THANK_YOU (cooldown + re-arm latch)
    5. IDLE gap 75         -> no events
    6. HELP glitch 2       -> no events (min_streak=4 spike rejection)
    7. IDLE 2              -> no events
    8. HELP 40             -> exactly 1 HELP
    9. IDLE gap 75         -> no events
    10. HELLO 40           -> exactly 1 HELLO (re-arm after IDLE)
    11. IDLE tail 120      -> no events

    Take ids are drawn from the calibration range [0, 25) so every window
    is in-distribution (engine correctness, not cross-take generalization).
    """
    take_ctr = 0
    segments: list[tuple[str, int, int]] = []

    def seg(gloss: str, label_id: int, frames: int) -> np.ndarray:
        nonlocal take_ctr
        raw = simulate_take(gloss, label_id, frames, FPS, take_ctr, SEED)
        take_ctr += 1
        return raw_to_features(raw, frames, FPS)

    plan = [
        ("IDLE", 0, 90),        # 1
        ("HELLO", 1, 40),       # 2
        ("IDLE", 0, 75),        # 3
        ("THANK_YOU", 4, 90),   # 4
        ("IDLE", 0, 75),        # 5
        ("HELP", 8, 2),         # 6
        ("IDLE", 0, 2),         # 7
        ("HELP", 8, 40),        # 8
        ("IDLE", 0, 75),        # 9
        ("HELLO", 1, 40),       # 10
        ("IDLE", 0, 120),       # 11
    ]
    frames = []
    start = 0
    for gloss, label_id, n in plan:
        frames.append(seg(gloss, label_id, n))
        segments.append((gloss, start, start + n))
        start += n
    return np.concatenate(frames, axis=0), segments


def main() -> dict:
    t_run0 = time.time()
    print("=" * 72)
    print("model_a/verify_stage8 — LiveSpotter streaming engine verification")
    print("=" * 72)

    label_to_id, id_to_label = load_label_map(HERE / "labels.json")
    assert label_to_id["IDLE"] == 0, f"IDLE must be class 0, got {label_to_id['IDLE']}"

    with tempfile.TemporaryDirectory(prefix="verify_stage8_") as tmp_str:
        tmp = Path(tmp_str)
        base = HERE / "checkpoints" / "best_model.pt"
        cal_cp = tmp / "calibrated_model.pt"
        onnx_path = tmp / "model_a.onnx"

        # --- 1. record headless-sim personal takes ----------------------- #
        print(f"[1/7] recording {len(CLASSES)} classes x {TAKES_PER_CLASS} "
              f"takes x {FRAMES_PER_TAKE} frames (headless-sim, seed {SEED})")
        rec = record_session(
            SUBJECT, SESSION, tmp / "rec", CLASSES, TAKES_PER_CLASS,
            FRAMES_PER_TAKE, FPS, "headless-sim", label_to_id, id_to_label,
            seed=SEED,
        )
        assert rec["total_takes"] == len(CLASSES) * TAKES_PER_CLASS
        for gloss in CLASSES:
            assert rec["per_class_takes"][gloss] == TAKES_PER_CLASS, (
                f"{gloss}: {rec['per_class_takes'][gloss]} takes"
            )
        print(f"      {rec['total_takes']} takes recorded -> "
              f"{rec['output_dir']}")

        manifest_path = Path(rec["manifest_path"])
        clips = load_manifest_clips(manifest_path)
        assert len(clips) == rec["total_takes"]
        for c in clips:
            wins = None
            for key in ("left_hand_xy", "right_hand_xy", "left_imu",
                        "right_imu", "semg_rms"):
                arr = getattr(c, key)
                if arr is not None:
                    wins = int(np.asarray(arr).shape[0])
                    break
            assert wins == FRAMES_PER_TAKE
        print(f"      manifest: {len(clips)} clips load cleanly, "
              f"{FRAMES_PER_TAKE} frames each")

        # Validate the recorded take feature layout (T, 104) float32 finite.
        with np.load(manifest_path.parent / "take_0000.npz",
                     allow_pickle=False) as lz:
            sample_feat = lz["features"]
        assert sample_feat.shape == (FRAMES_PER_TAKE, 104)
        assert sample_feat.dtype == np.float32
        assert np.isfinite(sample_feat).all()

        # --- 2. contiguous-ramp augmentation ----------------------------- #
        print("[2/7] augmenting manifest with contiguous IDLE<->sign "
              "ramp takes")
        added, blend_counts = augment_manifest_with_ramps(
            manifest_path, label_to_id, rec["total_takes"], seed=SEED)
        n_clips_total = len(load_manifest_clips(manifest_path))
        print(f"      +{added} ramp takes (IDLE={blend_counts['IDLE']}, "
              f"sign={sum(v for k, v in blend_counts.items() if k != 'IDLE')}); "
              f"total clips {n_clips_total}")

        # --- 3. calibrate (stride 1 -> every window alignment) ------------ #
        print("[3/7] calibrating (stride=1, epochs=10) ...")
        cal = run_calibration(
            base, manifest_path, label_to_id, cal_cp,
            window_size=WINDOW, stride=1, epochs=10, seed=SEED,
        )
        print(f"      baseline val acc {cal['baseline_val_accuracy']:.4f} -> "
              f"calibrated val acc {cal['val_accuracy']:.4f} "
              f"(train windows {cal['num_train_windows']}, "
              f"val windows {cal['num_val_windows']})")
        assert cal["val_accuracy"] > cal["baseline_val_accuracy"], (
            "calibration must improve over the uncalibrated baseline"
        )
        assert cal["val_accuracy"] >= 0.95

        # --- 4. ONNX export + torch/onnx parity --------------------------- #
        print(f"[4/7] exporting ONNX -> {onnx_path.name}")
        export_checkpoint_to_onnx(cal_cp, onnx_path)

        state = torch.load(cal_cp, map_location="cpu", weights_only=True)
        model = SignSpotterBiGRU(
            in_features=int(state["in_features"]),
            num_classes=int(state["num_classes"]),
            hidden_size=int(state["hidden_size"]),
            dropout=float(state["dropout"]),
            pool_mode=state["pool_mode"],
        )
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"      SignSpotterBiGRU params: {n_params:,} "
              f"({'PASS' if n_params < 500_000 else 'FAIL'})")
        assert n_params < 500_000

        x = np.random.default_rng(7).standard_normal(
            (1, WINDOW, int(state["in_features"])), dtype=np.float32)
        torch_logits = model(torch.from_numpy(x)).detach().numpy()
        onnx_preds = predict_with_onnx(onnx_path, x, id_to_label)
        onnx_logits = np.stack([p["logits"] for p in onnx_preds])
        max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
        print(f"      ONNX parity max|torch - onnx| = {max_diff:.3e} "
              f"({'PASS' if max_diff < 1e-4 else 'FAIL'})")
        assert max_diff < 1e-4

        # --- 5. replay stream through LiveSpotter -------------------------- #
        print("[5/7] replaying 649-frame stream through LiveSpotter")
        frames, segments = build_replay_stream()
        print(f"      stream frames {frames.shape[0]} "
              f"({frames.shape[0] / FPS:.1f} s at {FPS} Hz)")

        spotter = LiveSpotter(onnx_path, config=SpotterConfig(
            conf_threshold=0.75, min_streak=4, cooldown_frames=15,
            rearm_on_idle=True,
        ))
        events: list[SpotEvent] = []
        for i, fr in enumerate(frames):
            ev = spotter.process_frame(fr, timestamp_s=i / FPS)
            if isinstance(ev, SpotEvent):
                events.append(ev)

        print(f"      active providers: {spotter.active_providers}")
        print(f"      emitted events ({len(events)}):")
        for ev in events:
            print(f"        frame={ev.frame_idx:4d} t={ev.timestamp_s:6.2f}s "
                  f"{ev.gloss:<10} conf={ev.conf:.3f} "
                  f"lat={ev.latency_ms:.2f}ms")

        summary = spotter.summary()
        lat = summary["latency"]
        print(f"      latency: mean={lat['mean_ms']:.2f}ms "
              f"p95={lat['p95_ms']:.2f}ms max={lat['max_ms']:.2f}ms "
              f"(n={lat['n']})")
        print(f"      effective FPS: {summary['effective_fps']:.1f}")
        assert summary["active_providers"], "no active ONNX providers"
        assert lat["max_ms"] < MAX_ALLOWED_LATENCY_MS

        # --- 6. assertions on the emitted sequence -------------------------- #
        emitted = [ev.gloss for ev in events]
        print("[6/7] asserting emitted gloss sequence ...")
        print(f"      emitted: {emitted}")
        assert emitted == EXPECTED_EMISSIONS, (
            f"expected {EXPECTED_EMISSIONS}, got {emitted}"
        )
        assert "IDLE" not in emitted, "IDLE must never be emitted"

        # Each event must land inside its expected segment window.
        # Plan entries (0-based) that carry an expected event:
        #   HELLO@plan[1], THANK_YOU@plan[3], HELP@plan[7], HELLO@plan[9]
        plan_starts = [s for _, s, _ in segments]
        target = [
            ("HELLO", plan_starts[1]),
            ("THANK_YOU", plan_starts[3]),
            ("HELP", plan_starts[7]),
            ("HELLO", plan_starts[9]),
        ]
        for ev, (g, s) in zip(events, target):
            assert ev.gloss == g
            assert s <= ev.frame_idx < s + 40, (
                f"event {ev.gloss} at frame {ev.frame_idx} outside "
                f"[{s}, {s + 40})"
            )

        # No duplicate triggers: exactly one event per target segment.
        counts = Counter(emitted)
        assert counts["HELLO"] == 2 and counts["THANK_YOU"] == 1 and \
            counts["HELP"] == 1, f"unexpected per-gloss counts: {dict(counts)}"

        # --- 7. NaN/Inf input guard ----------------------------------------- #
        print("[7/7] NaN/Inf input guard ...")
        s2 = LiveSpotter(onnx_path, config=SpotterConfig())
        for _ in range(WINDOW):  # prime the ring buffer
            s2.process_frame(frames[_])
        bad = frames[0].copy().astype(np.float32)
        bad[3] = np.nan
        raised = False
        try:
            s2.process_frame(bad)
        except ValueError:
            raised = True
        assert raised, "NaN frame must raise ValueError"
        bad2 = frames[0].copy().astype(np.float32)
        bad2[100] = np.inf
        raised = False
        try:
            s2.process_frame(bad2)
        except ValueError:
            raised = True
        assert raised, "Inf frame must raise ValueError"
        # A fresh spotter still works normally after rejected frames.
        s3 = LiveSpotter(onnx_path, config=SpotterConfig())
        fired = []
        for i, fr in enumerate(frames[WINDOW: WINDOW + 60]):
            ev = s3.process_frame(fr, timestamp_s=(i + WINDOW) / FPS)
            if isinstance(ev, SpotEvent):
                fired.append(ev)
        assert fired == [], f"no events expected from an all-IDLE prefix, got {fired}"
        print("      NaN/Inf frames rejected with ValueError; engine still "
              "functional")

    total_s = time.time() - t_run0
    print("-" * 72)
    print(f"verify_stage8 PASSED in {total_s:.1f}s — emitted "
          f"{emitted}, latency max {lat['max_ms']:.2f}ms, "
          f"providers {spotter.active_providers}")
    return {
        "emitted": emitted,
        "events": [vars(e) for e in events],
        "latency_ms": lat,
        "effective_fps": summary["effective_fps"],
        "providers": spotter.active_providers,
        "params": n_params,
        "onnx_parity_max_diff": max_diff,
        "cal_val_accuracy": cal["val_accuracy"],
        "elapsed_s": total_s,
    }


if __name__ == "__main__":
    main()
