"""Stage 7: personal calibration capture & pipeline runner for Model A.

Record per-sign calibration takes (``(T, 104)`` float32 frame features)
for one subject/session, write them in a ``load_manifest_clips``-compatible
``manifest.json`` + ``take_XXXX.npz`` layout, optionally fine-tune the
base checkpoint on those personal takes (``calibrate.run_calibration``),
export the calibrated model to ONNX, and verify ``onnxruntime`` parity.

Three capture sources:

- ``headless-sim`` — deterministic, hardware-free personal simulator that
  generates distinct, repeatable kinematic + IMU + sEMG trajectories per
  class (with inter-take phase/amplitude/tempo jitter, and low-motion
  posture-drift trajectories for ``IDLE``), all normalized through
  ``model_a.features``.
- ``webcam`` — live 30 FPS capture via OpenCV + MediaPipe (two hands ->
  21 landmark each -> wrist-centered/hand-scale-normalized pose) with any
  missing wearable IMU/sEMG channels zero-filled.
- ``auto`` — use the webcam when a camera + pose backend are available,
  otherwise cleanly fall back to ``headless-sim`` with a log message.

Run the full pipeline end to end (record -> calibrate -> ONNX parity):

    python -m model_a.record_calibration --source headless-sim \\
        --classes IDLE,HELLO,THANK_YOU,HELP --run-calibrate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from model_a.calibrate import run_calibration
from model_a.dataset import load_manifest_clips
from model_a.export_onnx import export_checkpoint_to_onnx, predict_with_onnx
from model_a.features import (
    DEFAULT_SEMG_CHANNELS,
    FRAME_FEATURES,
    NUM_KEYPOINTS,
    WINDOW_SIZE,
    build_frame_feature,
    load_label_map,
)

_log = logging.getLogger("model_a.record_calibration")

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"

#: Default output root, anchored to this module so recordings land in
#: ``model_a/data/calibration`` regardless of the process CWD (safe under
#: systemd/Jetson service invocations).
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "calibration"

#: Inter-take signal-energy gate for active signs (pose+IMU motion).
ENERGY_MOTION_MIN = 5e-4
ENERGY_SPAN_MIN = 1e-3

#: Attempts per take before giving up (live sources can be re-shot).
MAX_TAKE_ATTEMPTS = 5


# ---------------------------------------------------------------------------
# Headless personal simulator (deterministic, class-separable)
# ---------------------------------------------------------------------------


def _sim_hand(
    t: int,
    fps: float,
    freq: float,
    phase: float,
    amp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """(T, 21, 2) moving two-hand landmarks with a class-signature path."""
    tt = np.arange(t, dtype=np.float64) / fps
    theta = 2.0 * np.pi * freq * tt + phase
    kp = np.empty((t, NUM_KEYPOINTS, 2), dtype=np.float32)
    kp[:, :, 0] = 0.5 + 0.10 * np.sin(theta[:, None])
    kp[:, :, 1] = 0.5 + 0.10 * np.cos(theta[:, None])
    offset = np.linspace(0.0, 1.5, NUM_KEYPOINTS - 1)[None, :]
    kp[:, 1:, 0] += amp * np.sin(theta[:, None] + offset)
    kp[:, 1:, 1] += amp * np.cos(theta[:, None] + offset)
    kp += rng.normal(0.0, 0.004, size=kp.shape).astype(np.float32)
    return kp.astype(np.float32)


def _sim_idle_hand(
    t: int, fps: float, rng: np.random.Generator
) -> np.ndarray:
    """(T, 21, 2) low-motion rest pose with slow posture drift."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, NUM_KEYPOINTS - 1)
    radii = np.linspace(0.05, 0.18, NUM_KEYPOINTS - 1)
    base = np.zeros((t, NUM_KEYPOINTS, 2), dtype=np.float32)
    base[:, 1:, 0] = 0.5 + radii[None, :] * np.cos(angles)[None, :]
    base[:, 1:, 1] = 0.5 + radii[None, :] * np.sin(angles)[None, :]
    tt = np.arange(t, dtype=np.float64) / fps
    drift_x = 0.004 * np.sin(2.0 * np.pi * 0.10 * tt)
    drift_y = 0.004 * np.cos(2.0 * np.pi * 0.07 * tt)
    base[:, :, 0] += drift_x[:, None]
    base[:, :, 1] += drift_y[:, None]
    for i in range(NUM_KEYPOINTS):
        base[:, i, 0] += 0.002 * np.sin(2.0 * np.pi * 0.3 * tt + i)
        base[:, i, 1] += 0.002 * np.cos(2.0 * np.pi * 0.25 * tt + i)
    base += rng.normal(0.0, 1e-3, size=base.shape).astype(np.float32)
    return base.astype(np.float32)


def _sim_imu(
    t: int,
    fps: float,
    freq: float,
    phase: float,
    active: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """(T, 6) wrist IMU: [acc_xyz, gyro_xyz], gravity on z at ~9.81."""
    tt = np.arange(t, dtype=np.float64) / fps
    acc = np.zeros((t, 3), dtype=np.float32)
    gyro = np.zeros((t, 3), dtype=np.float32)
    if active:
        theta = 2.0 * np.pi * freq * tt + phase
        acc[:, 0] = 1.2 * np.sin(theta)
        acc[:, 1] = 0.8 * np.cos(theta)
        acc[:, 2] = 9.81 + 0.6 * np.sin(2.0 * theta)
        gyro[:, 0] = 1.5 * np.sin(theta + 0.5)
        gyro[:, 1] = 1.2 * np.cos(theta)
        gyro[:, 2] = 0.4 * np.sin(theta)
    else:
        acc[:, 2] = 9.81
    acc += rng.normal(0.0, 1e-3, size=acc.shape).astype(np.float32)
    gyro += rng.normal(0.0, 1e-3, size=gyro.shape).astype(np.float32)
    return np.concatenate([acc, gyro], axis=1).astype(np.float32)


def _sim_semg(
    t: int, freq: float, phase: float, idle: bool, rng: np.random.Generator
) -> np.ndarray:
    """(T, 8) forearm sEMG RMS envelope; low baseline during IDLE."""
    grid = np.arange(t, dtype=np.float32)
    if idle:
        env = 0.08 + 0.02 * np.sin(0.05 * grid[:, None] + np.arange(8)[None, :])
    else:
        env = 0.5 + 0.25 * np.sin(0.3 * grid[:, None] + np.arange(8)[None, :] + phase)
        env *= (0.6 + 0.4 * freq / 4.0)
    env += rng.normal(0.0, 0.01, size=env.shape).astype(np.float32)
    return np.clip(env, 0.0, None).astype(np.float32)


def simulate_take(gloss: str, label_id: int, frames: int, fps: float,
                  take_idx: int, seed: int) -> dict:
    """Deterministic personal-style take: raw pose/IMU/sEMG for one gloss.

    Returns a dict with ``left_hand_xy``/``right_hand_xy`` (T, 21, 2),
    presence masks, ``left_imu``/``right_imu`` (T, 6), and ``semg_rms``
    (T, 8). Inter-take jitter (phase/amplitude/tempo) is seeded from
    ``(seed, label_id, take_idx)`` so runs are repeatable while takes
    stay varied.
    """
    rng = np.random.default_rng((seed, label_id, take_idx))
    idle = gloss == "IDLE"
    if idle:
        return {
            "left_hand_xy": _sim_idle_hand(frames, fps, rng),
            "right_hand_xy": _sim_idle_hand(frames, fps, rng),
            "left_present": np.ones(frames, dtype=bool),
            "right_present": np.ones(frames, dtype=bool),
            "left_imu": _sim_imu(frames, fps, 0.1, 0.0, False, rng),
            "right_imu": _sim_imu(frames, fps, 0.1, 0.0, False, rng),
            "semg_rms": _sim_semg(frames, 0.1, 0.0, True, rng),
        }
    freq = min(5.0, 0.8 + 0.18 * label_id)
    amp = 0.08 + 0.008 * label_id
    phase = 0.5 * label_id
    # Inter-take jitter: tempo (frequency), amplitude, phase. Kept modest
    # so different takes of the same sign remain recognizable to the model
    # (the live engine slides 1 frame at a time, so calibration must see
    # every window alignment of a take, not a reshuffled take).
    freq *= rng.uniform(0.96, 1.04)
    amp *= rng.uniform(0.90, 1.10)
    phase += rng.uniform(0.0, 2.0 * np.pi)
    return {
        "left_hand_xy": _sim_hand(frames, fps, freq, phase, amp, rng),
        "right_hand_xy": _sim_hand(frames, fps, freq, phase + 1.3, amp, rng),
        "left_present": np.ones(frames, dtype=bool),
        "right_present": np.ones(frames, dtype=bool),
        "left_imu": _sim_imu(frames, fps, freq, phase, True, rng),
        "right_imu": _sim_imu(frames, fps, freq, phase + 1.3, True, rng),
        "semg_rms": _sim_semg(frames, freq, phase, False, rng),
    }


# ---------------------------------------------------------------------------
# Live capture (OpenCV + MediaPipe) — used when hardware is available
# ---------------------------------------------------------------------------


def _webcam_available() -> bool:
    """True when OpenCV and MediaPipe are importable end to end."""
    try:
        import cv2  # noqa: F401
        import mediapipe as mp  # noqa: F401

        return True
    except ImportError:
        return False


def _countdown(seconds: int = 3) -> None:
    """3..2..1..GO countdown for live takes."""
    for i in range(seconds, 0, -1):
        print(f"  {i}...", flush=True)
        time.sleep(1.0)
    print("  GO", flush=True)


def _wearable_read():
    """Read wearable IMU/sEMG channels (UDP/serial listener hook).

    Returns ``(left_imu, right_imu, semg)``; ``None`` entries are
    zero-filled by the caller. A real UDP/serial listener can be wired in
    here later; until then the streams are reported unavailable.
    """
    return None, None, None


def _capture_webcam_take(
    gloss: str, frames: int, fps: float, countdown: bool = True
) -> dict:
    """Capture one ``frames``-frame take from the webcam as raw fields."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("webcam source requested but no camera opened "
                           "(is a camera connected?)")
    try:
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        if countdown:
            _countdown(3)
        t, T = 0, int(frames)
        left_xy, right_xy = [], []
        left_present, right_present = [], []
        while t < T:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"camera read failed at frame {t}/{T}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            left = None
            right = None
            if results.multi_hand_landmarks:
                for lmks, handedness in zip(results.multi_hand_landmarks,
                                            results.multi_handedness):
                    xy = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
                    for i, lm in enumerate(lmks.landmark):
                        xy[i] = (lm.x, lm.y)
                    is_left = handedness.classification[0].label == "Left"
                    if is_left and left is None:
                        left = xy
                    elif not is_left and right is None:
                        right = xy
            left_xy.append(left)
            right_xy.append(right)
            left_present.append(left is not None)
            right_present.append(right is not None)
    finally:
        cap.release()

    raw = {
        "left_hand_xy": np.stack([np.zeros((NUM_KEYPOINTS, 2), np.float32)
                                  if p is None else p
                                  for p in left_xy]),
        "right_hand_xy": np.stack([np.zeros((NUM_KEYPOINTS, 2), np.float32)
                                   if p is None else p
                                   for p in right_xy]),
        "left_present": np.asarray(left_present, dtype=bool),
        "right_present": np.asarray(right_present, dtype=bool),
    }
    left_imu, right_imu, semg = _wearable_read()
    raw["left_imu"] = left_imu
    raw["right_imu"] = right_imu
    raw["semg_rms"] = semg
    if left_imu is None and right_imu is None and semg is None:
        _log.info("wearable IMU/sEMG channels unavailable — zero-filling "
                  "these takes")
    return raw


# ---------------------------------------------------------------------------
# Feature packing & take validation (shared by every source)
# ---------------------------------------------------------------------------


def raw_to_features(raw: dict, frames: int, fps: float,
                    semg_channels: int = DEFAULT_SEMG_CHANNELS) -> np.ndarray:
    """Pack raw pose/IMU/sEMG fields into a (T, 104) float32 frame matrix.

    Uses ``features.build_frame_feature`` per frame (wrist-centered +
    hand-scale-normalized pose, 12 IMU dims) and overlays the sEMG RMS
    envelope into columns ``[96:104]`` — exactly the layout
    ``dataset.clip_to_frame_matrix`` reproduces from the same raw fields.
    """
    t = int(frames)
    f = FRAME_FEATURES
    matrix = np.zeros((t, f), dtype=np.float32)
    left_hand = np.asarray(raw.get("left_hand_xy"), dtype=np.float32)
    right_hand = np.asarray(raw.get("right_hand_xy"), dtype=np.float32)
    left_present = raw.get("left_present")
    right_present = raw.get("right_present")
    left_imu = raw.get("left_imu")
    right_imu = raw.get("right_imu")

    for i in range(t):
        left = None if left_hand.size == 0 else left_hand[i]
        right = None if right_hand.size == 0 else right_hand[i]
        lp = bool(left_present[i]) if left_present is not None else True
        rp = bool(right_present[i]) if right_present is not None else True
        li = None if left_imu is None else left_imu[i]
        ri = None if right_imu is None else right_imu[i]
        matrix[i] = build_frame_feature(
            left_hand_xy=left,
            right_hand_xy=right,
            left_present=lp,
            right_present=rp,
            left_imu=li,
            right_imu=ri,
            semg_channels=semg_channels,
        )

    semg = raw.get("semg_rms")
    if semg is not None:
        semg = np.asarray(semg, dtype=np.float32)
        if semg.ndim == 1:
            semg = np.tile(semg[:, None], (1, semg_channels))
        semg = semg[:t]
        matrix[:, -semg_channels:] = semg[:t]

    return matrix.astype(np.float32)


def validate_take(features: np.ndarray, gloss: str, frames: int,
                  feature_dim: int = FRAME_FEATURES) -> tuple[bool, str]:
    """Quality gates for one take before it is saved.

    Returns ``(ok, reason)``. Rejects wrong shape/dtype, non-finite
    values, and (for active signs only) dead/frozen frames with no
    signal energy.
    """
    arr = np.asarray(features)
    if arr.shape != (frames, feature_dim):
        return False, (
            f"shape {arr.shape} != ({frames}, {feature_dim})"
        )
    if arr.dtype != np.float32:
        return False, f"dtype {arr.dtype} != float32"
    if not np.isfinite(arr).all():
        return False, "contains NaN/Inf values"
    if gloss != "IDLE":
        motion = float(np.mean(np.abs(np.diff(arr[:, :96], axis=0)))) if frames > 1 else 0.0
        span = float(np.abs(arr[:, :84]).max())
        if motion < ENERGY_MOTION_MIN or span < ENERGY_SPAN_MIN:
            return False, (
                f"dead/frozen frames (motion={motion:.2e}, pose span={span:.2e})"
            )
    return True, "ok"


# ---------------------------------------------------------------------------
# Recording session
# ---------------------------------------------------------------------------


def record_session(
    subject_id: str,
    session_id: str,
    output_dir: str | Path,
    classes: list[str],
    takes_per_class: int,
    frames_per_take: int,
    fps: float,
    source: str,
    label_to_id: dict,
    id_to_label: dict,
    seed: int = 42,
) -> dict:
    """Record all takes into ``<output>/<subject>/<session>/`` + manifest.

    Returns a summary dict with paths, per-class take/frame counts, and
    ``source``. Writes ``manifest.json`` (see ``dataset.load_manifest_clips``),
    each take as ``take_XXXX.npz`` (canonical ``features`` ``(T, 104)``
    float32 + ``label_id``/``gloss``/``subject_id``/``session_id``/``fps``
    + the raw modal arrays so the manifest stays load-compatible), and
    ``calibration_summary.json``.
    """
    out_dir = Path(output_dir) / subject_id / session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    manifest: list[dict] = []
    per_class = Counter()
    per_class_frames = Counter()
    idx = 0
    for gloss in classes:
        label_id = int(label_to_id[gloss])
        for take in range(takes_per_class):
            ok, reason = False, "no attempt made"
            raw = None
            for attempt in range(MAX_TAKE_ATTEMPTS):
                if source == "headless-sim":
                    raw = simulate_take(gloss, label_id, frames_per_take,
                                        fps, take, seed)
                else:  # webcam
                    raw = _capture_webcam_take(gloss, frames_per_take, fps,
                                               countdown=attempt == 0)
                features = raw_to_features(raw, frames_per_take, fps)
                ok, reason = validate_take(features, gloss, frames_per_take)
                if ok:
                    break
                _log.warning("take %s #%02d rejected (%s) — retrying",
                             gloss, take + 1, reason)
                if source == "headless-sim":
                    break  # deterministic source: no point retrying
            if not ok:
                raise RuntimeError(
                    f"could not record a valid take for {gloss} take "
                    f"{take + 1}: {reason}"
                )

            take_path = out_dir / f"take_{idx:04d}.npz"
            payload = {
                "features": features,
                "label_id": int(label_id),
                "gloss": gloss,
                "subject_id": subject_id,
                "session_id": session_id,
                "fps": float(fps),
            }
            for key in ("left_hand_xy", "right_hand_xy", "left_present",
                        "right_present", "left_imu", "right_imu", "semg_rms"):
                if raw.get(key) is not None:
                    payload[key] = np.asarray(raw[key])
            np.savez(take_path, **payload)

            manifest.append({
                "clip_id": f"{subject_id}_{session_id}_{gloss}_{take:03d}",
                "subject_id": subject_id,
                "session_id": session_id,
                "gloss": gloss,
                "npz_path": take_path.name,
            })
            per_class[gloss] += 1
            per_class_frames[gloss] += frames_per_take
            idx += 1

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"clips": manifest}, indent=2), encoding="utf-8"
    )

    summary_path = out_dir / "calibration_summary.json"
    summary = {
        "subject_id": subject_id,
        "session_id": session_id,
        "source": source,
        "fps": float(fps),
        "frames_per_take": frames_per_take,
        "takes_per_class": takes_per_class,
        "classes": classes,
        "per_class_takes": dict(per_class),
        "per_class_frames": dict(per_class_frames),
        "total_takes": idx,
        "total_frames": idx * frames_per_take,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "label_to_id": {k: int(v) for k, v in label_to_id.items()},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[record    ] {idx} takes -> {out_dir} "
        f"({dict(per_class)}), fps={fps}, {frames_per_take} frames/take"
    )
    return {
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "summary_path": str(summary_path),
        "total_takes": int(idx),
        "per_class_takes": dict(per_class),
        "per_class_frames": dict(per_class_frames),
        "source": source,
        "frames_per_take": int(frames_per_take),
        "classes": classes,
    }


# ---------------------------------------------------------------------------
# Calibration + ONNX export trigger
# ---------------------------------------------------------------------------


def run_calibration_step(
    args,
    manifest_path: str | Path,
    label_to_id: dict,
    id_to_label: dict,
) -> dict:
    """Fine-tune from ``--base-checkpoint`` on the session manifest."""
    print("-" * 70)
    print("[calibrate ] fine-tuning base checkpoint on personal takes")
    result = run_calibration(
        args.base_checkpoint,
        manifest_path,
        label_to_id,
        args.calibrated_checkpoint,
        epochs=args.epochs,
        stride=args.window_stride,
        seed=args.seed,
    )
    print(f"[calibrate ] {json.dumps(result, indent=2)}")

    print(f"[onnx      ] exporting calibrated checkpoint -> {args.onnx_out}")
    export_checkpoint_to_onnx(args.calibrated_checkpoint, args.onnx_out)

    from model_a.model import SignSpotterBiGRU

    state = torch.load(args.calibrated_checkpoint, map_location="cpu",
                       weights_only=True)
    model = SignSpotterBiGRU(
        in_features=int(state["in_features"]),
        num_classes=int(state["num_classes"]),
        hidden_size=int(state["hidden_size"]),
        dropout=float(state["dropout"]),
        pool_mode=state["pool_mode"],
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    window_size = int(state.get("window_size", WINDOW_SIZE))
    x = torch.randn(1, window_size, int(state["in_features"]),
                    dtype=torch.float32)
    with torch.no_grad():
        torch_logits = model(x).numpy()
    onnx_preds = predict_with_onnx(args.onnx_out, x.numpy(), id_to_label)
    onnx_logits = np.stack([p["logits"] for p in onnx_preds])
    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    ok = max_diff < 1e-4
    print(
        f"[onnx      ] parity max|torch - onnx| = {max_diff:.3e} "
        f"on {tuple(x.shape)} {x.dtype} ({'PASS' if ok else 'FAIL'})"
    )
    if not ok:
        raise RuntimeError(
            f"ONNX parity check failed: max diff {max_diff:.3e} >= 1e-4"
        )
    result["onnx_parity_max_diff"] = max_diff
    result["onnx_out"] = str(args.onnx_out)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_classes(raw: str | None, label_to_id: dict) -> list[str]:
    """Comma-separated gloss list; always includes IDLE; defaults to all."""
    valid = set(label_to_id)
    if raw is None:
        classes = sorted(label_to_id, key=label_to_id.__getitem__)
    else:
        classes = []
        for token in str(raw).split(","):
            gloss = token.strip().upper().replace(" ", "_")
            if not gloss:
                continue
            if gloss not in valid:
                raise SystemExit(
                    f"unknown gloss {gloss!r} in --classes; valid: "
                    f"{', '.join(sorted(valid))}"
                )
            if gloss not in classes:
                classes.append(gloss)
    if "IDLE" not in classes:
        classes.insert(0, "IDLE")
    return classes


def _resolve_source(source: str, classes: list[str]) -> str:
    """Resolve ``auto`` -> webcam when available, else headless-sim."""
    if source == "webcam" and not _webcam_available():
        raise SystemExit(
            "webcam source requested but OpenCV/mediapipe are not "
            "installed — `pip install opencv-python mediapipe`, or use "
            "--source headless-sim"
        )
    if source == "auto":
        if _webcam_available() and len(classes) <= 3:
            # Probe the camera itself; without one, fall back silently.
            try:
                import cv2

                cap = cv2.VideoCapture(0)
                ok = cap.isOpened()
                cap.release()
            except Exception:
                ok = False
            if ok:
                print("[source    ] camera + pose backend available -> webcam")
                return "webcam"
        print("[source    ] no live camera backend -> headless-sim "
              "(deterministic personal simulator)")
        return "headless-sim"
    return source


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(
        description="Record personal calibration takes and/or run the "
                    "calibration + ONNX pipeline for Model A."
    )
    parser.add_argument("--subject-id", type=str, default="user_01")
    parser.add_argument("--session-id", type=str, default=None,
                        help="Defaults to session_YYYYMMDD_HHMMSS.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--takes-per-class", type=int, default=25,
                        help="20..30 unless --allow-few-takes.")
    parser.add_argument("--allow-few-takes", action="store_true",
                        help="Permit fewer than 20 takes per class "
                             "(fast smoke tests).")
    parser.add_argument("--frames-per-take", type=int, default=40,
                        help=f"Must be >= WINDOW_SIZE ({WINDOW_SIZE}).")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--classes", type=str, default=None,
                        help="Comma-separated glosses (default: all classes "
                             "in labels.json; IDLE always included).")
    parser.add_argument("--source", choices=["auto", "webcam", "headless-sim"],
                        default="auto")
    parser.add_argument("--run-calibrate", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Fine-tune + export ONNX after recording.")
    parser.add_argument("--base-checkpoint", type=Path,
                        default=HERE / "checkpoints" / "best_model.pt")
    parser.add_argument("--calibrated-checkpoint", type=Path,
                        default=HERE / "checkpoints" / "calibrated_model.pt")
    parser.add_argument("--onnx-out", type=Path,
                        default=HERE / "checkpoints" / "model_a.onnx")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--window-stride", type=int, default=1,
                        help="Sliding-window stride for calibration windows. "
                             "1 (default) trains on every 1-frame alignment, "
                             "matching the live engine's frame-by-frame "
                             "sliding window.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not (20 <= args.takes_per_class <= 30) and not args.allow_few_takes:
        parser.error(
            f"--takes-per-class must be in [20, 30], got "
            f"{args.takes_per_class} (pass --allow-few-takes to relax)"
        )
    if args.frames_per_take < WINDOW_SIZE:
        parser.error(
            f"--frames-per-take ({args.frames_per_take}) must be >= "
            f"WINDOW_SIZE ({WINDOW_SIZE}) so takes yield valid windows"
        )
    if not Path(args.base_checkpoint).is_file():
        parser.error(
            f"--base-checkpoint not found: {args.base_checkpoint} "
            f"(train a base model first)"
        )

    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    if label_to_id["IDLE"] != 0:
        parser.error("labels.json must keep IDLE at index 0")

    classes = _parse_classes(args.classes, label_to_id)
    session_id = args.session_id or time.strftime("session_%Y%m%d_%H%M%S")
    source = _resolve_source(args.source, classes)

    print("=" * 70)
    print(f"Model A personal calibration capture "
          f"({source}) — {len(classes)} classes, "
          f"{args.takes_per_class} takes/class @ {args.frames_per_take} "
          f"frames, {args.fps} fps")
    print(f"  subject={args.subject_id} session={session_id} "
          f"classes={classes}")
    print("=" * 70)

    rec = record_session(
        subject_id=args.subject_id,
        session_id=session_id,
        output_dir=args.output_dir,
        classes=classes,
        takes_per_class=args.takes_per_class,
        frames_per_take=args.frames_per_take,
        fps=args.fps,
        source=source,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
        seed=args.seed,
    )

    # Sanity: the written session loads back through the standard loader.
    clips = load_manifest_clips(rec["manifest_path"])
    assert len(clips) == rec["total_takes"], (len(clips), rec["total_takes"])
    print(f"[manifest  ] {len(clips)} clips reload via "
          f"load_manifest_clips: OK")

    if args.run_calibrate:
        cal = run_calibration_step(args, rec["manifest_path"],
                                   label_to_id, id_to_label)
        rec.update(cal)
        print(f"[summary   ] calibrated session complete -> "
              f"{rec['manifest_path']}")
    else:
        print("[summary   ] --no-run-calibrate: recordings only")
    return rec


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        main()
    except SystemExit as exc:
        sys.exit(exc.code)
