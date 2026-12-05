"""Stage 6 verification for Model A: The Sign Spotter.

Run with (either works):

    python model_a/verify_stage6.py
    python -m model_a.verify_stage6

Generates realistic temporary fixtures on disk for both raw-format
dataset adapters, then verifies the full Stage 6 pipeline end to end:

- ``model_a/labels.json`` is expanded to 67 contiguous classes with
  ``"IDLE": 0`` at index 0 and ``31 <= N <= 67``,
- ``parse_sigma_asl_dir`` parses SIGMA-ASL clips (JSON / NPZ / NPY,
  multiple signers + sessions, 25 Hz & 60 Hz source FPS, pose +
  dual-wrist IMU, low-motion rest tails) into sign + IDLE ClipRecords
  with subject/session populated,
- ``parse_ninapro_dir`` parses NinaPro ``.mat`` and ``.npz`` 200 Hz
  recordings (10 EMG channels -> first 8, ``restimulus`` with rest +
  mapped + unmapped movements, ``acc``) into RMS-envelope ClipRecords,
- combined records -> ``extract_sliding_windows`` -> ``group_safe_split``
  -> ``SignWindowDataset`` + ``DataLoader``, with a real forward +
  backward pass through ``SignSpotterBiGRU`` (< 500K params).

Prints real measured counts, shapes, class distributions, parameter
count, and loss values — nothing is fabricated.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# Direct-script bootstrap: ``python model_a/verify_stage6.py`` runs with
# ``sys.path[0] == model_a/``; put the repo root on the path so the
# package-absolute imports below resolve. Skipped when run via ``-m``
# (the CWD is already on ``sys.path``) or imported as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_a.dataset import (
    SignWindowDataset,
    extract_sliding_windows,
    group_safe_split,
    parse_ninapro_dir,
    parse_sigma_asl_dir,
)
from model_a.features import (
    FRAME_FEATURES,
    WINDOW_SIZE,
    load_label_map,
)
from model_a.model import build_model_a, count_parameters
from model_a.train import make_data_loaders

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"

F = FRAME_FEATURES  # 104
WINDOW = WINDOW_SIZE  # 30
PARAM_BUDGET = 500_000

SIGMA_GLOSSES = ["HELLO", "THANK_YOU", "WATER", "HELP"]
NINA_MOVEMENT_MAP = {1: "HELLO", 2: "THANK_YOU"}
NINA_SCHEDULE = [  # (restimulus, rerepetition, duration_s)
    (0, 0, 3.0),    # rest (pre)
    (1, 1, 2.5),    # HELLO
    (0, 0, 2.0),    # rest
    (2, 1, 2.5),    # THANK_YOU
    (0, 0, 4.0),    # rest
    (99, 1, 2.0),   # unmapped movement -> must be ignored
    (0, 0, 2.0),    # rest (post)
]
IDLE_KP_VEL_MAX = 0.01
IDLE_IMU_DA_MAX = 0.05


# ---------------------------------------------------------------------------
# SIGMA-ASL fixture generation
# ---------------------------------------------------------------------------


def _relaxed_hand(t: int, rng) -> np.ndarray:
    """Static spread-hand pose (T, 21, 2) with tiny jitter."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, 20)
    radii = np.linspace(0.05, 0.18, 20)
    xy = np.zeros((t, 21, 2), dtype=np.float32)
    xy[:, 1:, 0] = 0.5 + radii[None, :] * np.cos(angles)[None, :]
    xy[:, 1:, 1] = 0.5 + radii[None, :] * np.sin(angles)[None, :]
    xy[:, 0] = (0.5, 0.5)
    return (xy + rng.normal(0.0, 1e-3, size=xy.shape)).astype(np.float32)


def _hand_frames(
    t: int, src_fps: float, freq: float, phase: float, rng
) -> np.ndarray:
    """Two-hand signing path: (T, 21, 2) moving hand landmarks."""
    tt = np.arange(t) / src_fps
    theta = 2.0 * np.pi * freq * tt + phase
    kp = np.empty((t, 21, 2), dtype=np.float32)
    kp[:, :, 0] = 0.5 + 0.10 * np.sin(theta[:, None])
    kp[:, :, 1] = 0.5 + 0.10 * np.cos(theta[:, None])
    offset = np.linspace(0.0, 1.5, 20)[None, :]
    kp[:, 1:, 0] += 0.15 * np.sin(theta[:, None] + offset)
    kp[:, 1:, 1] += 0.15 * np.cos(theta[:, None] + offset)
    return (kp + rng.normal(0.0, 0.005, size=kp.shape)).astype(np.float32)


def _imu_stream(
    t: int, src_fps: float, active: bool, freq: float, phase: float, rng
) -> np.ndarray:
    """Wrist IMU (T, 6): [acc_xyz, gyro_xyz]; gravity on z rests at 9.81."""
    tt = np.arange(t) / src_fps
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
    acc = (acc + rng.normal(0.0, 1e-3, size=acc.shape)).astype(np.float32)
    gyro = (gyro + rng.normal(0.0, 1e-3, size=gyro.shape)).astype(np.float32)
    return np.concatenate([acc, gyro], axis=1).astype(np.float32)


def _sigma_clip(src_fps: float, gloss_idx: int, rng) -> dict:
    """One SIGMA-ASL clip: rest tail + signing + rest tail, dual-wrist IMU."""
    n_pre = round(1.5 * src_fps)
    n_sign = round(3.0 * src_fps)
    n_post = round(1.5 * src_fps)
    freq = 1.5 + 0.5 * gloss_idx
    phase = 0.7 * gloss_idx

    left = np.concatenate(
        [_relaxed_hand(n_pre, rng), _hand_frames(n_sign, src_fps, freq, phase, rng),
         _relaxed_hand(n_post, rng)], axis=0)
    right = np.concatenate(
        [_relaxed_hand(n_pre, rng),
         _hand_frames(n_sign, src_fps, freq, phase + 1.3, rng),
         _relaxed_hand(n_post, rng)], axis=0)
    left_imu = np.concatenate(
        [_imu_stream(n_pre, src_fps, False, freq, phase, rng),
         _imu_stream(n_sign, src_fps, True, freq, phase, rng),
         _imu_stream(n_post, src_fps, False, freq, phase, rng)], axis=0)
    right_imu = np.concatenate(
        [_imu_stream(n_pre, src_fps, False, freq, phase + 1.3, rng),
         _imu_stream(n_sign, src_fps, True, freq, phase + 1.3, rng),
         _imu_stream(n_post, src_fps, False, freq, phase + 1.3, rng)], axis=0)
    return {
        "keypoints": np.concatenate([left, right], axis=1),  # (T, 42, 2)
        "left_imu": left_imu,
        "right_imu": right_imu,
        "fps": float(src_fps),
    }


def make_sigma_fixtures(root: Path, rng) -> list[Path]:
    """Write SIGMA-ASL clips (JSON/NPZ/NPY mix) and return their paths."""
    written: list[Path] = []
    for s in range(4):
        subject = f"S{s + 1:02d}"
        for ses, session in enumerate("AB"):
            for gi, gloss in enumerate(SIGMA_GLOSSES):
                src_fps = 60.0 if (s + ses + gi) % 2 else 25.0
                clip = _sigma_clip(src_fps, gi, rng)
                clip_dir = root / subject / session
                clip_dir.mkdir(parents=True, exist_ok=True)
                stem = f"clip_{s + 1:02d}{session.lower()}_{gloss.lower()}_{gi}"
                fmt = (s + ses + gi) % 3
                if fmt == 0:  # JSON clip (arrays + metadata in one document)
                    path = clip_dir / f"{stem}.json"
                    payload = {
                        "keypoints": clip["keypoints"].tolist(),
                        "left_imu": clip["left_imu"].tolist(),
                        "right_imu": clip["right_imu"].tolist(),
                        "gloss": gloss,
                        "signer_id": subject,
                        "session_id": session,
                        "fps": clip["fps"],
                    }
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(payload, f)
                    written.append(path)
                elif fmt == 1:  # NPZ clip + sibling JSON annotation
                    path = clip_dir / f"{stem}.npz"
                    with open(clip_dir / f"{stem}.json", "w", encoding="utf-8") as f:
                        json.dump({
                            "gloss": gloss,
                            "signer_id": subject,
                            "session_id": session,
                            "fps": clip["fps"],
                        }, f)
                    np.savez(
                        path,
                        keypoints=clip["keypoints"],
                        left_imu=clip["left_imu"],
                        right_imu=clip["right_imu"],
                    )
                    written.append(path)
                else:  # NPY keypoint stream + sibling JSON (arrays + metadata)
                    path = clip_dir / f"{stem}.npy"
                    with open(clip_dir / f"{stem}.json", "w", encoding="utf-8") as f:
                        json.dump({
                            "gloss": gloss,
                            "signer_id": subject,
                            "session_id": session,
                            "fps": clip["fps"],
                            "left_imu": clip["left_imu"].tolist(),
                            "right_imu": clip["right_imu"].tolist(),
                        }, f)
                    np.save(path, clip["keypoints"])
                    written.append(path)
    # One extra clip with an out-of-vocabulary gloss (skip / map-to-IDLE path).
    spock_dir = root / "S01" / "A"
    spock = _sigma_clip(60.0, 1, rng)
    with open(spock_dir / "clip_spock.json", "w", encoding="utf-8") as f:
        json.dump({
            "keypoints": spock["keypoints"].tolist(),
            "left_imu": spock["left_imu"].tolist(),
            "right_imu": spock["right_imu"].tolist(),
            "gloss": "SPOCK",
            "signer_id": "S01",
            "session_id": "A",
            "fps": 60.0,
        }, f)
    written.append(spock_dir / "clip_spock.json")
    return written


# ---------------------------------------------------------------------------
# NinaPro fixture generation
# ---------------------------------------------------------------------------


def _ninapro_recording(rng) -> dict:
    """One NinaPro recording at 200 Hz: 10 EMG channels + acc + labels."""
    fs = 200.0
    t_total = round(sum(dur for *_rest, dur in NINA_SCHEDULE) * fs)
    stim = np.zeros(t_total, dtype=np.int64)
    rep = np.zeros(t_total, dtype=np.int64)
    env = np.zeros(t_total, dtype=np.float64)
    idx = 0
    for stim_val, rep_val, dur in NINA_SCHEDULE:
        n = max(1, round(dur * fs))
        stim[idx: idx + n] = stim_val
        rep[idx: idx + n] = rep_val
        env[idx: idx + n] = 0.05 if stim_val == 0 else 1.0
        idx += n

    emg = np.empty((t_total, 10), dtype=np.float32)
    for c in range(10):
        base = rng.normal(0.0, 0.4, t_total)
        burst = env * (0.8 + 0.15 * c) * rng.normal(0.0, 1.0, t_total)
        emg[:, c] = base + burst

    tt = np.arange(t_total) / fs
    mover = env > 0.1
    acc = np.zeros((t_total, 3), dtype=np.float32)
    acc[:, 0] = np.where(mover, 1.0 * np.sin(2 * np.pi * 1.2 * tt), 0.0)
    acc[:, 1] = np.where(mover, 0.6 * np.cos(2 * np.pi * 1.2 * tt), 0.0)
    acc[:, 2] = 9.81 + np.where(mover, 0.3 * np.sin(2 * np.pi * 2.0 * tt), 0.0)
    acc = (acc + rng.normal(0.0, 1e-2, size=acc.shape)).astype(np.float32)
    return {"emg": emg, "restimulus": stim, "rerepetition": rep, "acc": acc}


def make_ninapro_fixtures(root: Path, rng) -> list[Path]:
    """Write NinaPro .mat + .npz recordings (3 subjects) and return paths."""
    try:
        from scipy.io import savemat
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scipy is required to write .mat fixtures") from exc

    written: list[Path] = []
    for s in range(1, 4):
        rec = _ninapro_recording(rng)
        subj_dir = root / f"S{s}"
        subj_dir.mkdir(parents=True, exist_ok=True)

        mat_path = subj_dir / f"trial_{s}_mat.mat"
        savemat(
            mat_path,
            {
                "emg": rec["emg"],
                "restimulus": rec["restimulus"],
                "rerepetition": rec["rerepetition"],
                "acc": rec["acc"],
                "subject": np.array([[s]], dtype=np.int64),
                "emg_fs": np.array([[200.0]]),
            },
            do_compression=False,
        )
        written.append(mat_path)

        npz_path = subj_dir / f"trial_{s}_npz.npz"
        np.savez(
            npz_path,
            emg=rec["emg"],
            restimulus=rec["restimulus"],
            rerepetition=rec["rerepetition"],
            acc=rec["acc"],
            subject=np.int32(s),
            emg_fs=200.0,
        )
        written.append(npz_path)
    return written


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_labels() -> int:
    """Label-map assertions; returns num_classes N."""
    raw = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    raw_lti = raw["label_to_id"]
    raw_itl = raw["id_to_label"]
    n = len(raw_lti)
    assert raw_lti["IDLE"] == 0, "IDLE must stay at index 0"
    assert set(raw_lti.values()) == set(range(n)), (
        "label_to_id ids must be contiguous 0..N-1"
    )
    assert set(raw_itl.keys()) == {str(i) for i in range(n)}, (
        "id_to_label must hold string keys '0'..'N-1'"
    )
    for i in range(n):
        assert raw_lti[raw_itl[str(i)]] == i, f"id_to_label round-trip failed at {i}"
    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    assert len(label_to_id) == n and set(label_to_id.values()) == set(range(n))
    assert {id_to_label[i] for i in range(n)} == set(raw_lti)
    assert 31 <= n <= 67, f"N={n} outside the allowed [31, 67] range"
    print(f"[labels    ] N={n} classes, IDLE at index 0, ids 0..{n - 1} contiguous")
    print(f"             first: IDLE(0), HELLO(1) ... last: {id_to_label[n - 1]}({n - 1})")
    return n


def main():
    print("=" * 70)
    print("Model A Stage 6 verification: raw adapters + shared-vocabulary pipeline")
    print("=" * 70)

    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    n = check_labels()
    assert label_to_id["IDLE"] == 0

    tmp_root = Path(tempfile.mkdtemp(prefix="modela_stage6_"))
    try:
        rng = np.random.default_rng(1234)
        sigma_dir = tmp_root / "sigma"
        sigma_files = make_sigma_fixtures(sigma_dir, rng)
        ninapro_dir = tmp_root / "ninapro"
        ninapro_files = make_ninapro_fixtures(ninapro_dir, rng)
        print(f"[fixtures  ] SIGMA: {len(sigma_files)} clips "
              f"(json+npz+npy, 4 signers x 2 sessions, 25/60 Hz) | "
              f"NinaPro: {len(ninapro_files)} files (3 subjects, .mat + .npz)")

        # --- SIGMA-ASL parser ------------------------------------------
        sigma_clips = parse_sigma_asl_dir(sigma_dir, label_to_id)
        sigma_by_gloss = Counter(c.gloss for c in sigma_clips)
        sigma_subjects = {c.subject_id for c in sigma_clips}
        sigma_sessions = {c.session_id for c in sigma_clips}
        assert sigma_subjects == {"S01", "S02", "S03", "S04"}
        assert sigma_sessions == {"A", "B"}
        assert sigma_by_gloss["IDLE"] > 0, "no IDLE samples were generated"
        assert set(sigma_by_gloss) <= set(label_to_id) | {"IDLE"}, (
            f"unmapped gloss leaked into SIGMA records: {set(sigma_by_gloss)}"
        )
        # The out-of-vocabulary clip is skipped (no sign record at that id).
        assert not any(c.clip_id == "S01_A_clip_spock" for c in sigma_clips)
        sign_files = {c.clip_id for c in sigma_clips if "__idle_" not in c.clip_id}
        assert len(sign_files) == 4 * 2 * 4, f"expected 32 sign clips, got {len(sign_files)}"
        # Resampling: every signed clip should sit at ~30 fps (6 s -> ~180).
        lens = []
        for c in sigma_clips:
            if "__idle_" not in c.clip_id:
                assert c.left_hand_xy is not None, c.clip_id
                lens.append(c.left_hand_xy.shape[0])
        assert all(abs(L - 180) <= 2 for L in lens), f"sign clip lengths off 30 Hz: {Counter(lens)}"
        print(f"[sigma     ] {len(sigma_clips)} records | subjects={sorted(sigma_subjects)} "
              f"sessions={sorted(sigma_sessions)}")
        print(f"             gloss mix: {dict(sigma_by_gloss)}")
        print(f"             sign clip lengths @30Hz: {sorted(set(lens))} frames")

        # include_unmapped_as_idle must recover the SPOCK clip as IDLE.
        sigma_idle = parse_sigma_asl_dir(
            sigma_dir, label_to_id, include_unmapped_as_idle=True
        )
        assert any(c.clip_id == "S01_A_clip_spock" and c.gloss == "IDLE" for c in sigma_idle)
        print("[sigma     ] include_unmapped_as_idle=True maps SPOCK clip -> IDLE")

        # --- NinaPro parser --------------------------------------------
        nina_clips = parse_ninapro_dir(
            ninapro_dir, label_to_id, movement_map=NINA_MOVEMENT_MAP
        )
        nina_by_gloss = Counter(c.gloss for c in nina_clips)
        assert set(nina_by_gloss) <= {"IDLE", "HELLO", "THANK_YOU"}
        assert nina_by_gloss["HELLO"] == 3 * 2, nina_by_gloss
        assert nina_by_gloss["THANK_YOU"] == 3 * 2, nina_by_gloss
        assert nina_by_gloss["IDLE"] == 3 * 2 * 4, nina_by_gloss  # 4 rest runs/file
        nina_subjects = {c.subject_id for c in nina_clips}
        assert nina_subjects == {"S1", "S2", "S3"}
        # .mat and .npz both parsed (session stems carry the format).
        formats = {"_mat" if c.session_id.endswith("_mat") else "_npz" for c in nina_clips}
        assert formats == {"_mat", "_npz"}, formats
        print(f"[ninapro   ] {len(nina_clips)} records | subjects={sorted(nina_subjects)}")
        print(f"             gloss mix: {dict(nina_by_gloss)} | formats: {formats}")

        # --- Combine, windows, split -------------------------------------
        all_clips = sigma_clips + nina_clips
        all_samples = []
        for clip in all_clips:
            all_samples.extend(
                extract_sliding_windows(
                    clip, label_to_id, window_size=WINDOW, stride=10
                )
            )
        assert all_samples, "no windows produced from combined fixtures"
        all_labels = [s["label"] for s in all_samples]
        label_counts = Counter(all_labels)
        assert set(label_counts) <= set(range(n))
        assert 0 in label_counts and len(label_counts) > 1, (
            "both IDLE (0) and a non-IDLE class must be present"
        )
        print(f"[windows   ] {len(all_samples)} windows across "
              f"{len(Counter(s['clip_id'] for s in all_samples))} clip records | "
              f"classes present: {sorted(label_counts)}")

        train, val, test = group_safe_split(
            all_samples, val_ratio=0.15, test_ratio=0.15,
            group_by="subject_id", seed=42,
        )

        def group_key(s):
            return s["group_id"]

        def assert_no_overlap(a, b, name):
            ta = {s["subject_id"] for s in a}
            tb = {s["subject_id"] for s in b}
            ga = {group_key(s) for s in a}
            gb = {group_key(s) for s in b}
            assert not (ta & tb), f"subject overlap {name}: {ta & tb}"
            assert not (ga & gb), f"group (subject:session) overlap {name}: {ga & gb}"

        assert_no_overlap(train, val, "train|val")
        assert_no_overlap(train, test, "train|test")
        assert_no_overlap(val, test, "val|test")
        assert train and val and test
        print(f"[split     ] train={len(train)} | val={len(val)} | test={len(test)} | "
              f"train subjects={len({s['subject_id'] for s in train})}")

        # --- Dataset + DataLoader ----------------------------------------
        ds = SignWindowDataset(all_samples, window_size=WINDOW)
        assert len(ds) == len(all_samples)
        loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
        observed = Counter()
        for xb, yb in loader:
            assert xb.shape[1:] == (WINDOW, F), xb.shape
            assert xb.dtype == torch.float32, xb.dtype
            assert yb.dtype == torch.int64, yb.dtype
            assert torch.isfinite(xb).all(), "non-finite window in batch"
            assert (yb >= 0).all() and (yb < n).all(), "label out of range"
            observed.update(yb.tolist())
        assert observed == label_counts
        print(f"[dataloader] {len(loader)} batches of 32 | "
              f"shape (B,{WINDOW},{F}) float32, all windows finite")

        # Modality-packing assertions: SIGMA windows carry pose+IMU with
        # zero-filled sEMG; NinaPro windows carry zero-filled pose + IMU and
        # non-zero sEMG in indices [96:104].
        stats = {"sigma": {"pose": 0.0, "imu": 0.0, "semg": 0.0},
                 "nina": {"pose": 0.0, "imu": 0.0, "semg": 0.0}}
        for s in all_samples:
            m = s["window"]
            src = "nina" if s["subject_id"] in {"S1", "S2", "S3"} else "sigma"
            stats[src]["pose"] = max(stats[src]["pose"], float(np.abs(m[:, :84]).max()))
            stats[src]["imu"] = max(stats[src]["imu"], float(np.abs(m[:, 84:96]).max()))
            stats[src]["semg"] = max(stats[src]["semg"], float(np.abs(m[:, 96:104]).max()))
        assert stats["nina"]["pose"] == 0.0, "NinaPro pose dims must be zero-filled"
        assert stats["nina"]["semg"] > 0.0, "NinaPro sEMG block must be active"
        assert stats["sigma"]["semg"] == 0.0, "SIGMA sEMG block must be zero-filled"
        assert stats["sigma"]["pose"] > 0.0 and stats["sigma"]["imu"] > 0.0
        print(
            f"[packing   ] SIGMA: pose={stats['sigma']['pose']:.3f} "
            f"imu={stats['sigma']['imu']:.2f} semg={stats['sigma']['semg']:.0f} | "
            f"NinaPro: pose={stats['nina']['pose']:.0f} "
            f"imu={stats['nina']['imu']:.2f} semg={stats['nina']['semg']:.2f}"
        )

        # --- Class distribution table ------------------------------------
        print("             class distribution (windows):")
        width = max(len(id_to_label.get(i, str(i))) for i in range(n))
        total = len(all_samples)
        for i in range(n):
            cnt = label_counts.get(i, 0)
            bar = "#" * max(0, round(60 * cnt / max(total, 1)))
            print(f"               {id_to_label.get(i, str(i)):>{width}} "
                  f"({i:>2d}) {cnt:>5d}  {bar}")

        # --- Model forward + backward pass --------------------------------
        model = build_model_a(num_classes=n)
        params = count_parameters(model)
        assert params["trainable"] < PARAM_BUDGET, params
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        batch = next(iter(loader))
        xb, yb = batch
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss), f"loss not finite: {loss.item()}"
        assert torch.isfinite(logits).all()
        print(f"[model     ] SignSpotterBiGRU(N={n}) params="
              f"{params['total']:,} total / {params['trainable']:,} trainable "
              f"(budget {PARAM_BUDGET:,})")
        print(f"[train step] batch {tuple(xb.shape)} -> logits "
              f"{tuple(logits.shape)}; loss={loss.item():.4f} (finite)")

        # --- train.py path: make_data_loaders over the same records ------
        tr2, _va2, _te2 = make_data_loaders(all_clips, label_to_id, batch_size=32, seed=42)
        first2 = next(iter(tr2), None)
        assert first2 is not None, "train loader (train.py path) is empty"
        xb2, yb2 = first2
        assert xb2.shape[1:] == (WINDOW, F) and torch.isfinite(xb2).all()
        print(f"[train.py  ] make_data_loaders OK: train loader batch "
              f"{tuple(xb2.shape)} {xb2.dtype}, labels in "
              f"[{yb2.min().item()}, {yb2.max().item()}]")

        print("-" * 70)
        print("All Stage 6 checks PASSED ✔")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
