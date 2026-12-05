"""Stage 2 sanity checks for Model A: The Sign Spotter.

Run with:

    python -m model_a.sanity_stage2

Builds synthetic ClipRecords across 6 subjects x 2 sessions (frame
lengths 20/30/48/65), extracts sliding windows, runs a group-safe split,
and validates window shapes/dtypes, label ranges, NaN/Inf freedom, and
end-to-end DataLoader batching.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model_a.dataset import (
    ClipRecord,
    SignWindowDataset,
    clip_to_frame_matrix,
    extract_sliding_windows,
    group_safe_split,
    parse_ninapro_dir,
    parse_sigma_asl_dir,
)
from model_a.features import get_feature_dim, load_label_map

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"
F = get_feature_dim()  # 104
WINDOW_SIZE = 30
STRIDE = 10

GLOSSES = ["HELLO", "YES", "NO", "HELP", "THANK_YOU", "IDLE"]
LENGTHS = [20, 30, 48, 65]


def synthetic_hand_sequence(t: int, phase: float) -> np.ndarray:
    """(T, 21, 2) hand landmark sequence on a smooth circular path."""
    theta = np.linspace(0.0, 2.0 * np.pi, t, endpoint=False) + phase
    lmk = np.empty((t, 21, 2), dtype=np.float32)
    lmk[:, :, 0] = 0.5 + 0.1 * np.sin(theta[:, None])  # wrist x wanders
    lmk[:, :, 1] = 0.5 + 0.1 * np.cos(theta[:, None])  # wrist y wanders
    # Spread the 20 non-wrist landmarks so the hand has real extent.
    offset = np.linspace(0.0, 1.5, 20)[None, :]
    lmk[:, 1:, 0] += 0.2 * np.sin(theta[:, None] + offset)
    lmk[:, 1:, 1] += 0.2 * np.cos(theta[:, None] + offset)
    return lmk


def synthetic_clip(
    clip_id: str,
    subject_id: str,
    session_id: str,
    gloss: str,
    t: int,
    with_nan: bool = False,
    with_semg: bool = False,
) -> ClipRecord:
    """One synthetic ClipRecord with both hands tracked and IMU present."""
    left = synthetic_hand_sequence(t, phase=float(t))
    right = left + np.array([0.1, -0.1], dtype=np.float32)

    if with_nan:
        # Corrupt a few right-hand landmarks; must be sanitized to 0.0.
        right[5, 3:6, :] = np.nan
        right[6, 7, 0] = np.inf

    left_present = np.ones(t, dtype=bool)
    right_present = np.ones(t, dtype=bool)
    left_imu = np.tile([0.1, 0.2, 9.81, 0.0, 0.0, 0.1], (t, 1)).astype(np.float32)
    right_imu = np.tile([-0.1, 0.0, 9.80, 0.0, 0.0, -0.1], (t, 1)).astype(np.float32)

    semg_rms = None
    if with_semg:
        tgrid = np.arange(t, dtype=np.float32)
        semg_rms = np.stack(
            [0.5 + 0.2 * np.sin(0.3 * tgrid + k) for k in range(8)], axis=1
        ).astype(np.float32)

    return ClipRecord(
        clip_id=clip_id,
        subject_id=subject_id,
        session_id=session_id,
        gloss=gloss,
        left_hand_xy=left,
        right_hand_xy=right,
        left_present=left_present,
        right_present=right_present,
        left_imu=left_imu,
        right_imu=right_imu,
        semg_rms=semg_rms,
    )


def main():
    print("=" * 62)
    print("Model A Stage 2 sanity: Sign Spotter dataset")
    print("=" * 62)

    label_to_id, _ = load_label_map(LABELS_PATH)
    n_labels = len(label_to_id)
    assert label_to_id["IDLE"] == 0

    # --- Build synthetic clips: 6 subjects x 2 sessions ----------------
    clips: list[ClipRecord] = []
    for s in range(6):
        subject = f"S{s + 1:02d}"
        for ses in ("A", "B"):
            t = LENGTHS[s % len(LENGTHS)]
            gloss = GLOSSES[(s + ses.count("A")) % len(GLOSSES)]
            clips.append(
                synthetic_clip(
                    clip_id=f"{subject}{ses}_{gloss.lower()}_{s}",
                    subject_id=subject,
                    session_id=ses,
                    gloss=gloss,
                    t=t,
                )
            )

    # One NaN clip and one live-sEMG clip for the edge paths.
    nan_clip = synthetic_clip(
        "S01A_NAN", "S01", "A", "HELP", 48, with_nan=True
    )
    semg_clip = synthetic_clip(
        "S03B_SEMG", "S03", "B", "THANK_YOU", 65, with_semg=True
    )
    clips.append(nan_clip)
    clips.append(semg_clip)
    nan_clip_id, semg_clip_id = nan_clip.clip_id, semg_clip.clip_id

    print(f"[clips     ] {len(clips)} synthetic clips, markers: "
          f"nan={nan_clip_id}, semg={semg_clip_id}")

    # --- Frame matrix sanity -------------------------------------------
    fm = clip_to_frame_matrix(semg_clip)
    assert fm.shape == (65, F) and fm.dtype == np.float32
    assert np.any(fm[:, -8:] != 0.0), "live sEMG should be non-zero"
    assert np.all(np.isfinite(fm)), "frame matrix leaked NaN/Inf"
    print(f"[frames    ] semg clip -> {fm.shape}, sEMG slice non-zero")

    fm0 = clip_to_frame_matrix(nan_clip)
    assert np.all(np.isfinite(fm0)) and not np.any(np.isnan(fm0))
    print(f"[frames    ] nan clip  -> {fm0.shape}, NaN/Inf sanitized")

    # --- Window extraction ---------------------------------------------
    all_samples: list[dict] = []
    for clip in clips:
        all_samples.extend(
            extract_sliding_windows(
                clip,
                label_to_id,
                window_size=WINDOW_SIZE,
                stride=STRIDE,
                map_unknown_to_idle=False,
            )
        )

    for s in all_samples:
        assert s["window"].shape == (WINDOW_SIZE, F), s["clip_id"]
        assert s["window"].dtype == np.float32, s["clip_id"]
        assert 0 <= s["label"] < n_labels, s["clip_id"]
        assert s["group_id"] == f"{s['subject_id']}:{s['session_id']}"
    assert not np.isnan(np.stack([s["window"] for s in all_samples])).any(), (
        "NaN leaked into extracted windows"
    )
    assert not np.isinf(np.stack([s["window"] for s in all_samples])).any(), (
        "Inf leaked into extracted windows"
    )

    # Zero sEMG everywhere except the live-sEMG clip.
    for s in all_samples:
        semg_slice = s["window"][:, -8:]
        if s["clip_id"] == semg_clip_id:
            assert np.any(semg_slice != 0.0)
        else:
            assert np.all(semg_slice == 0.0), s["clip_id"]

    from_semg = sum(1 for s in all_samples if s["clip_id"] == semg_clip_id)
    from_nan = sum(1 for s in all_samples if s["clip_id"] == nan_clip_id)
    print(f"[windows   ] {len(all_samples)} windows: nan-clip -> {from_nan} "
          f"(NaN-free), semg-clip -> {from_semg} (live sEMG)")

    # --- Unknown-gloss handling ----------------------------------------
    unknown = synthetic_clip("S06B_UNKNOWN", "S06", "B", "WAVE", 30)
    assert extract_sliding_windows(unknown, label_to_id) == []
    unknown_idle = extract_sliding_windows(
        unknown, label_to_id, map_unknown_to_idle=True
    )
    assert len(unknown_idle) == 1 and unknown_idle[0]["label"] == 0
    print("[unknown   ] 'WAVE' skipped by default; mapped to IDLE(0) "
          "with map_unknown_to_idle=True")

    # --- Group-safe split ----------------------------------------------
    train, val, test = group_safe_split(
        all_samples, val_ratio=0.15, test_ratio=0.15, group_by="subject_id"
    )

    def subject_set(part):
        return {s["subject_id"] for s in part}

    tr_subj, va_subj, te_subj = subject_set(train), subject_set(val), subject_set(test)
    assert tr_subj & va_subj == set(), "train/val subject overlap"
    assert tr_subj & te_subj == set(), "train/test subject overlap"
    assert va_subj & te_subj == set(), "val/test subject overlap"
    assert tr_subj and va_subj and te_subj, "empty split produced"
    assert sum(len(p) for p in (train, val, test)) == len(all_samples)

    def all_finite(part):
        return all(np.all(np.isfinite(s["window"])) for s in part)

    assert all_finite(train) and all_finite(val) and all_finite(test)
    print(f"[split     ] train={len(train)} ({len(tr_subj)} subj), "
          f"val={len(val)} ({len(va_subj)} subj), "
          f"test={len(test)} ({len(te_subj)} subj)")

    # --- Dataset + DataLoader ------------------------------------------
    ds = SignWindowDataset(all_samples)
    assert len(ds) == len(all_samples)
    w0, y0 = ds[0]
    assert tuple(w0.shape) == (WINDOW_SIZE, F) and w0.dtype == torch.float32
    assert y0.dtype == torch.long and y0.ndim == 0

    loader = DataLoader(ds, batch_size=8, shuffle=False)
    batch_shapes = []
    for xb, yb in loader:
        assert xb.shape[1:] == (WINDOW_SIZE, F), xb.shape
        assert xb.dtype == torch.float32, xb.dtype
        assert yb.dtype == torch.int64, yb.dtype
        assert xb.ndim == 3 and yb.ndim == 1
        assert xb.shape[0] == yb.shape[0]
        batch_shapes.append(tuple(xb.shape))
    batches_total = len(loader)
    print(f"[dataloader] {batches_total} batches of 8 (last batch of "
          f"{batch_shapes[-1][0]}): shapes {batch_shapes[0]} ... "
          f"{batch_shapes[-1]}, x float32, y int64")

    # --- Dataset adapter loaders (missing-dir error paths) --------------
    for parser, name in ((parse_sigma_asl_dir, "SIGMA-ASL"), (parse_ninapro_dir, "NinaPro")):
        try:
            parser(HERE / f"raw_{name}")
        except FileNotFoundError as e:
            assert "Expected directory layout" in str(e)
            print(f"[parser    ] {name}: clear FileNotFoundError w/ layout hint "
                  f"(dir does not exist)")

    print("-" * 62)
    print("All Stage 2 checks PASSED ✔")


if __name__ == "__main__":
    main()
