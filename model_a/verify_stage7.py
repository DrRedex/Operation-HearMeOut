"""Stage 7 verification for Model A: personal calibration capture pipeline.

Run with (either works):

    python model_a/verify_stage7.py
    python -m model_a.verify_stage7

Drives ``model_a.record_calibration`` in ``--source headless-sim`` mode
into a temporary directory (repo checkpoints/data are not polluted),
then verifies the full Stage 7 pipeline end to end:

- ``labels.json`` is the multi-class map (``IDLE`` + 40 signs + the
  ``A``–``Z`` alphabet, ``N <= 67``) with ``"IDLE": 0`` at index 0,
- a representative multi-sign subset + ``IDLE`` is recorded with 25 takes
  per class at 40 frames/take / 30 FPS, then reloaded through
  ``dataset.load_manifest_clips``,
- every take npz has canonical ``features`` of shape (40, 104), float32,
  all-finite,
- the recorded manifest drives ``calibrate.run_calibration`` from the
  base checkpoint, and the calibrated accuracy on held-out personal
  validation takes improves over the uncalibrated baseline,
- the calibrated checkpoint loads into ``SignSpotterBiGRU`` (< 500K
  params) and yields finite ``(B, m)`` logits, where ``m`` is the
  calibrated head width from the base checkpoint,
- the exported ONNX graph passes ``onnxruntime`` parity
  (``max |torch - onnx| < 1e-4``) on ``(1, 30, 104)`` float32 input,
- a second full-vocabulary session (few takes, no calibration) proves the
  manifest is compatible with the entire vocabulary.

Prints real measured take counts, window counts, calibration loss /
accuracy, and ONNX parity diff — nothing is fabricated.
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

# Direct-script bootstrap: ``python model_a/verify_stage7.py`` runs with
# ``sys.path[0] == model_a/``; put the repo root on the path so the
# package-absolute imports below resolve. Skipped when run via ``-m``
# (the CWD is already on ``sys.path``) or imported as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_a.dataset import (
    extract_sliding_windows,
    load_manifest_clips,
)
from model_a.export_onnx import predict_with_onnx
from model_a.features import (
    FRAME_FEATURES,
    WINDOW_SIZE,
    load_label_map,
)
from model_a.model import SignSpotterBiGRU, count_parameters
from model_a.record_calibration import main as record_calibration_main

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"
BASE_CHECKPOINT = HERE / "checkpoints" / "best_model.pt"

F = FRAME_FEATURES  # 104
WINDOW = WINDOW_SIZE  # 30
PARAM_BUDGET = 500_000

#: Representative multi-sign subset + IDLE (Stage 7 default smoke set).
SUBSET = ["IDLE", "HELLO", "THANK_YOU", "HELP", "WATER"]
TAKES = 25
FRAMES = 40
FPS = 30.0


def check_labels(label_to_id: dict, id_to_label: dict) -> int:
    """Label-map assertions; returns num_classes N (67-class vocabulary)."""
    raw = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    n = len(raw["label_to_id"])
    assert raw["label_to_id"]["IDLE"] == 0, "IDLE must stay at index 0"
    assert set(raw["label_to_id"].values()) == set(range(n))
    assert set(raw["id_to_label"].keys()) == {str(i) for i in range(n)}
    for i in range(n):
        assert raw["label_to_id"][raw["id_to_label"][str(i)]] == i
    assert 31 <= n <= 67, f"N={n} outside the allowed [31, 67] range"
    assert len(label_to_id) == n and id_to_label[0] == "IDLE"
    print(f"[labels    ] N={n} classes, IDLE at index 0, "
          f"ids 0..{n - 1} contiguous")
    return n


def check_session_takes(manifest_path: Path, expected_per_class: int,
                        frames: int, subject_id: str,
                        label_to_id: dict) -> list:
    """Reload a recorded session; return its clips and assert per-take bits."""
    clips = load_manifest_clips(manifest_path)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest_data if isinstance(manifest_data, list) else manifest_data["clips"]
    npz_by_clip = {str(e["clip_id"]): e["npz_path"] for e in entries}
    counts = Counter(c.gloss for c in clips)
    assert all(counts[g] == expected_per_class for g in counts), (
        f"per-class take counts != {expected_per_class}: {dict(counts)}"
    )
    for clip in clips:
        assert clip.subject_id == subject_id, clip
        npz = manifest_path.parent / Path(npz_by_clip[clip.clip_id])
        assert npz.is_file(), f"missing take npz: {npz}"
        with np.load(npz, allow_pickle=False) as loader:
            feats = np.asarray(loader["features"])
            assert feats.shape == (frames, F), (npz, feats.shape)
            assert feats.dtype == np.float32, (npz, feats.dtype)
            assert np.isfinite(feats).all(), f"non-finite take: {npz}"
            take_label = int(loader["label_id"].item())
        expected = int(label_to_id[clip.gloss])
        assert take_label == expected, (clip, take_label, expected)
    print(f"[session   ] {len(clips)} takes reload via load_manifest_clips | "
          f"per-class={dict(counts)} | each ({frames}, {F}) float32 finite")
    return clips


def main() -> None:
    print("=" * 70)
    print("Model A Stage 7 verification: personal calibration pipeline")
    print("=" * 70)

    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    n = check_labels(label_to_id, id_to_label)
    assert BASE_CHECKPOINT.is_file(), f"base checkpoint missing: {BASE_CHECKPOINT}"

    tmp_root = Path(tempfile.mkdtemp(prefix="modela_stage7_"))
    try:
        # ------------------------------------------------------------------
        # 1) Subset recording + calibration + ONNX parity (run 1)
        # ------------------------------------------------------------------
        rec_dir = tmp_root / "rec1"
        cal_cp = tmp_root / "calibrated_model.pt"
        onnx_path = tmp_root / "model_a.onnx"

        argv = [
            "--subject-id", "user_01",
            "--session-id", "SESSION_A",
            "--output-dir", str(rec_dir),
            "--takes-per-class", str(TAKES),
            "--frames-per-take", str(FRAMES),
            "--fps", str(FPS),
            "--classes", ",".join(SUBSET),
            "--source", "headless-sim",
            "--base-checkpoint", str(BASE_CHECKPOINT),
            "--calibrated-checkpoint", str(cal_cp),
            "--onnx-out", str(onnx_path),
            "--epochs", "12",
            "--seed", "42",
        ]
        rec = record_calibration_main(argv)
        manifest_path = Path(rec["manifest_path"])
        assert rec["total_takes"] == TAKES * len(SUBSET), rec["total_takes"]
        for gloss in SUBSET:
            assert rec["per_class_takes"][gloss] == TAKES, (
                gloss, rec["per_class_takes"][gloss]
            )
        assert rec["per_class_takes"]["IDLE"] == TAKES

        clips = check_session_takes(manifest_path, TAKES, FRAMES, "user_01",
                                    label_to_id)

        # Windows from the recorded manifest.
        windows = []
        for clip in clips:
            windows.extend(extract_sliding_windows(clip, label_to_id,
                                                   window_size=WINDOW, stride=10))
        win_counts = Counter(w["label"] for w in windows)
        expected_windows = TAKES * len(SUBSET) * 2  # 40 frames, stride 10
        assert len(windows) == expected_windows, (len(windows), expected_windows)
        assert set(win_counts) <= set(range(n))
        assert win_counts[label_to_id["IDLE"]] > 0 and len(win_counts) > 1
        for w in windows:
            assert w["window"].shape == (WINDOW, F)
            assert w["window"].dtype == np.float32
            assert np.isfinite(w["window"]).all()
        print(f"[windows   ] {len(windows)} windows from {len(clips)} takes | "
              f"per-class window counts: {dict(sorted(win_counts.items()))}")

        # Calibration summary from the recording step (already ran).
        cal = rec
        base_acc = float(cal["baseline_val_accuracy"])
        cal_acc = float(cal["val_accuracy"])
        assert 0.0 <= base_acc <= 1.0 and 0.0 <= cal_acc <= 1.0
        assert cal_acc > base_acc, (
            f"calibration did not improve held-out accuracy: "
            f"base={base_acc:.4f} cal={cal_acc:.4f}"
        )
        print(
            f"[calibrate ] held-out personal val: baseline_acc={base_acc:.4f} | "
            f"calibrated_acc={cal_acc:.4f} | "
            f"train_windows={cal['num_train_windows']} "
            f"val_windows={cal['num_val_windows']} | "
            f"train_final loss={cal['final_train_loss']:.4f} "
            f"acc={cal['final_train_accuracy']:.4f}"
        )

        # Calibrated checkpoint -> SignSpotterBiGRU < 500K, finite (B, m).
        # The calibrated head width tracks the base checkpoint (best_model.pt
        # is a 41-class legacy checkpoint today; once a 67-class base exists,
        # ``m`` follows it automatically while ``m <= n`` stays true).
        assert cal_cp.is_file()
        state = torch.load(cal_cp, map_location="cpu", weights_only=True)
        m = int(state["num_classes"])
        assert 1 < m <= n, f"calibrated head {m} must fit the {n}-class vocabulary"
        model = SignSpotterBiGRU(
            in_features=int(state["in_features"]),
            num_classes=m,
            hidden_size=int(state["hidden_size"]),
            dropout=float(state["dropout"]),
            pool_mode=state["pool_mode"],
        )
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        params = count_parameters(model)
        assert params["trainable"] < PARAM_BUDGET, params
        x = torch.randn(8, WINDOW, F, dtype=torch.float32)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (8, m), logits.shape
        assert torch.isfinite(logits).all()
        for p in model.parameters():
            assert torch.isfinite(p).all(), "non-finite calibrated weights"
        print(
            f"[model     ] calibrated SignSpotterBiGRU(N={m}, vocab={n}) "
            f"params={params['total']:,} / {params['trainable']:,} trainable "
            f"(budget {PARAM_BUDGET:,}) | forward {tuple(x.shape)} -> "
            f"{tuple(logits.shape)} finite"
        )

        # Independent ONNX parity recheck on (1, 30, 104) float32.
        assert onnx_path.is_file()
        x1 = torch.randn(1, WINDOW, F, dtype=torch.float32)
        with torch.no_grad():
            torch_logits = model(x1).numpy()
        onnx_preds = predict_with_onnx(onnx_path, x1.numpy(), id_to_label)
        onnx_logits = np.stack([p["logits"] for p in onnx_preds])
        max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
        assert max_diff < 1e-4, f"ONNX parity diff too large: {max_diff:.3e}"
        recorded_diff = float(rec.get("onnx_parity_max_diff", float("nan")))
        print(f"[onnx      ] parity max|torch - onnx| = {max_diff:.3e} "
              f"(< 1e-4) on {tuple(x1.shape)} {x1.dtype} "
              f"(pipeline-reported {recorded_diff:.3e})")

        # ------------------------------------------------------------------
        # 2) Full-vocabulary manifest compatibility (run 2, no calibration)
        # ------------------------------------------------------------------
        rec_dir2 = tmp_root / "rec2"
        argv2 = [
            "--subject-id", "user_02",
            "--session-id", "SESSION_FULL",
            "--output-dir", str(rec_dir2),
            "--takes-per-class", "2",
            "--allow-few-takes",
            "--frames-per-take", str(FRAMES),
            "--fps", str(FPS),
            "--source", "headless-sim",
            "--no-run-calibrate",
            "--seed", "7",
        ]
        rec2 = record_calibration_main(argv2)
        assert rec2["total_takes"] == 2 * n, rec2["total_takes"]
        assert len(rec2["classes"]) == n, len(rec2["classes"])
        assert rec2["classes"][0] == "IDLE"
        assert set(rec2["per_class_takes"]) == set(label_to_id)
        assert all(v == 2 for v in rec2["per_class_takes"].values())
        clips2 = check_session_takes(
            Path(rec2["manifest_path"]), 2, FRAMES, "user_02", label_to_id
        )
        assert len(clips2) == 2 * n
        manifest2 = json.loads(Path(rec2["manifest_path"]).read_text())
        entries2 = manifest2 if isinstance(manifest2, list) else manifest2["clips"]
        npz2 = {str(e["clip_id"]): e["npz_path"] for e in entries2}
        labels2 = {
            int(np.load(Path(rec2["manifest_path"]).parent
                        / Path(npz2[c.clip_id]), allow_pickle=False)
                ["label_id"].item())
            for c in clips2
        }
        assert labels2 == set(range(n)), (
            f"full-vocabulary labels 0..{n - 1} present"
        )
        print(f"[vocabulary] {n}-class manifest: {len(clips2)} takes reload; "
              f"label ids present: {sorted(labels2)}")

        print("-" * 70)
        print("All Stage 7 checks PASSED ✔")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
