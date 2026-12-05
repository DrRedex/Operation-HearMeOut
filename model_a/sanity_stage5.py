"""Stage 5 sanity checks for Model A: The Sign Spotter.

Run with:

    python -m model_a.sanity_stage5

Verifies the deployment pipeline end to end:

- exports ``model_a/checkpoints/best_model.pt`` (training it quickly
  first if missing) to ``model_a/model_a.onnx``,
- checks ONNX Runtime predictions vs. PyTorch ``eval()`` logits on the
  same input (parity < 1e-4), output finiteness, confidence range, and
  valid gloss labels,
- runs personal calibration on 25 synthetic samples per sign and checks
  the calibrated checkpoint/metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model_a.calibrate import calibrate_model, make_synthetic_calibration_samples
from model_a.export_onnx import (
    _softmax,
    export_checkpoint_to_onnx,
    predict_with_onnx,
)
from model_a.features import load_label_map
from model_a.model import build_model_a
from model_a.train import build_synthetic_loaders, set_seed, train_model

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"
BEST_CP = HERE / "checkpoints" / "best_model.pt"
ONNX_PATH = HERE / "model_a.onnx"
CAL_CP = HERE / "checkpoints" / "calibrated_model.pt"
CAL_ONNX = HERE / "model_a_calibrated.onnx"

F = 104
WINDOW = 30


def main():
    print("=" * 70)
    print("Model A Stage 5 sanity: export + ONNX parity + calibration")
    print("=" * 70)

    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    num_classes = len(label_to_id)

    # --- Ensure a base checkpoint exists --------------------------------
    if not BEST_CP.is_file():
        print("[base      ] best_model.pt missing — running a quick "
              "synthetic train (3 epochs)")
        set_seed(42)
        tr, va, te = build_synthetic_loaders(label_to_id, batch_size=32, seed=42)
        train_model(
            tr, va, te,
            num_classes=num_classes,
            label_to_id=label_to_id,
            epochs=3,
            seed=42,
            checkpoint_dir=BEST_CP.parent,
        )
    assert BEST_CP.is_file(), f"base checkpoint missing: {BEST_CP}"
    print(f"[base      ] checkpoint ready: {BEST_CP}")

    # --- Export to ONNX -------------------------------------------------
    exported = export_checkpoint_to_onnx(
        BEST_CP, ONNX_PATH, opset_version=17, dynamic_batch=True
    )
    assert Path(exported).is_file() and Path(exported).suffix == ".onnx"
    print(f"[export    ] {BEST_CP.name} -> {exported}")

    # --- ONNX inference vs PyTorch parity --------------------------------
    state = torch.load(BEST_CP, map_location="cpu", weights_only=True)
    torch_model = build_model_a(
        num_classes=state["num_classes"],
        in_features=state["in_features"],
        hidden_size=state["hidden_size"],
        dropout=state["dropout"],
        pool_mode=state["pool_mode"],
    )
    torch_model.load_state_dict(state["model_state_dict"])
    torch_model.eval()

    set_seed(7)
    windows = torch.randn(3, WINDOW, F, dtype=torch.float32)
    with torch.no_grad():
        torch_logits = torch_model(windows).numpy()

    preds = predict_with_onnx(ONNX_PATH, windows.numpy(), id_to_label)
    assert len(preds) == windows.shape[0]
    onnx_logits = np.stack([p["logits"] for p in preds])

    assert onnx_logits.shape == torch_logits.shape, (
        onnx_logits.shape, torch_logits.shape
    )
    assert np.all(np.isfinite(onnx_logits)) and np.all(np.isfinite(torch_logits))
    max_err = float(np.max(np.abs(torch_logits - onnx_logits)))
    assert max_err < 1e-4, f"ONNX vs PyTorch parity error too large: {max_err}"
    print(f"[parity    ] max|torch - onnx| = {max_err:.3e} (< 1e-4) on "
          f"{tuple(windows.shape)} {windows.dtype}")

    for p, row_logits in zip(preds, onnx_logits):
        probs = _softmax(row_logits)
        assert 0.0 <= p["conf"] <= 1.0, p
        assert 0 <= p["class_id"] < num_classes, p
        assert p["class_id"] == int(np.argmax(row_logits)), p
        assert p["gloss"] in id_to_label.values(), p
        assert abs(p["conf"] - float(probs[p["class_id"]])) < 1e-6, p
    print("[onnx      ] 3 predictions: conf in [0,1], finite, valid glosses")
    for p in preds:
        print(f"             {p['gloss']:<10s} class={p['class_id']} "
              f"conf={p['conf']:.4f}")

    # --- Personal calibration on synthetic samples -----------------------
    cal_samples = make_synthetic_calibration_samples(
        label_to_id, per_sign=25, seed=123
    )
    assert len(cal_samples) == 25 * num_classes, len(cal_samples)

    summary = calibrate_model(
        BEST_CP,
        cal_samples,
        CAL_CP,
        epochs=6,
        batch_size=16,
        seed=123,
        export_onnx_to=CAL_ONNX,
    )
    assert np.isfinite(summary["final_loss"]), summary
    assert np.isfinite(summary["final_accuracy"]), summary
    assert summary["num_samples"] == len(cal_samples), summary
    assert summary["epochs_run"] == 6, summary
    assert Path(summary["checkpoint_path"]).is_file()
    assert CAL_CP.is_file()
    print(f"[calibrate ] {summary}")
    print(f"[calibrate ] calibrated checkpoint saved: {CAL_CP}")
    print(f"[calibrate ] calibrated ONNX saved: {CAL_ONNX}")

    # Calibrated checkpoint reloads and runs.
    cstate = torch.load(CAL_CP, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "label_to_id", "epoch", "val_loss",
                "val_accuracy"):
        assert key in cstate, f"calibrated checkpoint missing {key!r}"
    cal_model = build_model_a(
        num_classes=cstate["num_classes"],
        in_features=cstate["in_features"],
        hidden_size=cstate["hidden_size"],
        dropout=cstate["dropout"],
        pool_mode=cstate["pool_mode"],
    )
    cal_model.load_state_dict(cstate["model_state_dict"])
    cal_model.eval()
    with torch.no_grad():
        cal_out = cal_model(windows)
    assert tuple(cal_out.shape) == (3, num_classes)
    assert torch.isfinite(cal_out).all()
    print(f"[reload    ] calibrated model forward: {tuple(cal_out.shape)} "
          f"finite=True")

    print("-" * 70)
    print("All Stage 5 checks PASSED ✔")


if __name__ == "__main__":
    main()
