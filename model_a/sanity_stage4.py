"""Stage 4 sanity checks for Model A: The Sign Spotter.

Run with:

    python -m model_a.sanity_stage4

Runs a short end-to-end train/validate/test loop (6 epochs) on
class-separable synthetic multi-subject data covering every gloss in
``labels.json``, then asserts:

- all train/val/test losses are finite (no NaN/Inf),
- ``model_a/checkpoints/best_model.pt`` exists with the full metadata,
- the checkpoint reloads into a fresh ``build_model_a`` and produces
  identical outputs (deterministic reload),
- test accuracy beats chance,
and prints the real validation/test metrics plus confusion matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import torch

from model_a.dataset import SignWindowDataset
from model_a.features import load_label_map
from model_a.model import build_model_a
from model_a.train import (
    build_synthetic_loaders,
    format_confusion_matrix,
    set_seed,
    train_model,
)

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"
CHECKPOINT_PATH = HERE / "checkpoints" / "best_model.pt"

CHECKPOINT_KEYS = (
    "model_state_dict",
    "in_features",
    "num_classes",
    "hidden_size",
    "dropout",
    "pool_mode",
    "semg_channels",
    "window_size",
    "epoch",
    "val_loss",
    "val_accuracy",
    "label_to_id",
)


def main():
    print("=" * 70)
    print("Model A Stage 4 sanity: end-to-end training smoke test")
    print("=" * 70)

    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    num_classes = len(label_to_id)

    # --- Synthetic multi-subject data covering every class ---------------
    set_seed(42)
    train_loader, val_loader, test_loader = build_synthetic_loaders(
        label_to_id, batch_size=32, seed=42
    )

    train_ds = cast(SignWindowDataset, train_loader.dataset)
    val_ds = cast(SignWindowDataset, val_loader.dataset)
    test_ds = cast(SignWindowDataset, test_loader.dataset)

    train_samples = train_ds.samples
    train_subjects = {s["subject_id"] for s in train_samples}
    train_labels = {s["label"] for s in train_samples}
    assert train_samples, "train split is empty"
    assert train_subjects, "train split has no subjects"
    assert train_labels == set(label_to_id.values()), (
        f"train split missing classes: expected {set(label_to_id.values())}, "
        f"got {train_labels}"
    )
    print(
        f"[data      ] train={len(train_samples)} windows / "
        f"{len(train_subjects)} subjects | val={len(val_ds)} | "
        f"test={len(test_ds)} | classes={num_classes}"
    )

    # --- Short end-to-end run -------------------------------------------
    results = train_model(
        train_loader,
        val_loader,
        test_loader,
        num_classes=num_classes,
        label_to_id=label_to_id,
        epochs=6,
        seed=42,
        checkpoint_dir=HERE / "checkpoints",
    )

    # --- No NaN/Inf anywhere in the losses -------------------------------
    all_losses = (
        results["train_losses"]
        + results["val_losses"]
        + [results["best_val_loss"], results["test_loss"]]
    )
    non_finite = [(i, v) for i, v in enumerate(all_losses) if not np.isfinite(v)]
    assert not non_finite, f"non-finite losses: {non_finite}"
    assert np.isfinite(results["test_accuracy"])
    assert np.isfinite(results["best_val_accuracy"])
    print(
        "[metrics   ] all train/val/test losses finite | "
        f"last train loss={results['train_losses'][-1]:.4f} "
        f"last val loss={results['val_losses'][-1]:.4f}"
    )

    # --- Checkpoint exists with full metadata ----------------------------
    assert CHECKPOINT_PATH.is_file(), f"checkpoint not found: {CHECKPOINT_PATH}"
    assert results["checkpoint_path"] == str(CHECKPOINT_PATH)
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    for key in CHECKPOINT_KEYS:
        assert key in state, f"checkpoint missing key {key!r}"
    assert state["label_to_id"] == label_to_id
    assert state["num_classes"] == num_classes
    assert state["in_features"] == 104
    assert state["window_size"] == 30
    assert np.isfinite(state["val_loss"]) and np.isfinite(state["val_accuracy"])
    print(
        f"[checkpoint] {CHECKPOINT_PATH.name} saved (best epoch {state['epoch']}, "
        f"val acc={state['val_accuracy']:.4f}) with all {len(CHECKPOINT_KEYS)} keys"
    )

    # --- Reload into a fresh model; outputs must match -------------------
    def build_reloaded():
        m = build_model_a(
            num_classes=state["num_classes"],
            in_features=state["in_features"],
            hidden_size=state["hidden_size"],
            dropout=state["dropout"],
            pool_mode=state["pool_mode"],
        )
        m.load_state_dict(state["model_state_dict"])
        m.eval()
        return m

    x = torch.randn(4, state["window_size"], state["in_features"])
    m1, m2 = build_reloaded(), build_reloaded()
    with torch.no_grad():
        out1, out2 = m1(x), m2(x)
    assert tuple(out1.shape) == (4, state["num_classes"]), out1.shape
    assert out1.dtype == torch.float32 and out2.dtype == torch.float32
    assert torch.isfinite(out1).all()
    assert torch.equal(out1, out2), "reloaded checkpoints produced different outputs"
    print(
        "[reload    ] fresh build_model_a + state_dict -> deterministic outputs "
        f"{tuple(out1.shape)} {out1.dtype}"
    )

    # --- Chance-relative sanity on real (computed) metrics ---------------
    assert results["test_accuracy"] > 1.0 / num_classes, (
        f"test accuracy {results['test_accuracy']:.4f} not better than chance "
        f"{1.0 / num_classes:.4f}"
    )

    # --- Print real metrics and confusion matrix -------------------------
    print(
        f"[metrics   ] best val acc={results['best_val_accuracy']:.4f} "
        f"(epoch {results['best_epoch']}, loss={results['best_val_loss']:.4f})"
    )
    print(f"[test      ] loss={results['test_loss']:.4f} "
          f"acc={results['test_accuracy']:.4f}")
    print(format_confusion_matrix(results["test_confusion_matrix"], id_to_label))

    print("-" * 70)
    print("All Stage 4 checks PASSED ✔")


if __name__ == "__main__":
    main()
