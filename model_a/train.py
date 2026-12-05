"""Stage 4: training, validation, and evaluation for Model A.

Connects ``labels.json``/``features.py`` (feature layout + label map),
``dataset.py`` (windows, group-safe splits, PyTorch Dataset), and
``model.py`` (2-layer BiGRU under the 500K parameter budget) into a
reproducible train/val/test loop with best-checkpoint persistence.

Run the CLI end to end with synthetic data:

    python -m model_a.train --synthetic --epochs 15

or with a real dataset manifest (see ``dataset.load_manifest_clips``):

    python -m model_a.train --manifest path/to/manifest.json
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model_a.dataset import (
    ClipRecord,
    SignWindowDataset,
    extract_sliding_windows,
    group_safe_split,
    load_manifest_clips,
)
from model_a.features import load_label_map
from model_a.model import build_model_a

LABELS_PATH = Path(__file__).resolve().parent / "labels.json"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    """Confusion matrix with rows = true labels, columns = predictions.

    Pure NumPy (``np.add.at``), returns an ``int64`` matrix of shape
    ``(num_classes, num_classes)``.

    Args:
        y_true (np.ndarray): Flat array of true label ids.
        y_pred (np.ndarray): Flat array of predicted label ids.
        num_classes (int): Number of classes.

    Returns:
        np.ndarray: int64 ``(num_classes, num_classes)`` matrix.

    Raises:
        ValueError: If inputs have mismatched lengths or contain ids
            outside ``[0, num_classes)``.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true ({y_true.shape}) and y_pred ({y_pred.shape}) differ in length"
        )
    if y_true.shape[0] == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    if y_true.min() < 0 or y_true.max() >= num_classes:
        raise ValueError(
            f"y_true contains ids outside [0, {num_classes}): "
            f"min={y_true.min()}, max={y_true.max()}"
        )
    if y_pred.min() < 0 or y_pred.max() >= num_classes:
        raise ValueError(
            f"y_pred contains ids outside [0, {num_classes}): "
            f"min={y_pred.min()}, max={y_pred.max()}"
        )
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def format_confusion_matrix(cm: np.ndarray, id_to_label: dict) -> str:
    """Render a confusion matrix as a terminal-friendly table.

    Args:
        cm (np.ndarray): int64 ``(num_classes, num_classes)`` matrix
            (rows = true, columns = predicted).
        id_to_label (dict): Mapping of class id -> display name.

    Returns:
        str: Multi-line table with class-name row/column headers.
    """
    num_classes = cm.shape[0]
    labels = [id_to_label.get(i, str(i)) for i in range(num_classes)]
    label_w = max(len(label) for label in labels)
    cell_w = max(label_w, len(str(int(cm.max()))) if cm.size else 1, 3)
    header = " " * (label_w + 3) + " ".join(f"{label:>{cell_w}}" for label in labels)
    rule = " " * (label_w + 3) + "-" * ((cell_w + 1) * num_classes - 1)
    lines = [header, rule]
    for i in range(num_classes):
        cells = " ".join(f"{cm[i, j]:>{cell_w}d}" for j in range(num_classes))
        lines.append(f"{labels[i]:>{label_w}} | {cells}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Training / evaluation loop
# ---------------------------------------------------------------------------


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    grad_clip: float = 1.0,
) -> tuple[float, float]:
    """Run one training epoch.

    Args:
        model (nn.Module): Model in train mode.
        loader (DataLoader): Training batches of ``(windows, labels)``.
        criterion: Loss function.
        optimizer: Optimizer (already stepped here).
        device: torch device.
        grad_clip (float): Max gradient L2 norm (``clip_grad_norm_``).

    Returns:
        tuple[float, float]: ``(avg_loss, accuracy)`` over the epoch.

    Raises:
        RuntimeError: If the batch loss is NaN or Inf.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss at batch {len(loader)}: {loss.item()!r}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        n = xb.shape[0]
        total_loss += float(loss.item()) * n
        correct += int((logits.argmax(dim=1) == yb).sum())
        total += n
    return float(total_loss / max(total, 1)), float(correct / max(total, 1))


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int) -> dict:
    """Evaluate a model on a loader without gradient tracking.

    Args:
        model (nn.Module): Model (switched to eval mode here).
        loader (DataLoader): Evaluation batches.
        criterion: Loss function.
        device: torch device.
        num_classes (int): Number of classes for the confusion matrix.

    Returns:
        dict: ``{"loss", "accuracy", "confusion_matrix", "y_true",
        "y_pred"}``.
    """
    model.eval()
    total_loss = 0.0
    total = 0
    y_true_list, y_pred_list = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        total += xb.shape[0]
        y_true_list.append(yb.detach().cpu().numpy())
        y_pred_list.append(logits.argmax(dim=1).detach().cpu().numpy())
    y_true = (
        np.concatenate(y_true_list) if y_true_list else np.zeros(0, dtype=np.int64)
    )
    y_pred = (
        np.concatenate(y_pred_list) if y_pred_list else np.zeros(0, dtype=np.int64)
    )
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    return {
        "loss": float(total_loss / max(total, 1)),
        "accuracy": float((y_true == y_pred).mean()) if y_true.size else 0.0,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Synthetic data (class-separable, multi-subject)
# ---------------------------------------------------------------------------


def _synthetic_hand_sequence(
    t: int, freq: float, phase: float, amp: float = 0.2, radius: float = 0.1
) -> np.ndarray:
    """(T, 21, 2) hand landmarks on a class-signature sinusoidal path."""
    theta = np.linspace(0.0, 2.0 * np.pi * freq, t, endpoint=False) + phase
    lmk = np.empty((t, 21, 2), dtype=np.float32)
    lmk[:, :, 0] = 0.5 + radius * np.sin(theta[:, None])
    lmk[:, :, 1] = 0.5 + radius * np.cos(theta[:, None])
    offset = np.linspace(0.0, 1.5, 20)[None, :]
    lmk[:, 1:, 0] += amp * np.sin(theta[:, None] + offset)
    lmk[:, 1:, 1] += amp * np.cos(theta[:, None] + offset)
    return lmk


def generate_synthetic_clips(
    label_to_id: dict,
    n_subjects: int = 8,
    n_sessions: int = 2,
    clip_length: int = 54,
    semg_channels: int = 8,
    seed: int = 42,
) -> list[ClipRecord]:
    """Class-separable synthetic clips for end-to-end smoke tests.

    One clip per (subject, session, gloss) triple. Each gloss gets a
    distinct temporal signature (oscillation frequency + phase), so the
    BiGRU can actually learn the mapping without raw dataset files.

    Args:
        label_to_id (dict): Label map (classes are generated for every
            entry).
        n_subjects (int): Number of synthetic subjects.
        n_sessions (int): Sessions per subject.
        clip_length (int): Frames per clip.
        semg_channels (int): sEMG columns to synthesize (0 = omit).
        seed (int): RNG seed for per-clip jitter.

    Returns:
        list[ClipRecord]: ``n_subjects * n_sessions * num_classes`` clips.
    """
    rng = np.random.default_rng(seed)
    classes = sorted(label_to_id, key=label_to_id.__getitem__)
    clips = []
    idx = 0
    for s in range(n_subjects):
        subject = f"S{s + 1:02d}"
        for ses in range(n_sessions):
            session = chr(ord("A") + ses)
            for cid, gloss in enumerate(classes):
                freq = 1.0 + 0.6 * cid
                phase = 0.7 * cid
                amp = 0.15 + 0.05 * cid
                left = _synthetic_hand_sequence(clip_length, freq, phase, amp=amp)
                right = _synthetic_hand_sequence(
                    clip_length, freq, phase + 1.3, amp=amp
                )
                left = (left + rng.normal(0.0, 0.005, size=left.shape)).astype(
                    np.float32
                )
                right = (right + rng.normal(0.0, 0.005, size=right.shape)).astype(
                    np.float32
                )
                t = left.shape[0]
                present = np.ones(t, dtype=bool)
                imu = np.tile(
                    np.array([0.1, 0.2, 9.81, 0.0, 0.0, 0.1], dtype=np.float32),
                    (t, 1),
                )
                semg = None
                if semg_channels > 0:
                    grid = np.arange(t, dtype=np.float32)
                    semg = np.stack(
                        [0.5 + 0.2 * np.sin(0.3 * grid + k) for k in range(semg_channels)],
                        axis=1,
                    ).astype(np.float32)
                clips.append(
                    ClipRecord(
                        clip_id=f"{subject}{session}_{gloss.lower()}_{idx:03d}",
                        subject_id=subject,
                        session_id=session,
                        gloss=gloss,
                        left_hand_xy=left,
                        right_hand_xy=right,
                        left_present=present,
                        right_present=present,
                        left_imu=imu,
                        right_imu=imu,
                        semg_rms=semg,
                    )
                )
                idx += 1
    return clips


def make_data_loaders(
    clips: list[ClipRecord],
    label_to_id: dict,
    *,
    window_size: int = 30,
    stride: int = 10,
    batch_size: int = 32,
    semg_channels: int = 8,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Extract windows, group-split by subject, and build loaders.

    Returns:
        tuple[DataLoader, DataLoader, DataLoader]: ``(train, val, test)``.
    """
    samples = []
    for clip in clips:
        samples.extend(
            extract_sliding_windows(
                clip,
                label_to_id,
                window_size=window_size,
                stride=stride,
                semg_channels=semg_channels,
                map_unknown_to_idle=False,
            )
        )
    if not samples:
        raise RuntimeError(
            "No windows produced — check that every clip gloss exists in "
            "label_to_id and that clips contain temporal data."
        )
    train_s, val_s, test_s = group_safe_split(
        samples, val_ratio=0.15, test_ratio=0.15, group_by="subject_id", seed=seed
    )

    def make_loader(part: list[dict], shuffle: bool) -> DataLoader:
        return DataLoader(
            SignWindowDataset(part, window_size=window_size, semg_channels=semg_channels),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            drop_last=False,
        )

    return make_loader(train_s, True), make_loader(val_s, False), make_loader(test_s, False)


def build_synthetic_loaders(
    label_to_id: dict,
    *,
    n_subjects: int = 8,
    n_sessions: int = 2,
    clip_length: int = 54,
    window_size: int = 30,
    stride: int = 10,
    batch_size: int = 32,
    semg_channels: int = 8,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """High-level synthetic-data loader factory (subject-disjoint splits)."""
    clips = generate_synthetic_clips(
        label_to_id,
        n_subjects=n_subjects,
        n_sessions=n_sessions,
        clip_length=clip_length,
        semg_channels=semg_channels,
        seed=seed,
    )
    return make_data_loaders(
        clips,
        label_to_id,
        window_size=window_size,
        stride=stride,
        batch_size=batch_size,
        semg_channels=semg_channels,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def train_model(
    train_loader,
    val_loader,
    test_loader=None,
    *,
    in_features: int = 104,
    num_classes: int = 6,
    hidden_size: int = 96,
    dropout: float = 0.25,
    pool_mode: str = "mean_max",
    semg_channels: int = 8,
    window_size: int = 30,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    checkpoint_dir: str | Path | None = None,
    label_to_id: dict | None = None,
    seed: int = 42,
    device=None,
) -> dict:
    """Train with AdamW, track the best model, and report on the test split.

    Saves ``best_model.pt`` (best validation accuracy, ties broken by
    lowest validation loss) into ``checkpoint_dir``. After the last
    epoch the best checkpoint is reloaded and evaluated on ``test_loader``
    (falls back to ``val_loader`` when ``test_loader is None``), printing
    test loss/accuracy and the formatted confusion matrix.

    Args:
        train_loader / val_loader / test_loader: DataLoaders.
        in_features (int): Frame feature width (default 104).
        num_classes (int): Number of glosses including IDLE.
        hidden_size (int): GRU hidden width (default 96).
        dropout (float): Dropout probability (default 0.25).
        pool_mode (str): Temporal pooling (default ``"mean_max"``).
        semg_channels (int): sEMG channels used to build windows.
        window_size (int): Window length used to build windows.
        epochs (int): Number of training epochs (default 15).
        lr (float): AdamW learning rate (default 1e-3).
        weight_decay (float): AdamW weight decay (default 1e-2).
        grad_clip (float): Max gradient norm (default 1.0).
        checkpoint_dir: Output directory for ``best_model.pt``
            (default ``model_a/checkpoints``).
        label_to_id (dict | None): Label map stored in the checkpoint.
        seed (int): Reproducibility seed (default 42).
        device: torch device (auto-selected when None).

    Returns:
        dict: Best-val and test metrics plus ``checkpoint_path``.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR)
    checkpoint_path = checkpoint_dir / "best_model.pt"
    set_seed(seed)

    model = build_model_a(
        num_classes=num_classes,
        in_features=in_features,
        hidden_size=hidden_size,
        dropout=dropout,
        pool_mode=pool_mode,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_acc, best_loss, best_epoch = -1.0, float("inf"), -1
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, grad_clip=grad_clip
        )
        val = evaluate(model, val_loader, criterion, device, num_classes)
        train_losses.append(tr_loss)
        val_losses.append(val["loss"])

        improved = val["accuracy"] > best_acc or (
            val["accuracy"] == best_acc and val["loss"] < best_loss
        )
        if improved:
            best_acc, best_loss, best_epoch = val["accuracy"], val["loss"], epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_features": int(in_features),
                    "num_classes": int(num_classes),
                    "hidden_size": int(hidden_size),
                    "dropout": float(dropout),
                    "pool_mode": pool_mode,
                    "semg_channels": int(semg_channels),
                    "window_size": int(window_size),
                    "epoch": epoch,
                    "val_loss": float(best_loss),
                    "val_accuracy": float(best_acc),
                    "label_to_id": dict(label_to_id or {}),
                },
                checkpoint_path,
            )
        print(
            f"[epoch {epoch:02d}/{epochs}] train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val loss={val['loss']:.4f} acc={val['accuracy']:.4f} | "
            f"best val acc={best_acc:.4f} (ep {best_epoch})"
        )

    if not checkpoint_path.is_file():
        raise RuntimeError(f"No best checkpoint was saved under {checkpoint_path}")

    # Reload the best checkpoint and evaluate the held-out test split.
    reloaded = build_model_a(
        num_classes=num_classes,
        in_features=in_features,
        hidden_size=hidden_size,
        dropout=dropout,
        pool_mode=pool_mode,
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(state["model_state_dict"])
    reloaded.to(device)

    eval_loader = test_loader if test_loader is not None else val_loader
    test = evaluate(reloaded, eval_loader, criterion, device, num_classes)
    id_to_label = {v: k for k, v in (label_to_id or {}).items()}
    print("-" * 70)
    print(
        f"[test      ] loss={test['loss']:.4f} accuracy={test['accuracy']:.4f} | "
        f"best val: loss={best_loss:.4f} acc={best_acc:.4f} @ epoch {best_epoch}"
    )
    print(format_confusion_matrix(test["confusion_matrix"], id_to_label))

    return {
        "best_epoch": best_epoch,
        "best_val_loss": float(best_loss),
        "best_val_accuracy": float(best_acc),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_loss": test["loss"],
        "test_accuracy": test["accuracy"],
        "test_confusion_matrix": test["confusion_matrix"],
        "y_true": test["y_true"],
        "y_pred": test["y_pred"],
        "checkpoint_path": str(checkpoint_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(
        description=(
            "Train Model A: The Sign Spotter "
            "(2-layer BiGRU, < 500K trainable parameters)."
        )
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to a dataset manifest JSON (see dataset.load_manifest_clips).",
    )
    src.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate class-separable synthetic multi-subject clips "
        "(no raw dataset files required).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    label_to_id, _ = load_label_map(LABELS_PATH)
    num_classes = len(label_to_id)

    if args.manifest:
        clips = load_manifest_clips(args.manifest)
        train_loader, val_loader, test_loader = make_data_loaders(
            clips, label_to_id, batch_size=args.batch_size, seed=args.seed
        )
    else:
        train_loader, val_loader, test_loader = build_synthetic_loaders(
            label_to_id, batch_size=args.batch_size, seed=args.seed
        )

    return train_model(
        train_loader,
        val_loader,
        test_loader,
        num_classes=num_classes,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        checkpoint_dir=args.checkpoint_dir,
        label_to_id=label_to_id,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
