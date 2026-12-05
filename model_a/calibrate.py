"""Stage 5: on-device personal calibration for Model A.

Fine-tunes a pretrained :class:`SignSpotterBiGRU` on a small set of
personal recordings (roughly 20-30 per sign once hardware is assembled),
optionally freezing the backbone for the first epochs so only the
classifier head adapts first, then unfreezing everything.
"""

from __future__ import annotations

import argparse
import os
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
    load_manifest_clips,
)
from model_a.export_onnx import export_checkpoint_to_onnx
from model_a.features import (
    DEFAULT_SEMG_CHANNELS,
    WINDOW_SIZE,
    load_label_map,
)
from model_a.model import SignSpotterBiGRU
from model_a.train import LABELS_PATH, evaluate, set_seed, train_one_epoch

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibrate_model(
    base_checkpoint_path: str | Path,
    calibration_samples: list[dict],
    output_checkpoint_path: str | Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    freeze_backbone_epochs: int = 2,
    export_onnx_to: str | Path | None = None,
    seed: int = 42,
    val_samples: list[dict] | None = None,
) -> dict:
    """Personal calibration: fine-tune a base checkpoint on user recordings.

    Args:
        base_checkpoint_path (str | Path): Pretrained ``best_model.pt``.
        calibration_samples (list[dict]): Windows as produced by
            ``extract_sliding_windows`` (keys ``"window"``, ``"label"``).
        output_checkpoint_path (str | Path): Where the calibrated
            checkpoint is saved.
        epochs (int): Total fine-tuning epochs (default 10).
        batch_size (int): Calibration batch size (default 16).
        lr (float): AdamW learning rate (default 3e-4).
        weight_decay (float): AdamW weight decay (default 1e-2).
        freeze_backbone_epochs (int): Epochs that train only the
            classifier head (GRU/input layers frozen), then everything
            is unfrozen (default 2).
        export_onnx_to (str | Path | None): If given, exports the
            calibrated checkpoint to this ONNX path.
        seed (int): Reproducibility seed (default 42).
        val_samples (list[dict] | None): Optional held-out windows
            (same dict format) used to log per-epoch validation loss and
            top-1 accuracy — lets callers watch for overfitting without
            touching the training loop. Defaults to None (no validation
            reporting).

    Returns:
        dict: ``{"epochs_run", "final_loss", "final_accuracy",
        "num_samples", "checkpoint_path"}`` plus ``"val_loss"`` /
        ``"val_accuracy"`` from the last epoch when ``val_samples`` is
        given.

    Raises:
        ValueError: If ``calibration_samples`` is empty or contains
            out-of-range labels.
    """
    if not calibration_samples:
        raise ValueError("calibration_samples must contain at least one window")

    base_checkpoint_path = Path(base_checkpoint_path)
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_checkpoint_path}")

    state = torch.load(base_checkpoint_path, map_location="cpu", weights_only=True)
    num_classes = int(state["num_classes"])
    window_size = int(state.get("window_size", 30))
    semg_channels = int(state.get("semg_channels", 8))

    for s in calibration_samples:
        label = int(s["label"])
        if not (0 <= label < num_classes):
            raise ValueError(
                f"calibration sample label {label} out of range "
                f"[0, {num_classes})"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    model = SignSpotterBiGRU(
        in_features=int(state["in_features"]),
        num_classes=num_classes,
        hidden_size=int(state["hidden_size"]),
        dropout=float(state["dropout"]),
        pool_mode=state["pool_mode"],
    )
    model.load_state_dict(state["model_state_dict"])
    model.to(device)

    dataset = SignWindowDataset(
        calibration_samples, window_size=window_size, semg_channels=semg_channels
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = None
    if val_samples:
        val_dataset = SignWindowDataset(
            val_samples, window_size=window_size, semg_channels=semg_channels
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    freeze_epochs = max(0, min(freeze_backbone_epochs, epochs))
    summary = {"loss": float("nan"), "accuracy": 0.0}
    last_val = None
    for epoch in range(1, epochs + 1):
        freeze = epoch <= freeze_epochs
        # Backbone = everything outside the classifier head.
        for name, p in model.named_parameters():
            p.requires_grad = not (freeze and not name.startswith("classifier."))
        epoch_loss, epoch_acc = train_one_epoch(
            model, loader, criterion, optimizer, device
        )
        if not np.isfinite(epoch_loss):
            raise RuntimeError(
                f"Non-finite loss during calibration epoch {epoch}: {epoch_loss!r}"
            )
        summary = {"loss": epoch_loss, "accuracy": epoch_acc, "epoch": epoch,
                   "freeze": freeze}
        line = (
            f"[cal epoch {epoch:02d}/{epochs}] freeze_backbone={freeze!s:5s} "
            f"loss={epoch_loss:.4f} acc={epoch_acc:.4f}"
        )
        if val_loader is not None:
            val = evaluate(model, val_loader, criterion, device, num_classes)
            last_val = {"val_loss": float(val["loss"]),
                        "val_accuracy": float(val["accuracy"])}
            line += f" | val loss={val['loss']:.4f} acc={val['accuracy']:.4f}"
        print(line)

    for p in model.parameters():
        p.requires_grad = True

    output_checkpoint_path = Path(output_checkpoint_path)
    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_features": int(state["in_features"]),
            "num_classes": num_classes,
            "hidden_size": int(state["hidden_size"]),
            "dropout": float(state["dropout"]),
            "pool_mode": state["pool_mode"],
            "semg_channels": semg_channels,
            "window_size": window_size,
            "epoch": epochs,
            "val_loss": float(summary["loss"]),
            "val_accuracy": float(summary["accuracy"]),
            "label_to_id": dict(state.get("label_to_id") or {}),
        },
        output_checkpoint_path,
    )

    if export_onnx_to is not None:
        export_checkpoint_to_onnx(output_checkpoint_path, export_onnx_to)

    result = {
        "epochs_run": epochs,
        "final_loss": float(summary["loss"]),
        "final_accuracy": float(summary["accuracy"]),
        "num_samples": len(calibration_samples),
        "checkpoint_path": str(output_checkpoint_path),
    }
    if last_val is not None:
        result.update(last_val)
    return result


# ---------------------------------------------------------------------------
# Programmatic calibration runner (Stage 7)
# ---------------------------------------------------------------------------


def _load_checkpoint_model(checkpoint_path: str | Path) -> tuple[SignSpotterBiGRU, dict]:
    """Rebuild an eval-mode :class:`SignSpotterBiGRU` from a checkpoint."""
    state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    model = SignSpotterBiGRU(
        in_features=int(state["in_features"]),
        num_classes=int(state["num_classes"]),
        hidden_size=int(state["hidden_size"]),
        dropout=float(state["dropout"]),
        pool_mode=state["pool_mode"],
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, state


def run_calibration(
    base_checkpoint_path: str | Path,
    data: list[ClipRecord] | str | Path,
    label_to_id: dict,
    output_checkpoint_path: str | Path,
    *,
    window_size: int = WINDOW_SIZE,
    stride: int = 10,
    semg_channels: int = DEFAULT_SEMG_CHANNELS,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    freeze_backbone_epochs: int = 2,
    val_fraction: float = 0.2,
    seed: int = 42,
    export_onnx_to: str | Path | None = None,
) -> dict:
    """End-to-end personal calibration: windows -> baseline -> fine-tune.

    Accepts either manifest-loaded :class:`ClipRecord` objects or a path
    to a manifest JSON (e.g. written by ``record_calibration``), extracts
    sliding windows, holds out a fraction of *takes* (by clip id) as
    personal validation, measures the uncalibrated baseline accuracy on
    those held-out windows, fine-tunes on the rest, and measures the
    calibrated accuracy on the same held-out windows.

    Subset-vocabulary calibrations (a manifest covering only some signs)
    fine-tune the full ``num_classes`` head from the base checkpoint —
    uncalibrated class weights are never zeroed or re-initialized.

    Args:
        base_checkpoint_path (str | Path): Pretrained ``best_model.pt``.
        data (list[ClipRecord] | str | Path): Clip records or a manifest
            path (see ``dataset.load_manifest_clips``).
        label_to_id (dict): Full label map (see ``features.load_label_map``).
        output_checkpoint_path (str | Path): Calibrated checkpoint output.
        window_size (int): Sliding-window length (default 30).
        stride (int): Sliding-window stride (default 10).
        semg_channels (int): sEMG feature width (default 8).
        epochs (int): Fine-tuning epochs (default 12).
        batch_size (int): Eval/train batch size (default 16).
        lr (float): AdamW learning rate (default 3e-4).
        weight_decay (float): AdamW weight decay (default 1e-2).
        freeze_backbone_epochs (int): Epochs training only the head
            (default 2).
        val_fraction (float): Fraction of takes held out for personal
            validation (default 0.2).
        seed (int): Reproducibility seed (default 42).
        export_onnx_to (str | Path | None): Optional ONNX export of the
            calibrated checkpoint.

    Returns:
        dict: Summary with ``baseline_val_accuracy`` (uncalibrated),
        ``val_accuracy`` (calibrated), train/val window counts, final
        train loss/accuracy, and checkpoint/num_classes metadata. All
        values are measured on the same held-out personal takes.

    Raises:
        ValueError: If no windows can be produced, there are too few
            takes for a non-empty train/val split, or a calibrated
            weight/output is non-finite.
    """
    if isinstance(data, (str, os.PathLike)):
        clips = load_manifest_clips(Path(data))
    else:
        clips = list(data)
    if not clips:
        raise ValueError("no clip records provided for calibration")

    # Windows per take (clip): a take must never straddle train/val.
    by_clip: list[tuple[str, list[dict]]] = []
    all_samples: list[dict] = []
    for clip in clips:
        wins = extract_sliding_windows(
            clip,
            label_to_id,
            window_size=window_size,
            stride=stride,
            semg_channels=semg_channels,
        )
        if not wins:
            continue
        by_clip.append((clip.clip_id, wins))
        all_samples.extend(wins)
    if not all_samples:
        raise ValueError(
            "no calibration windows produced — check that every clip gloss "
            "exists in label_to_id and that clips contain temporal data"
        )

    rng = random.Random(seed)
    clip_ids = [cid for cid, _wins in by_clip]
    order = rng.sample(clip_ids, len(clip_ids))
    n_val = max(1, round(len(order) * val_fraction))
    n_val = min(n_val, len(order) - 1)
    if n_val < 1 or len(order) - n_val < 1:
        raise ValueError(
            f"need at least 2 takes for a train/val calibration split, got "
            f"{len(order)}"
        )
    val_ids = set(order[:n_val])
    train_samples, val_samples = [], []
    for cid, wins in by_clip:
        (val_samples if cid in val_ids else train_samples).extend(wins)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(
        SignWindowDataset(val_samples, window_size=window_size,
                          semg_channels=semg_channels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 1) Uncalibrated baseline on the held-out personal takes.
    base_model, state = _load_checkpoint_model(base_checkpoint_path)
    num_classes = int(state["num_classes"])
    base_model.to(device)
    baseline = evaluate(base_model, val_loader, criterion, device, num_classes)
    for p in base_model.parameters():
        if not torch.isfinite(p).all():
            raise ValueError("base checkpoint contains non-finite weights")
    print(
        f"[baseline  ] uncalibrated: val loss={baseline['loss']:.4f} "
        f"acc={baseline['accuracy']:.4f} over {len(val_samples)} held-out windows"
    )

    # 2) Fine-tune on the personal takes (head first, then full).
    summary = calibrate_model(
        base_checkpoint_path,
        train_samples,
        output_checkpoint_path,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        freeze_backbone_epochs=freeze_backbone_epochs,
        export_onnx_to=export_onnx_to,
        seed=seed,
        val_samples=val_samples,
    )

    # 3) Calibrated accuracy on the same held-out personal takes + guards.
    cal_model, _ = _load_checkpoint_model(output_checkpoint_path)
    cal_model.to(device)
    for p in cal_model.parameters():
        if not torch.isfinite(p).all():
            raise ValueError("calibrated checkpoint contains non-finite weights")
    calibrated = evaluate(cal_model, val_loader, criterion, device, num_classes)
    with torch.no_grad():
        xb, _yb = next(iter(val_loader))
        logits = cal_model(xb.to(device))
    if not torch.isfinite(logits).all():
        raise ValueError("calibrated model produced non-finite logits")
    print(
        f"[calibrated] fine-tuned:  val loss={calibrated['loss']:.4f} "
        f"acc={calibrated['accuracy']:.4f} (baseline "
        f"{baseline['accuracy']:.4f})"
    )

    result = {
        "epochs_run": int(summary["epochs_run"]),
        "num_train_windows": len(train_samples),
        "num_val_windows": len(val_samples),
        "num_takes": len(by_clip),
        "val_fraction": float(val_fraction),
        "num_classes": int(num_classes),
        "final_train_loss": float(summary["final_loss"]),
        "final_train_accuracy": float(summary["final_accuracy"]),
        "baseline_val_loss": float(baseline["loss"]),
        "baseline_val_accuracy": float(baseline["accuracy"]),
        "val_loss": float(calibrated["loss"]),
        "val_accuracy": float(calibrated["accuracy"]),
        "classes_present": sorted({int(s["label"]) for s in all_samples}),
        "checkpoint_path": str(Path(output_checkpoint_path).resolve()),
    }
    if "val_loss" in summary:
        result["cal_train_val_loss"] = float(summary["val_loss"])
        result["cal_train_val_accuracy"] = float(summary["val_accuracy"])
    return result


# ---------------------------------------------------------------------------
# Synthetic personal data (for smoke tests / awaiting hardware)
# ---------------------------------------------------------------------------


def _hand_sequence(t: int, freq: float, phase: float, amp: float) -> np.ndarray:
    """(T, 21, 2) hand landmarks with a class-signature sinusoidal path."""
    theta = np.linspace(0.0, 2.0 * np.pi * freq, t, endpoint=False) + phase
    lmk = np.empty((t, 21, 2), dtype=np.float32)
    lmk[:, :, 0] = 0.5 + 0.1 * np.sin(theta[:, None])
    lmk[:, :, 1] = 0.5 + 0.1 * np.cos(theta[:, None])
    offset = np.linspace(0.0, 1.5, 20)[None, :]
    lmk[:, 1:, 0] += amp * np.sin(theta[:, None] + offset)
    lmk[:, 1:, 1] += amp * np.cos(theta[:, None] + offset)
    return lmk


def make_synthetic_calibration_samples(
    label_to_id: dict,
    per_sign: int,
    clip_length: int = 30,
    window_size: int = 30,
    stride: int = 10,
    semg_channels: int = 8,
    seed: int = 42,
) -> list[dict]:
    """Build ``per_sign`` synthetic windows per sign (personal-style data).

    Each (sign, sample) pair gets a distinct phase offset so the windows
    are varied, while every sign keeps a class-distinct frequency
    signature. With ``clip_length == window_size`` each clip yields
    exactly one window, so ``per_sign`` windows per sign are produced
    (``per_sign * num_classes`` windows total).

    Args:
        label_to_id (dict): Label map; one series per sign.
        per_sign (int): Windows to synthesize per sign.
        clip_length (int): Frames per synthetic clip (default 30 = one
            window per clip).
        window_size (int): Target window length (default 30).
        stride (int): Sliding-window stride (default 10).
        semg_channels (int): sEMG columns to synthesize (default 8).
        seed (int): RNG seed (default 42).

    Returns:
        list[dict]: Calibration windows (one entry per window).
    """
    rng = np.random.default_rng(seed)
    classes = sorted(label_to_id, key=label_to_id.__getitem__)
    samples = []
    for cid, gloss in enumerate(classes):
        freq = 1.0 + 0.6 * cid
        base_phase = 0.7 * cid
        amp = 0.15 + 0.05 * cid
        for i in range(per_sign):
            phase = base_phase + 0.17 * (i + 1)
            left = _hand_sequence(clip_length, freq, phase, amp)
            right = _hand_sequence(clip_length, freq, phase + 1.3, amp)
            left = (left + rng.normal(0.0, 0.004, size=left.shape)).astype(
                np.float32
            )
            right = (right + rng.normal(0.0, 0.004, size=right.shape)).astype(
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
                    [
                        0.5 + 0.2 * np.sin(0.3 * grid + k)
                        for k in range(semg_channels)
                    ],
                    axis=1,
                ).astype(np.float32)
            clip = ClipRecord(
                clip_id=f"cal_{gloss.lower()}_{i:03d}",
                subject_id="CAL",
                session_id="P",
                gloss=gloss,
                left_hand_xy=left,
                right_hand_xy=right,
                left_present=present,
                right_present=present,
                left_imu=imu,
                right_imu=imu,
                semg_rms=semg,
            )
            samples.extend(
                extract_sliding_windows(
                    clip,
                    label_to_id,
                    window_size=window_size,
                    stride=stride,
                    semg_channels=semg_channels,
                )
            )
    return samples


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(
        description="Calibrate Model A on personal recordings."
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Base checkpoint (e.g. model_a/checkpoints/best_model.pt).")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--manifest", type=Path, default=None,
                      help="Dataset manifest JSON with personal recordings.")
    data.add_argument("--synthetic-per-sign", type=int, default=None,
                      help="Synthetic personal data: N windows per sign (no hardware needed).")
    parser.add_argument("--output-checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints"
                        / "calibrated_model.pt",
                        help="Calibrated checkpoint output (default: "
                             "model_a/checkpoints/calibrated_model.pt).")
    parser.add_argument("--output-onnx", type=Path, default=None,
                        help="Optional ONNX export of the calibrated model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    args = parser.parse_args(argv)

    label_to_id, _ = load_label_map(LABELS_PATH)
    if args.manifest:
        clips = load_manifest_clips(args.manifest)
        samples = []
        for clip in clips:
            samples.extend(extract_sliding_windows(clip, label_to_id))
    else:
        samples = make_synthetic_calibration_samples(
            label_to_id, per_sign=args.synthetic_per_sign
        )
    if not samples:
        raise SystemExit(
            "No calibration windows produced — check the manifest glosses "
            "against labels.json."
        )

    summary = calibrate_model(
        args.checkpoint,
        samples,
        args.output_checkpoint,
        epochs=args.epochs,
        lr=args.lr,
        freeze_backbone_epochs=args.freeze_epochs,
        export_onnx_to=args.output_onnx,
    )
    print(f"[calibrate ] {summary}")
    return summary


if __name__ == "__main__":
    main()
