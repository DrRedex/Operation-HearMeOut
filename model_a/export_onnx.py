"""Stage 5: ONNX export and ONNX Runtime inference for Model A.

Exports the trained :class:`SignSpotterBiGRU` (``best_model.pt``-style
checkpoint) to a portable ONNX graph, verifies it with ``onnx`` when
available, and runs fast on-device inference via ``onnxruntime``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_a.model import SignSpotterBiGRU

try:
    import onnx
except ImportError:  # optional dependency, only used for check_model
    onnx = None


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Rebuild a checkpoint as an eval-mode model and export it to ONNX.

    Args:
        checkpoint_path (str | Path): Path to a ``best_model.pt``-style
            checkpoint (keys written by ``train.train_model`` or
            ``calibrate.calibrate_model``).
        onnx_path (str | Path): Destination ``.onnx`` file.
        opset_version (int): ONNX opset version (default 17).
        dynamic_batch (bool): Mark the batch axis as dynamic so the same
            graph serves any batch size (default True).

    Returns:
        Path: Resolved path of the written ONNX file.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SignSpotterBiGRU(
        in_features=int(state["in_features"]),
        num_classes=int(state["num_classes"]),
        hidden_size=int(state["hidden_size"]),
        dropout=float(state["dropout"]),
        pool_mode=state["pool_mode"],
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    window_size = int(state.get("window_size", 30))
    in_features = int(state["in_features"])
    dummy = torch.zeros(1, window_size, in_features, dtype=torch.float32)

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": opset_version,
    }
    if dynamic_batch:
        export_kwargs["dynamic_axes"] = {
            "input": {0: "batch"},
            "logits": {0: "batch"},
        }

    # torch/torch.onnx emit advisory warnings during export (the
    # dynamic_axes hint on torch >= 2.9, a GRU dynamic-batch notice, and
    # deprecation notices for the TorchScript exporter). They do not
    # affect the exported graph, so silence them to keep runs clean
    # under ``python -W error``.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning,
            message=r".*dynamic_axes.*not recommended.*",
        )
        warnings.filterwarnings(
            "ignore", category=UserWarning,
            message=r".*batch_size other than 1.*GRU.*",
        )
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        try:
            # Stable TorchScript-based exporter: full GRU support, honors
            # ``dynamic_axes``, and produces the requested opset.
            torch.onnx.export(
                model, (dummy,), str(onnx_path), dynamo=False, **export_kwargs
            )
        except (
            torch.onnx.errors.OnnxExporterError,
            ImportError,  # e.g. onnxscript missing for the dynamo exporter
            RuntimeError,
            TypeError,
        ):
            # Plain default export for torch versions without the
            # ``dynamo`` keyword (the default exporter is used there).
            torch.onnx.export(model, (dummy,), str(onnx_path), **export_kwargs)

    if onnx is not None:
        onnx.checker.check_model(onnx.load(str(onnx_path)))
    return onnx_path.resolve()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def predict_with_onnx(
    onnx_path: str | Path,
    windows: np.ndarray,
    id_to_label: dict,
    providers: list[str] | None = None,
) -> list[dict]:
    """Run ONNX Runtime inference over one or more windows.

    Args:
        onnx_path (str | Path): ONNX graph produced by
            :func:`export_checkpoint_to_onnx`.
        windows (np.ndarray): float32 array of shape ``(30, F)`` or
            ``(B, 30, F)``.
        id_to_label (dict): Mapping class id -> gloss name.
        providers (list[str] | None): ONNX Runtime providers; defaults to
            ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` with an
            automatic fallback to the CPU provider when CUDA is
            unavailable.

    Returns:
        list[dict]: One entry per sample: ``{"class_id": int,
        "gloss": str, "conf": float, "logits": np.ndarray}``.

    Raises:
        ImportError: If ``onnxruntime`` is not installed.
        ValueError: If ``windows`` is not 2D or 3D float32.
    """
    try:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "onnxruntime is required for ONNX inference: "
            "`pip install onnxruntime`"
        ) from exc

    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim == 2:
        windows = windows[None, ...]  # (1, 30, F)
    if windows.ndim != 3:
        raise ValueError(
            f"windows must be (30, F) or (B, 30, F), got shape {windows.shape}"
        )

    if providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    usable = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=usable)

    logits = session.run(["logits"], {"input": windows})[0]  # (B, C) float32
    probs = _softmax(logits, axis=-1)

    results = []
    for i in range(logits.shape[0]):
        class_id = int(np.argmax(logits[i]))
        results.append(
            {
                "class_id": class_id,
                "gloss": str(id_to_label.get(class_id, str(class_id))),
                "conf": float(probs[i, class_id]),
                "logits": np.asarray(logits[i], dtype=np.float32),
            }
        )
    return results


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float32."""
    x = np.asarray(x, dtype=np.float32)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(
        description="Export a Model A checkpoint to ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to a best_model.pt-style checkpoint.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "model_a.onnx",
                        help="Output .onnx path (default: model_a/model_a.onnx).")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version (default: 17).")
    args = parser.parse_args(argv)

    out = export_checkpoint_to_onnx(
        args.checkpoint, args.output, opset_version=args.opset
    )
    print(f"Exported {args.checkpoint} -> {out} (opset {args.opset}, "
          f"dynamic_batch=True)")
    return out


if __name__ == "__main__":
    main()
