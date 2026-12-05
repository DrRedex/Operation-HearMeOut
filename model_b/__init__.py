"""Model B: Context-to-Speech SLM & audio orchestrator.

Consumes the gloss sequence produced by Model A (the Sign Spotter) as
context, renders it into natural-language speech requests via a small
quantized SLM (``*.Q4_K_M.gguf``), and orchestrates TTS output.

Shared vocabulary: Model B reads the 67-class gloss map (``IDLE`` + 40
core signs + ``A``–``Z``) by reference from ``model_a/labels.json``
(single source of truth) — see :func:`load_labels` — and never copies it.
"""

from __future__ import annotations

import json
from pathlib import Path

# model_a/labels.json is the single source of truth for the vocabulary.
LABELS_JSON: Path = Path(__file__).resolve().parents[1] / "model_a" / "labels.json"


def load_labels() -> dict[str, dict[str, str]]:
    """Load the shared gloss vocabulary by reference from ``model_a/labels.json``.

    Returns:
        The parsed JSON object, e.g.
        ``{"label_to_id": {...}, "id_to_label": {...}}``.
    """
    with LABELS_JSON.open(encoding="utf-8") as fh:
        return json.load(fh)


def gloss_count() -> int:
    """Number of gloss classes (including ``IDLE``) in the shared vocabulary."""
    return len(load_labels()["label_to_id"])


__version__ = "0.1.0"
__all__ = ["LABELS_JSON", "load_labels", "gloss_count", "__version__"]
