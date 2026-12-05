"""Model A: The Sign Spotter — compact 2-layer BiGRU classifier.

Architecture (all per-frame features are pure float32 NumPy, so the
first PyTorch op is a ``(B, T, F)`` tensor):

    x (B, T, F)
      -> LayerNorm(F)
      -> optional input projection (only when F != hidden_size)
      -> 2-layer bidirectional GRU (batch_first)      out: (B, T, 2H)
      -> temporal pooling over dim=1
             "mean_max": cat(mean, max)               pooled: (B, 4H)
             "mean"     : mean                        pooled: (B, 2H)
             "last"     : cat(fwd_final, bwd_final)   pooled: (B, 2H)
      -> Linear(2H) + GELU + Dropout + Linear(num_classes)
      -> (B, num_classes) raw logits

``num_classes`` is resolved dynamically from ``model_a/labels.json``
(:func:`default_num_classes`, falling back to 67 = IDLE + 40 core signs
+ A..Z) so the architecture tracks the vocabulary without hardcoding a
class count. Default config (in=104, H=96, num_classes=67) totals
~376K parameters — comfortably under the 500K on-device budget for the
Jetson Orin Nano 8GB.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

#: Hard parameter budget for on-device deployment.
PARAM_BUDGET = 500_000

#: Fallback class count (IDLE + 40 core signs + A..Z) used when
#: ``labels.json`` cannot be read, so standalone construction stays
#: deterministic on bare deployments.
DEFAULT_NUM_CLASSES = 67


def default_num_classes() -> int:
    """Resolve the full gloss count (IDLE + signs) from ``labels.json``.

    Reads ``model_a/labels.json`` next to this module (CWD-independent)
    and returns ``len(label_to_id)`` — 67 once A..Z are appended at ids
    41..66. Falls back to :data:`DEFAULT_NUM_CLASSES` when the file is
    missing or malformed.

    Returns:
        int: Number of classes including IDLE.
    """
    label_path = Path(__file__).resolve().parent / "labels.json"
    try:
        with label_path.open(encoding="utf-8") as fh:
            label_to_id = json.load(fh).get("label_to_id", {})
        if isinstance(label_to_id, dict) and label_to_id:
            return len(label_to_id)
    except (OSError, ValueError, AttributeError):
        pass
    return DEFAULT_NUM_CLASSES


class SignSpotterBiGRU(nn.Module):
    """2-layer bidirectional GRU sign-spotting classifier.

    Args:
        in_features (int): Per-frame feature width F (default 104, see
            ``features.get_feature_dim``).
        num_classes (int | None): Number of glosses including IDLE.
            ``None`` (default) resolves the count dynamically from
            ``model_a/labels.json`` (:func:`default_num_classes`,
            fallback :data:`DEFAULT_NUM_CLASSES` = 67).
        hidden_size (int): GRU hidden width H (default 96).
        dropout (float): Dropout applied between GRU layers and inside
            the classifier head.
        pool_mode (str): Temporal pooling over the sequence dimension:
            ``"mean_max"`` (default), ``"mean"``, or ``"last"``.
    """

    def __init__(
        self,
        in_features: int = 104,
        num_classes: int | None = None,
        hidden_size: int = 96,
        dropout: float = 0.25,
        pool_mode: str = "mean_max",
    ):
        super().__init__()
        if pool_mode not in ("mean", "mean_max", "last"):
            raise ValueError(
                f"pool_mode must be 'mean', 'mean_max' or 'last', got {pool_mode!r}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        if num_classes is None:
            num_classes = default_num_classes()

        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.pool_mode = pool_mode

        # Input conditioning: normalize the frame vector, then project to
        # hidden width so the GRU always consumes hidden_size-wide inputs
        # (projection is skipped when the widths already agree).
        self.input_norm = nn.LayerNorm(in_features)
        self.input_proj = (
            nn.Identity() if in_features == hidden_size else nn.Linear(in_features, hidden_size)
        )

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # Pooled width depends on the chosen pooling scheme.
        pooled_dim = {
            "mean": hidden_size * 2,
            "mean_max": hidden_size * 4,
            "last": hidden_size * 2,
        }[pool_mode]
        classifier_dim = hidden_size * 2

        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, classifier_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of windows to raw class logits.

        Args:
            x (torch.Tensor): ``(B, T, F)`` float32 window tensor, e.g.
                ``(B, 30, 104)`` from ``dataset.SignWindowDataset``.

        Returns:
            torch.Tensor: ``(B, num_classes)`` float32 raw logits.
        """
        x = self.input_norm(x)
        x = self.input_proj(x)

        out, hn = self.gru(x)  # out: (B, T, 2H); hn: (2*num_layers, B, H)

        if self.pool_mode == "mean":
            pooled = out.mean(dim=1)
        elif self.pool_mode == "mean_max":
            pooled = torch.cat([out.mean(dim=1), out.amax(dim=1)], dim=1)
        else:  # "last": final forward + final backward states of the last GRU
            # With num_layers=2 (fixed) and bidirectional=True, hn[-2] is the
            # last layer's forward state and hn[-1] its backward state.
            pooled = torch.cat([hn[-2], hn[-1]], dim=1)

        return self.classifier(pooled)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts for a model.

    Returns:
        dict[str, int]: ``{"total": ..., "trainable": ...}``.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def build_model_a(
    num_classes: int,
    in_features: int = 104,
    hidden_size: int = 96,
    dropout: float = 0.25,
    pool_mode: str = "mean_max",
) -> SignSpotterBiGRU:
    """Construct a :class:`SignSpotterBiGRU`, enforcing the parameter budget.

    Args:
        num_classes (int): Number of glosses including IDLE. Required for
            reproducibility; pass ``None`` to the constructor to resolve
            it dynamically from ``labels.json`` instead.
        in_features (int): Per-frame feature width (default 104).
        hidden_size (int): GRU hidden width (default 96).
        dropout (float): Dropout probability (default 0.25).
        pool_mode (str): Temporal pooling mode (default ``"mean_max"``).

    Returns:
        SignSpotterBiGRU: The constructed model.

    Raises:
        ValueError: If the model's trainable parameter count reaches or
            exceeds :data:`PARAM_BUDGET` (500,000).
    """
    model = SignSpotterBiGRU(
        in_features=in_features,
        num_classes=num_classes,
        hidden_size=hidden_size,
        dropout=dropout,
        pool_mode=pool_mode,
    )
    params = count_parameters(model)
    if params["trainable"] >= PARAM_BUDGET:
        raise ValueError(
            f"Model A has {params['trainable']:,} trainable parameters, which "
            f"reaches/exceeds the {PARAM_BUDGET:,} on-device budget "
            f"(num_classes={num_classes}, hidden_size={hidden_size}). "
            f"Reduce hidden_size or num_classes."
        )
    return model
