"""Stage 3 sanity checks for Model A: The Sign Spotter.

Run with:

    python -m model_a.sanity_stage3

Builds the 2-layer BiGRU, verifies it stays under the 500K parameter
budget (for both the 6-class labels.json vocabulary and a full 51-class
50-signs + IDLE vocabulary), runs a forward pass, and checks output
shapes/dtypes/finiteness for every pooling mode.
"""

from pathlib import Path

import torch

from model_a.features import load_label_map
from model_a.model import (
    PARAM_BUDGET,
    SignSpotterBiGRU,
    build_model_a,
    count_parameters,
)

HERE = Path(__file__).resolve().parent


def main():
    print("=" * 62)
    print("Model A Stage 3 sanity: Sign Spotter BiGRU")
    print("=" * 62)

    torch.manual_seed(0)

    # --- Label map -> num_classes --------------------------------------
    label_to_id, _ = load_label_map(HERE / "labels.json")
    num_classes = len(label_to_id)
    assert num_classes >= 6  # IDLE + at least the original 6-class set
    print(f"[labels    ] {num_classes} classes loaded from labels.json "
          f"(IDLE + {num_classes - 1} signs)")

    x = torch.randn(4, 30, 104, dtype=torch.float32)
    print(f"[input     ] dummy tensor {tuple(x.shape)} {x.dtype}")

    # --- Default build + budget ----------------------------------------
    model = build_model_a(num_classes=num_classes)
    assert isinstance(model, SignSpotterBiGRU)
    assert model.pool_mode == "mean_max"
    params = count_parameters(model)
    assert params["trainable"] < PARAM_BUDGET, params
    assert params["total"] < PARAM_BUDGET, params
    pct = 100.0 * params["trainable"] / PARAM_BUDGET
    print(f"[build     ] {model.__class__.__name__}: total={params['total']:,}  "
          f"trainable={params['trainable']:,}  ({pct:.1f}% of "
          f"{PARAM_BUDGET:,} budget)")

    # --- Forward pass ---------------------------------------------------
    with torch.no_grad():
        out = model(x)
    assert tuple(out.shape) == (4, num_classes), out.shape
    assert out.dtype == torch.float32, out.dtype
    assert torch.isfinite(out).all()
    print(f"[forward   ] {tuple(x.shape)} -> {tuple(out.shape)}  "
          f"dtype={out.dtype}  finite=True")

    # --- Every pooling mode --------------------------------------------
    hs = model.hidden_size
    expected_pooled = {"mean": 2 * hs, "mean_max": 4 * hs, "last": 2 * hs}
    for mode in ("mean", "mean_max", "last"):
        m = build_model_a(num_classes=num_classes, pool_mode=mode)
        assert m.classifier[0].in_features == expected_pooled[mode], (
            f"{mode}: classifier expects {m.classifier[0].in_features}, "
            f"pooled dim should be {expected_pooled[mode]}"
        )
        p = count_parameters(m)["trainable"]
        assert p < PARAM_BUDGET
        with torch.no_grad():
            o = m(x)
        assert tuple(o.shape) == (4, num_classes)
        assert o.dtype == torch.float32 and torch.isfinite(o).all()
        print(f"[pool      ] {mode:>8s}: pooled={expected_pooled[mode]:>3d}  "
              f"trainable={p:>7,}  out={tuple(o.shape)}")

    # --- Full 51-class vocabulary budget (50 signs + IDLE) --------------
    m51 = build_model_a(num_classes=51)
    p51 = count_parameters(m51)
    assert p51["trainable"] < PARAM_BUDGET and p51["total"] < PARAM_BUDGET
    with torch.no_grad():
        o51 = m51(x)
    assert tuple(o51.shape) == (4, 51)
    assert torch.isfinite(o51).all()
    print(f"[51-class  ] trainable={p51['trainable']:,}  "
          f"({100.0 * p51['trainable'] / PARAM_BUDGET:.1f}% of budget)  "
          f"out={tuple(o51.shape)}")

    # --- Budget enforcement path ----------------------------------------
    try:
        build_model_a(num_classes=num_classes, hidden_size=512)
    except ValueError:
        budget_enforced = True
    else:
        budget_enforced = False
    assert budget_enforced, "expected ValueError for a model over the budget"
    print("[budget    ] build_model_a raises ValueError when trainable "
          "params reach the 500K budget")

    print("-" * 62)
    print("All Stage 3 checks PASSED ✔")


if __name__ == "__main__":
    main()
