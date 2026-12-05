"""Stage 1 sanity checks for Model A: The Sign Spotter.

Run with:

    python -m model_a.sanity_stage1

Builds synthetic hand-keypoint sequences (including a mid-sequence right
hand dropout), turns them into (30, 104) windows and a (3, 30, 104)
batch, and asserts shapes, dtype, zeroed missing-hand/sEMG slices, and
NaN/Inf-free data.
"""

from pathlib import Path

import numpy as np

from model_a.features import (
    HAND_FEATURES,
    IMU_FEATURES,
    WINDOW_SIZE,
    build_frame_feature,
    build_window_tensor,
    get_feature_dim,
    load_label_map,
)

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "labels.json"
F = get_feature_dim()  # 104


def synthetic_sequence(length, right_present_for=lambda _i: True):
    """Return a (T, F) sequence of synthetic frame features.

    Hands follow smooth circular paths so their normalized extents are
    well-defined (no degenerate/zero keypoints). The right hand can be
    switched off arbitrarily via ``right_present_for``.
    """
    t = np.linspace(0.0, 2.0 * np.pi, length, endpoint=False)
    seq = []
    for i, theta in enumerate(t):
        # Wrist wanders; fingers spread deterministically around it.
        left_hand = np.stack(
            [
                np.full(21, 0.5 + 0.1 * np.sin(theta)),
                np.full(21, 0.5 + 0.1 * np.cos(theta)),
            ],
            axis=1,
        )
        # Offset a few landmark groups so the hand isn't a single point.
        left_hand[1:, 0] += 0.2 * np.sin(theta + np.linspace(0, 1.5, 20))
        left_hand[1:, 1] += 0.2 * np.cos(theta + np.linspace(0, 1.5, 20))

        right_present = right_present_for(i)
        if right_present:
            right_hand = left_hand + np.array([0.1, -0.1])
        else:
            right_hand = None

        frame = build_frame_feature(
            left_hand_xy=left_hand,
            right_hand_xy=right_hand,
            left_present=True,
            right_present=right_present,
            left_imu=np.array([0.1, 0.2, 9.81, 0.0, 0.0, 0.1]),
            right_imu=None,  # exercise the IMU-defaults-to-zero path
        )
        seq.append(frame)
    return np.stack(seq)


def assert_unit_range(values):
    assert np.all(np.abs(values) <= 1.0 + 1e-5), "expected |values| <= 1"


def main():
    print("=" * 62)
    print("Model A Stage 1 sanity: Sign Spotter features")
    print("=" * 62)

    # --- Label map ----------------------------------------------------
    label_to_id, id_to_label = load_label_map(LABELS_PATH)
    assert label_to_id["IDLE"] == 0, "IDLE must be locked at index 0"
    assert label_to_id["HELLO"] == 1
    assert "THANK_YOU" in label_to_id
    assert len(label_to_id) == len(id_to_label) >= 6
    for name, idx in label_to_id.items():  # whole-map round trip
        assert id_to_label[idx] == name
    print(f"[label map ] {len(label_to_id)} labels loaded from {LABELS_PATH.name}")
    print(f"             IDLE={label_to_id['IDLE']}, HELLO={label_to_id['HELLO']}, "
          f"THANK_YOU={label_to_id['THANK_YOU']}")

    # --- Feature dims --------------------------------------------------
    assert HAND_FEATURES == 42
    assert IMU_FEATURES == 12
    assert get_feature_dim() == 104
    assert get_feature_dim(semg_channels=16) == 112
    print(f"[dims      ] F = {F} "
          f"(hands {2 * HAND_FEATURES} + imu {IMU_FEATURES} + semg 8)")

    # --- Sequences: [18, 30, 45]; 45 drops the right hand mid-sequence
    drop_at = 20  # right hand disappears from frame 20 onward
    specs = [
        ("short (18)", synthetic_sequence(18)),
        ("exact (30)", synthetic_sequence(30)),
        (
            "long (45) with right-hand dropout",
            synthetic_sequence(45, right_present_for=lambda i: i < drop_at),
        ),
    ]

    windows = []
    for name, seq in specs:
        t, _f = seq.shape
        win = build_window_tensor(seq, window_size=WINDOW_SIZE, pad_mode="pre")
        assert win.shape == (WINDOW_SIZE, F), (name, win.shape)
        assert win.dtype == np.float32, (name, win.dtype)
        assert np.all(np.isfinite(win)), f"{name}: NaN/Inf leak into window"

        # sEMG slice (last 8) always zero.
        assert np.all(win[:, -8:] == 0.0), f"{name}: sEMG slice not zeroed"

        # Frames that predate the sequence must be zero if padded.
        if t < WINDOW_SIZE:
            assert np.all(win[: WINDOW_SIZE - t] == 0.0), (
                f"{name}: pre-padding not zeroed"
            )

        # For the long sequence, right hand is absent after drop_at, so
        # the right-hand slice (42..84) must be exactly zero there.
        if t > WINDOW_SIZE:
            right_slice = slice(42, 84)
            assert np.all(win[drop_at - t :, right_slice] == 0.0), (
                f"{name}: dropped right hand not zeroed in window tail"
            )

        # Normalized hands should be bounded in [-1, 1] where present.
        assert_unit_range(win[:, :42])

        windows.append(win)
        print(f"[window    ] T={t:3d} -> {win.shape}  dtype={win.dtype!s:8s}  "
              f"finite={np.isfinite(win).all()}")

    batch = np.stack(windows)  # (3, 30, 104)
    assert batch.shape == (3, WINDOW_SIZE, F)
    assert batch.dtype == np.float32
    assert not np.any(np.isnan(batch))
    assert not np.any(np.isinf(batch))
    print(f"[batch     ] {batch.shape}  dtype={batch.dtype!s}  "
          f"nan={np.isnan(batch).sum()}  inf={np.isinf(batch).sum()}")

    print("-" * 62)
    print("All Stage 1 checks PASSED ✔")


if __name__ == "__main__":
    main()
