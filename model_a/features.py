"""Feature engineering for Model A: The Sign Spotter.

Targets NVIDIA Jetson Orin Nano 8GB with NumPy-based preprocessing.
All feature extraction is pure NumPy (float32) so it can run on the
Jetson CPU without a GPU and feed PyTorch tensors directly.
"""

import json

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Number of hand keypoints (MediaPipe hand landmark convention).
NUM_KEYPOINTS = 21

#: Per-hand feature width after normalization: (21, 2) -> (42,).
HAND_FEATURES = NUM_KEYPOINTS * 2

#: Both-hands feature width: left (42) + right (42).
BOTH_HANDS_FEATURES = HAND_FEATURES * 2

#: IMU feature width: per-hand 6-DOF (accel xyz + gyro xyz), both hands.
IMU_FEATURES = 6 * 2

#: Default number of sEMG channels fed to the model.
DEFAULT_SEMG_CHANNELS = 8

#: Default window size in frames used by build_window_tensor.
WINDOW_SIZE = 30

#: Total per-frame feature width F: [left_hand(42), right_hand(42),
#: left_imu(6), right_imu(6), reserved_semg(semg_channels)].
FRAME_FEATURES = (
    BOTH_HANDS_FEATURES + IMU_FEATURES + DEFAULT_SEMG_CHANNELS
)  # = 104


def load_label_map(labels_path):
    """Load the canonical label map from a JSON file.

    Args:
        labels_path (str | os.PathLike): Path to ``labels.json``.

    Returns:
        tuple[dict, dict]: ``(label_to_id, id_to_label)`` where
        ``id_to_label`` maps string ids to label names (JSON object keys
        are strings) and ``label_to_id`` maps names to integer ids.
    """
    with open(labels_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    label_to_id = data["label_to_id"]
    id_to_label = data["id_to_label"]
    # Normalize both directions to int ids so callers can index cleanly.
    label_to_id = {name: int(idx) for name, idx in label_to_id.items()}
    id_to_label = {int(idx): name for idx, name in id_to_label.items()}
    return label_to_id, id_to_label


def get_feature_dim(semg_channels=DEFAULT_SEMG_CHANNELS):
    """Total per-frame feature width for the given sEMG channel count.

    Args:
        semg_channels (int): Number of reserved sEMG channels (default 8).

    Returns:
        int: Per-frame feature width ``F = 84 + 12 + semg_channels``
        (104 with the default 8 channels).
    """
    return BOTH_HANDS_FEATURES + IMU_FEATURES + int(semg_channels)


def normalize_hand_keypoints(keypoints_xy, present=True, min_scale=1e-4):
    """Normalize one hand's keypoints to position-invariant coordinates.

    Centers on the wrist (keypoint 0) and divides by the maximum
    Euclidean distance from the wrist across all 21 keypoints, so the
    hand's overall size is scaled to a unit-ish extent. Any NaN/Inf is
    sanitized to 0.0.

    Args:
        keypoints_xy (np.ndarray | None): Array of shape (21, 2) with the
            hand's (x, y) landmarks, or None for a missing hand.
        present (bool): Whether the hand is currently tracked. When
            False, a zero vector is returned.
        min_scale (float): Minimum allowed max-distance from the wrist.
            Sequences with a smaller extent (degenerate or fully
            collapsed hands) are treated as missing.

    Returns:
        np.ndarray: float32 vector of shape (42,) — 0.0-filled when the
        hand is missing/degenerate, otherwise the centered + scaled
        coordinates (or all zeros if scaling could not be computed).
    """
    z = np.zeros(HAND_FEATURES, dtype=np.float32)
    if not present or keypoints_xy is None:
        return z

    kp = np.asarray(keypoints_xy, dtype=np.float32)
    if kp.shape != (NUM_KEYPOINTS, 2):
        raise ValueError(
            f"keypoints_xy must have shape (21, 2), got {kp.shape}"
        )

    # Sanitize any NaN/Inf landmarks up front so the distance/scale math
    # below stays finite (a NaN max-dist would poison every coordinate).
    kp = np.where(np.isfinite(kp), kp, 0.0)

    # Treat fully zero input as missing.
    if not np.any(kp):
        return z

    wrist = kp[0]
    centered = kp - wrist
    max_dist = float(np.max(np.linalg.norm(centered, axis=1)))

    # Degenerate scale (all keypoints collapsed on the wrist).
    if max_dist < min_scale:
        return z

    normalized = centered / max_dist
    # Sanitize any NaN/Inf produced by the arithmetic above.
    normalized = np.where(np.isfinite(normalized), normalized, 0.0)
    return normalized.reshape(-1).astype(np.float32)


def build_frame_feature(
    left_hand_xy,
    right_hand_xy,
    left_present=True,
    right_present=True,
    left_imu=None,
    right_imu=None,
    semg_channels=DEFAULT_SEMG_CHANNELS,
):
    """Build a single per-frame feature vector of shape (F,).

    Ordering: ``[left_hand(42), right_hand(42), left_imu(6),
    right_imu(6), reserved_semg(semg_channels)]``.

    Args:
        left_hand_xy (np.ndarray | None): (21, 2) landmarks for left hand.
        right_hand_xy (np.ndarray | None): (21, 2) landmarks for right hand.
        left_present (bool): Whether the left hand is tracked.
        right_present (bool): Whether the right hand is tracked.
        left_imu (np.ndarray | None): Optional 6-DOF IMU (3 accel + 3 gyro)
            for the left hand; missing -> 0.0.
        right_imu (np.ndarray | None): Optional 6-DOF IMU for the right
            hand; missing -> 0.0.
        semg_channels (int): Number of reserved sEMG channels (default 8),
            always zero-filled for now.

        Returns:
            np.ndarray: float32 vector of shape (get_feature_dim(semg_channels),).
        """
    left_hand = normalize_hand_keypoints(left_hand_xy, present=left_present)
    right_hand = normalize_hand_keypoints(right_hand_xy, present=right_present)

    left_imu = _to_imu_vector(left_imu)
    right_imu = _to_imu_vector(right_imu)

    semg = np.zeros(int(semg_channels), dtype=np.float32)

    frame = np.concatenate([left_hand, right_hand, left_imu, right_imu, semg])
    return frame.astype(np.float32)


def build_window_tensor(frames, window_size=WINDOW_SIZE, pad_mode="pre"):
    """Convert a (T, F) sequence into a fixed-size (window_size, F) array.

    Args:
        frames (np.ndarray): Sequence of frame features, shape (T, F) or
            (T, window_size) when already window-shaped.
        window_size (int): Target number of frames (default 30).
        pad_mode (str): Where to zero-pad when T < window_size — ``"pre"``
            pads at the start (aligned to the most recent frames),
            ``"post"`` pads at the end.

    Returns:
        np.ndarray: float32 array of shape (window_size, F), with any
        NaN/Inf sanitized to 0.0.
    """
    if pad_mode not in ("pre", "post"):
        raise ValueError(f"pad_mode must be 'pre' or 'post', got {pad_mode!r}")

    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2:
        raise ValueError(
            f"frames must be 2D (T, F), got shape {frames.shape}"
        )

    t, f = frames.shape
    if t == window_size:
        out = np.array(frames, dtype=np.float32, copy=True)
    elif t > window_size:
        out = np.array(frames[-window_size:], dtype=np.float32, copy=True)
    else:
        pad = np.zeros((window_size - t, f), dtype=np.float32)
        if pad_mode == "pre":
            out = np.concatenate([pad, frames], axis=0)
        else:
            out = np.concatenate([frames, pad], axis=0)

    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


def _to_imu_vector(imu):
    """Coerce an IMU reading to a length-6 float32 vector (0.0 if missing)."""
    z = np.zeros(6, dtype=np.float32)
    if imu is None:
        return z
    vec = np.asarray(imu, dtype=np.float32).reshape(-1)
    if vec.shape[0] != 6:
        raise ValueError(f"IMU must have 6 values (3 accel + 3 gyro), got {vec.shape[0]}")
    return np.where(np.isfinite(vec), vec, 0.0).astype(np.float32)
