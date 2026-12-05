"""Dataset layer for Model A: The Sign Spotter.

Turn raw clip recordings (hand keypoints, IMU, sEMG) into fixed-size
``(window_size, F)`` window tensors ready for PyTorch. Builds on
``model_a.features`` so every path stays pure NumPy ``float32`` and runs
on the Jetson Orin Nano CPU.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from model_a.features import (
    DEFAULT_SEMG_CHANNELS,
    WINDOW_SIZE,
    build_frame_feature,
    build_window_tensor,
    get_feature_dim,
    load_label_map,
)

try:  # Optional dependency — only needed for NinaPro .mat fixtures/sources.
    import scipy.io  # noqa: F401  (kept so the optional import is explicit)
    from scipy.io import loadmat as _scipy_loadmat
except ImportError:  # pragma: no cover - exercised only on machines w/o scipy
    _scipy_loadmat = None

_log = logging.getLogger("model_a.dataset")

#: Runtime sampling rate (Hz) that all raw recordings are resampled to.
TARGET_FPS = 30.0

#: Slice of the per-frame feature vector holding the sEMG channels
#: (the layout is [left_hand(42), right_hand(42), left_imu(6), right_imu(6),
#: semg(8)] — see ``features.build_frame_feature``).
SEMG_SLICE = slice(96, 104)

# ---------------------------------------------------------------------------
# Clip record
# ---------------------------------------------------------------------------


@dataclass
class ClipRecord:
    """One raw recording: per-frame hand/IMU/sEMG observations.

    All temporal arrays share the same number of frames ``T`` (or are
    ``None`` when the modality was not captured). Hands use the MediaPipe
    convention: ``(T, 21, 2)`` landmark coordinates, with a parallel
    ``present`` mask marking frames where the hand tracker had a valid
    detection.
    """

    clip_id: str
    subject_id: str
    session_id: str
    gloss: str
    left_hand_xy: np.ndarray | None = None  # (T, 21, 2)
    right_hand_xy: np.ndarray | None = None  # (T, 21, 2)
    left_present: np.ndarray | None = None  # (T,) bool
    right_present: np.ndarray | None = None  # (T,) bool
    left_imu: np.ndarray | None = None  # (T, 6)
    right_imu: np.ndarray | None = None  # (T, 6)
    semg_rms: np.ndarray | None = None  # (T, semg_channels)

    @property
    def group_id(self) -> str:
        """Leave-one-subject-out grouping key."""
        return f"{self.subject_id}:{self.session_id}"


# ---------------------------------------------------------------------------
# Gloss normalization & strict array guards
# ---------------------------------------------------------------------------


def normalize_gloss(raw) -> str:
    """Fold a raw annotation string into label-map form.

    ``"thank you"`` / ``"Thank_You"`` / ``"THANK YOU"`` all collapse
    to ``"THANK_YOU"`` (strip, uppercase, spaces -> underscores).

    Args:
        raw: Raw gloss value from a dataset annotation.

    Returns:
        str: Normalized gloss name as used in ``labels.json``.
    """
    return str(raw).strip().upper().replace(" ", "_")


_ARRAY_FIELDS = (
    "left_hand_xy",
    "right_hand_xy",
    "left_present",
    "right_present",
    "left_imu",
    "right_imu",
    "semg_rms",
)


def sanitize_clip_record(clip: ClipRecord, source: str = "") -> ClipRecord:
    """Strict guard: ClipRecord arrays must be float32 and NaN/Inf-free.

    Coerces every temporal float array to ``np.float32`` and replaces any
    non-finite value with ``0.0``, logging a warning with the clip id and
    per-array counts so a noisy upstream source is never silently ignored.
    Presence masks are coerced to ``bool``. Returns either the same record
    (when nothing changed) or a ``dataclasses.replace`` copy.

    Args:
        clip (ClipRecord): The record to sanitize.
        source (str): Optional provenance label for log messages.

    Returns:
        ClipRecord: A record whose arrays are ``float32`` + finite.
    """
    updates = {}
    for name in _ARRAY_FIELDS:
        arr = getattr(clip, name)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if name in ("left_present", "right_present"):
            updates[name] = arr.astype(bool)
            continue
        arr = arr.astype(np.float32) if arr.dtype != np.float32 else arr
        n_bad = int(np.count_nonzero(~np.isfinite(arr)))
        if n_bad:
            _log.warning(
                "sanitizing %d non-finite value(s) in %s%s.%s",
                n_bad,
                f"{source}:" if source else "",
                clip.clip_id,
                name,
            )
            arr = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
        updates[name] = arr
    if not updates:
        return clip
    return dataclasses.replace(clip, **updates)


# ---------------------------------------------------------------------------
# Frame / window construction
# ---------------------------------------------------------------------------


def clip_to_frame_matrix(clip: ClipRecord, semg_channels: int = 8) -> np.ndarray:
    """Build the ``(T, F)`` float32 frame matrix for a clip.

    Orders each frame as ``[left_hand(42), right_hand(42), left_imu(6),
    right_imu(6), reserved_semg(semg_channels)]`` (see
    ``build_frame_feature``). The last ``semg_channels`` columns are
    filled with ``clip.semg_rms`` when provided (NaN/Inf sanitized to
    0.0) and with zeros otherwise.

    Args:
        clip (ClipRecord): The clip to convert.
        semg_channels (int): Number of sEMG feature channels (default 8).

    Returns:
        np.ndarray: ``(T, F)`` float32 frame matrix.

    Raises:
        ValueError: If the clip carries no temporal arrays at all.
    """
    t = _clip_length(clip)
    if t <= 0:
        raise ValueError(f"clip {clip.clip_id!r} has no temporal data")

    f = get_feature_dim(semg_channels)
    frames = np.zeros((t, f), dtype=np.float32)

    for i in range(t):
        frames[i] = build_frame_feature(
            left_hand_xy=_at(clip.left_hand_xy, i),
            right_hand_xy=_at(clip.right_hand_xy, i),
            left_present=_present(clip.left_present, i),
            right_present=_present(clip.right_present, i),
            left_imu=_at(clip.left_imu, i),
            right_imu=_at(clip.right_imu, i),
            semg_channels=semg_channels,
        )

    if clip.semg_rms is not None:
        semg = np.asarray(clip.semg_rms, dtype=np.float32)
        if semg.ndim == 1 and semg.shape[0] == t:
            semg = np.tile(semg[:, None], (1, semg_channels))
        if semg.shape != (t, semg_channels):
            raise ValueError(
                f"clip {clip.clip_id!r}: semg_rms has shape {semg.shape}, "
                f"expected (T={t}, semg_channels={semg_channels})"
            )
        semg = np.where(np.isfinite(semg), semg, 0.0)
        frames[:, -semg_channels:] = semg

    return frames.astype(np.float32)


def extract_sliding_windows(
    clip: ClipRecord,
    label_to_id: dict,
    window_size: int = WINDOW_SIZE,
    stride: int = 10,
    semg_channels: int = DEFAULT_SEMG_CHANNELS,
    map_unknown_to_idle: bool = False,
) -> list[dict]:
    """Cut a clip into fixed-size sliding windows.

    Args:
        clip (ClipRecord): Source clip.
        label_to_id (dict): Label map (see ``features.load_label_map``).
        window_size (int): Target frames per window (default 30).
        stride (int): Step between window starts (default 10).
        semg_channels (int): sEMG feature width (default 8).
        map_unknown_to_idle (bool): If True, glosses absent from
            ``label_to_id`` are mapped to ``label_to_id["IDLE"]``;
            otherwise the clip is skipped (empty result).

    Returns:
        list[dict]: One dict per window with keys ``"window"`` ((30, F)
        float32), ``"label"`` (int), ``"subject_id"``, ``"session_id"``,
        ``"group_id"``, ``"clip_id"``.
    """
    if clip.gloss not in label_to_id:
        if not map_unknown_to_idle:
            return []  # skip clip
        try:
            label = label_to_id["IDLE"]
        except KeyError:
            raise KeyError(
                "map_unknown_to_idle=True requires an 'IDLE' entry in label_to_id"
            )
    else:
        label = label_to_id[clip.gloss]

    frames = clip_to_frame_matrix(clip, semg_channels=semg_channels)
    t = frames.shape[0]

    if t <= window_size:
        starts = [0]
    else:
        last_start = t - window_size
        starts = list(range(0, last_start + 1, stride))
        if starts[-1] != last_start:  # always cover the sequence tail
            starts.append(last_start)

    windows = []
    for start in starts:
        window = build_window_tensor(
            frames[start : start + window_size],
            window_size=window_size,
            pad_mode="pre",
        )
        windows.append(
            {
                "window": window,
                "label": label,
                "subject_id": clip.subject_id,
                "session_id": clip.session_id,
                "group_id": clip.group_id,
                "clip_id": clip.clip_id,
            }
        )
    return windows


# ---------------------------------------------------------------------------
# Dataset adapter loaders
# ---------------------------------------------------------------------------

#: Keys stored inside a normalized ``.npz`` clip file. Any subset is valid.
_NPZ_KEYS = (
    "left_hand_xy",
    "right_hand_xy",
    "left_present",
    "right_present",
    "left_imu",
    "right_imu",
    "semg_rms",
)


def load_manifest_clips(manifest_path: str | Path) -> list[ClipRecord]:
    """Load clips from a JSON manifest referencing per-clip ``.npz`` files.

    Manifest schema (top level is either a list or a dict with a
    ``"clips"`` key)::

        {
          "clips": [
            {
              "clip_id": "s01_hello_001",
              "subject_id": "S01",
              "session_id": "A",
              "gloss": "HELLO",
              "npz_path": "S01/A/s01_hello_001.npz"
            },
            ...
          ]
        }

    ``npz_path`` is resolved relative to the manifest's directory. Each
    ``.npz`` may carry any of: ``left_hand_xy`` (T,21,2),
    ``right_hand_xy`` (T,21,2), ``left_present`` / ``right_present``
    (T,) bool, ``left_imu`` / ``right_imu`` (T,6), ``semg_rms``
    (T,semg_channels). This normalized layout is what any preprocessing
    pipeline (SIGMA-ASL, NinaPro, custom recordings) should emit, so all
    datasets load through the same path.

    Args:
        manifest_path (str | Path): Path to the manifest JSON.

    Returns:
        list[ClipRecord]: One record per manifest entry.

    Raises:
        FileNotFoundError: If the manifest or any referenced ``.npz`` is
            missing, with a description of the expected layout.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}\n"
            "Expected a JSON file with a top-level list of clip entries or "
            "a dict keyed by 'clips'. See load_manifest_clips docs."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("clips")
    if not isinstance(data, list):
        raise TypeError(
            f"Manifest {manifest_path} must be a list or dict with 'clips'"
        )

    clips = []
    base_dir = manifest_path.parent
    for entry in data:
        npz_rel = entry.get("npz_path")
        if not npz_rel:
            raise ValueError(
                f"Manifest entry {entry.get('clip_id', '?')!r} has no 'npz_path'"
            )
        npz_path = (base_dir / npz_rel).resolve()
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Clip file not found: {npz_path}\n"
                f"Referenced by manifest {manifest_path} for clip "
                f"{entry.get('clip_id', '?')!r}. Expected an .npz archive "
                f"with keys: {', '.join(_NPZ_KEYS)}."
            )

        with np.load(npz_path, allow_pickle=False) as loader:
            clips.append(
                sanitize_clip_record(
                    ClipRecord(
                        clip_id=str(entry["clip_id"]),
                        subject_id=str(entry["subject_id"]),
                        session_id=str(entry["session_id"]),
                        gloss=str(entry["gloss"]),
                        **_npz_to_fields(loader),
                    ),
                    source="manifest",
                )
            )
    return clips


def _default_labels_path() -> Path:
    """Canonical ``labels.json`` next to this module."""
    return Path(__file__).resolve().parent / "labels.json"


# ---------------------------------------------------------------------------
# SIGMA-ASL raw-clip parser
# ---------------------------------------------------------------------------
#
# Accepted clip artifacts (any mix under ``<root>/<subject>/<session>/``):
#   * ``<clip>.json``  — one JSON document with keypoints + IMU + metadata
#   * ``<clip>.npz``   — NumPy keypoint/IMU arrays + sibling ``<clip>.json``
#   * ``<clip>.npy``   — a single keypoint stream + sibling ``<clip>.json``
#
# Keypoints may be ``left_hand_xy``/``right_hand_xy`` ((T,21,2) each) or a
# generic ``keypoints``/``hand_landmarks`` stream of shape (T,21,2) [single
# hand -> dominant/right] or (T,42,2) [left then right]. Wrist IMU may be
# ``left_imu``/``right_imu`` ((T,6) = acc_xyz+gyro_xyz) or separate
# ``*_imu_acc`` (T,3) + ``*_imu_gyro`` (T,3) arrays. Metadata fields:
# ``gloss``/``label``, ``signer_id``/``subject_id``, ``session_id``,
# ``fps``.


_KP_ALIASES = (
    "keypoints",
    "hand_landmarks",
    "keypoints_2d",
    "pose_2d",
    "landmarks",
    "hand_keypoints",
)


def _pick_array(arrays: dict, *keys):
    """Return the first present array among ``keys`` (None-safe)."""
    for key in keys:
        v = arrays.get(key)
        if v is not None:
            return np.asarray(v)
    return None


def _first_scalar(data: dict, *keys, default=None):
    """Return the first present scalar value among ``keys``.

    Accepts 0-d arrays, (1,) / (1,1) arrays, plain Python scalars and
    short lists/strings; the first element is used for wrapped values.
    """
    for key in keys:
        v = data.get(key)
        if v is None:
            continue
        arr = np.asarray(v)
        if arr.ndim == 0:
            return arr.item()
        flat = arr.reshape(-1)
        if flat.size:
            return flat[0].item()
    return default


def _is_array_like(v) -> bool:
    """JSON value classifier: nested/typed lists are arrays, scalars aren't."""
    if isinstance(v, (list, tuple)):
        return bool(v) and isinstance(v[0], (list, tuple, float, int))
    return False


def _load_sibling_json(path: Path) -> dict:
    """Optional ``<stem>.json`` annotation next to an .npz/.npy clip."""
    ann_path = path.with_suffix(".json")
    if not ann_path.is_file():
        return {}
    with open(ann_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sigma_load_raw(path: Path) -> tuple[dict, dict]:
    """Load a SIGMA-ASL clip file into ``(arrays, annotation)``.

    ``arrays`` holds every temporal NumPy array and ``annotation`` the
    scalar metadata; for .npz/.npy clips the sibling ``<stem>.json`` is
    merged underneath any array already stored in the file itself, so a
    clip's own arrays always win over its annotation copy.
    """
    if path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        arrays = {k: np.asarray(v) for k, v in data.items() if _is_array_like(v)}
        ann = {k: v for k, v in data.items() if not _is_array_like(v)}
        return arrays, ann
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as loader:
            arrays = {k: np.asarray(loader[k]) for k in loader.files}
    elif path.suffix == ".npy":
        arrays = {"keypoints": np.load(path)}
    else:
        raise ValueError(f"unsupported SIGMA-ASL clip format: {path.suffix}")
    ann = _load_sibling_json(path)
    arrays = {**{k: np.asarray(v) for k, v in ann.items() if _is_array_like(v)}, **arrays}
    return arrays, ann


def _sigma_meta(arrays: dict, ann: dict, key_map: tuple[str, ...], default):
    """Resolve a metadata field, preferring the annotation (JSON) then arrays."""
    value = _first_scalar(ann, *key_map, default=None)
    if value is None:
        value = _first_scalar(arrays, *key_map, default=None)
    return default if value is None else value


def _as_hand21(arr, name: str) -> np.ndarray:
    """Coerce an explicit hand-keypoint array to (T, 21, 2) float32."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2 and a.shape[-1] != 2 and a.shape[1] % 2 == 0:
        a = a.reshape(a.shape[0], -1, 2)  # flat (T, 42) x/y pairs
    if a.ndim != 3 or a.shape[-1] != 2:
        raise ValueError(f"{name} must be (T, 21, 2); got {a.shape}")
    if a.shape[1] != 21:
        raise ValueError(f"{name} must have 21 landmarks; got {a.shape[1]}")
    return a


def _split_sigma_hands(arrays: dict) -> tuple:
    """Split raw SIGMA-ASL keypoint data into (left, right) (T,21,2) arrays."""
    left_raw = _pick_array(
        arrays, "left_hand_xy", "left_hand", "left_hand_keypoints"
    )
    right_raw = _pick_array(
        arrays, "right_hand_xy", "right_hand", "right_hand_keypoints"
    )
    if left_raw is not None or right_raw is not None:
        left = _as_hand21(left_raw, "left_hand_xy") if left_raw is not None else None
        right = _as_hand21(right_raw, "right_hand_xy") if right_raw is not None else None
        return left, right

    kp = _pick_array(arrays, *_KP_ALIASES)
    if kp is None:
        return None, None
    a = np.asarray(kp, dtype=np.float32)
    if a.ndim == 2 and a.shape[1] % 2 == 0:
        a = a.reshape(a.shape[0], -1, 2)  # flat (T, C) x/y pairs
    if a.ndim != 3 or a.shape[-1] != 2:
        raise ValueError(
            f"SIGMA-ASL keypoints must be (T, N, 2); got {a.shape}"
        )
    n = a.shape[1]
    if n == 21:  # single hand -> dominant (right) hand
        return None, a
    if n == 42:  # two hands: left then right
        return a[:, :21], a[:, 21:]
    raise ValueError(
        f"SIGMA-ASL keypoint count {n} is not supported; expected 21 (one hand) "
        f"or 42 (two hands), or explicit left_hand_xy/right_hand_xy keys"
    )


def _extract_side_imu(arrays: dict, side: str):
    """Wrist IMU for one side as (T, 6) float32: [acc_xyz, gyro_xyz]."""
    combined = _pick_array(arrays, f"{side}_imu")
    if combined is not None:
        c = np.asarray(combined, dtype=np.float32)
        if c.ndim == 2 and c.shape[1] == 6:
            return c
    acc = _pick_array(arrays, f"{side}_imu_acc", f"{side}_acc")
    gyro = _pick_array(arrays, f"{side}_imu_gyro", f"{side}_gyro")
    if acc is not None and gyro is not None:
        a, g = np.asarray(acc, np.float32), np.asarray(gyro, np.float32)
        if a.ndim == 2 and a.shape[1] == 3 and g.ndim == 2 and g.shape[1] == 3:
            return np.concatenate([a, g], axis=1)
    if acc is not None:
        a = np.asarray(acc, dtype=np.float32)
        if a.ndim == 2 and a.shape[1] == 3:
            return np.concatenate([a, np.zeros((a.shape[0], 3), np.float32)], axis=1)
    return None


def _present_mask(kp) -> np.ndarray | None:
    """Per-frame presence from non-zero landmarks (None when no keypoints)."""
    if kp is None:
        return None
    return np.any(np.asarray(kp) != 0.0, axis=(1, 2))


def _resample_linear(arr: np.ndarray, src_fps: float, target_fps: float) -> np.ndarray:
    """Linear-interpolate a (T, ...) float array from src to target fps."""
    t = arr.shape[0]
    n = max(1, round(t * target_fps / src_fps))
    if n == t:
        return arr
    src_idx = np.arange(t, dtype=np.float64)
    dst_idx = np.linspace(0.0, t - 1.0, n)
    flat = arr.astype(np.float64).reshape(t, -1)
    out = np.empty((n, flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(dst_idx, src_idx, flat[:, c])
    return out.reshape((n,) + arr.shape[1:]).astype(np.float32)


def _resample_nearest(arr: np.ndarray, src_fps: float, target_fps: float) -> np.ndarray:
    """Nearest-neighbor resample for masks/labels (keeps dtype)."""
    t = arr.shape[0]
    n = max(1, round(t * target_fps / src_fps))
    if n == t:
        return arr
    idx = np.round(np.linspace(0.0, t - 1.0, n)).astype(np.int64)
    return arr[idx]


def _resample_clip_arrays(arrays: dict, src_fps, target_fps: float) -> dict:
    """Resample every temporal array in a SIGMA-ASL clip to target_fps."""
    if src_fps is None or abs(float(src_fps) - target_fps) <= 1e-6:
        return arrays
    out = {}
    for name, arr in arrays.items():
        if arr.ndim == 0:
            out[name] = arr
        elif arr.dtype == bool:
            out[name] = _resample_nearest(arr, src_fps, target_fps)
        else:
            out[name] = _resample_linear(arr, src_fps, target_fps)
    return out


def _still_mask(
    left_xy, right_xy, left_imu, right_imu, kp_vel_max: float, imu_da_max: float
) -> np.ndarray:
    """Per-frame 'low motion' mask from keypoint velocity + IMU dynamics.

    A frame is considered rest only when *every* available modality is
    quiet: mean frame-to-frame keypoint displacement below
    ``kp_vel_max`` and per-frame wrist accelerometer delta (dynamic
    acceleration, gravity cancels in the difference) below
    ``imu_da_max``.
    """
    lengths = [len(a) for a in (left_xy, right_xy, left_imu, right_imu) if a is not None]
    if not lengths:
        return np.zeros(0, dtype=bool)
    t = max(lengths)
    still = np.ones(t, dtype=bool)
    for kp in (left_xy, right_xy):
        if kp is None:
            continue
        speed = np.linalg.norm(np.diff(kp, axis=0), axis=-1).mean(axis=-1)
        still[:-1] &= speed <= kp_vel_max
    for imu in (left_imu, right_imu):
        if imu is None:
            continue
        dyn_acc = np.linalg.norm(np.diff(imu[:, :3], axis=0), axis=-1)
        still[:-1] &= dyn_acc <= imu_da_max
    return still


def _contiguous_runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Contiguous True runs of ``mask`` as inclusive ``(start, end)`` pairs."""
    runs = []
    start = None
    for i, v in enumerate(list(np.asarray(mask, dtype=bool)) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i - 1))
            start = None
    return runs


def _sigma_parse_one(
    path: Path,
    subject_fallback: str,
    session_fallback: str,
    label_to_id: dict | None,
    cfg: dict,
) -> list[ClipRecord]:
    """Parse a single SIGMA-ASL clip file into (sign + idle) ClipRecords."""
    if label_to_id is None:
        label_to_id = load_label_map(_default_labels_path())[0]
    arrays, ann = _sigma_load_raw(path)

    gloss_raw = _sigma_meta(
        arrays, ann, ("gloss", "label"), default=None
    )
    gloss = "IDLE" if gloss_raw is None else normalize_gloss(gloss_raw)
    subject_id = str(
        _sigma_meta(arrays, ann, ("signer_id", "subject_id", "signer", "subject"),
                    default=subject_fallback)
    )
    session_id = str(
        _sigma_meta(arrays, ann, ("session_id", "session", "trial_id"),
                    default=session_fallback)
    )
    fps = _sigma_meta(arrays, ann, ("fps", "frame_rate", "sample_rate"), default=None)
    if fps is not None:
        fps = float(fps)

    arrays = _resample_clip_arrays(arrays, fps, cfg["target_fps"])

    left_xy, right_xy = _split_sigma_hands(arrays)
    left_imu = _extract_side_imu(arrays, "left")
    right_imu = _extract_side_imu(arrays, "right")
    if left_xy is None and right_xy is None and left_imu is None and right_imu is None:
        _log.info("skipping SIGMA-ASL clip %s: no keypoints or IMU found", path)
        return []

    # Per-frame presence: prefer explicit masks, derive from landmarks else.
    left_present = _pick_array(arrays, "left_present")
    if left_present is None:
        left_present = _present_mask(left_xy)
    right_present = _pick_array(arrays, "right_present")
    if right_present is None:
        right_present = _present_mask(right_xy)

    if gloss not in label_to_id:
        if not cfg["include_unmapped_as_idle"]:
            _log.info(
                "skipping SIGMA-ASL clip %s: gloss %r not in label map", path, gloss
            )
            gloss = None
        else:
            gloss = "IDLE"

    clip_id = f"{subject_id}_{session_id}_{path.stem}"
    records: list[ClipRecord] = []
    if gloss is not None:
        records.append(
            ClipRecord(
                clip_id=clip_id,
                subject_id=subject_id,
                session_id=session_id,
                gloss=gloss,
                left_hand_xy=left_xy,
                right_hand_xy=right_xy,
                left_present=left_present,
                right_present=right_present,
                left_imu=left_imu,
                right_imu=right_imu,
            )
        )

    # Sample IDLE segments from low-motion runs so IDLE is well represented
    # without leaking active sign frames (still-mask excludes them).
    if cfg["sample_idle_segments"]:
        still = _still_mask(
            left_xy, right_xy, left_imu, right_imu,
            cfg["idle_kp_vel_max"], cfg["idle_imu_da_max"],
        )
        for k, (s, e) in enumerate(
            _contiguous_runs(still, min_len=cfg["idle_min_frames"])
        ):
            records.append(
                ClipRecord(
                    clip_id=f"{clip_id}__idle_{k:02d}",
                    subject_id=subject_id,
                    session_id=session_id,
                    gloss="IDLE",
                    left_hand_xy=left_xy[s : e + 1] if left_xy is not None else None,
                    right_hand_xy=(
                        right_xy[s : e + 1] if right_xy is not None else None
                    ),
                    left_present=(
                        left_present[s : e + 1] if left_present is not None else None
                    ),
                    right_present=(
                        right_present[s : e + 1] if right_present is not None else None
                    ),
                    left_imu=left_imu[s : e + 1] if left_imu is not None else None,
                    right_imu=right_imu[s : e + 1] if right_imu is not None else None,
                )
            )
    return [sanitize_clip_record(r, source=path.name) for r in records]


def parse_sigma_asl_dir(
    root_dir: str | Path,
    label_to_id: dict | None = None,
    *,
    target_fps: float = TARGET_FPS,
    include_unmapped_as_idle: bool = False,
    sample_idle_segments: bool = True,
    idle_kp_vel_max: float = 0.01,
    idle_imu_da_max: float = 0.05,
    idle_min_frames: int = WINDOW_SIZE,
) -> list[ClipRecord]:
    """Parse a raw SIGMA-ASL clip directory into ClipRecords.

    Expected layout (clips may be a mix of JSON / NPZ / NPY artifacts):

        <root_dir>/<subject_id>/<session_id>/<clip_id>.json|.npz|.npy

    Each clip carries frame-level 2D hand keypoints (a (T,21,2) single hand
    or (T,42,2) two-hand stream, or explicit ``left_hand_xy``/
    ``right_hand_xy`` arrays) plus optional left/right wrist IMU streams
    (``{side}_imu`` (T,6) or ``{side}_imu_acc`` + ``{side}_imu_gyro``) and
    metadata (``gloss``/``label``, ``signer_id``/``subject_id``,
    ``session_id``, ``fps``) either embedded in the file (JSON / NPZ scalar
    arrays) or in a sibling ``<clip_id>.json`` annotation.

    Keypoints and wrist IMU are linearly resampled to ``target_fps`` (30 Hz)
    whenever the source ``fps`` differs. Glosses are normalized
    (``HELLO``/``hello`` -> ``HELLO``) and mapped through ``label_to_id``;
    unknown glosses are skipped entirely unless
    ``include_unmapped_as_idle=True``. When ``sample_idle_segments`` is set,
    contiguous low-motion / pre-sign / post-sign rest segments (keypoint
    velocity < ``idle_kp_vel_max`` and IMU dynamic acceleration <
    ``idle_imu_da_max``) are emitted as extra ``IDLE`` ClipRecords, so IDLE
    is well represented without leaking active sign frames.

    Args:
        root_dir (str | Path): Dataset root.
        label_to_id (dict | None): Label map (see
            ``features.load_label_map``); defaults to ``labels.json``.
        target_fps (float): Resampling frame rate (default 30 Hz).
        include_unmapped_as_idle (bool): Map unknown glosses to "IDLE"
            instead of skipping them (default False).
        sample_idle_segments (bool): Emit IDLE records from low-motion
            rest runs (default True).
        idle_kp_vel_max (float): Max mean frame-to-frame keypoint
            displacement (raw units) for a frame to count as rest.
        idle_imu_da_max (float): Max per-frame wrist accelerometer delta
            (m/s^2) for a frame to count as rest.
        idle_min_frames (int): Minimum rest-run length (target frames)
            to emit as an IDLE record (default ``WINDOW_SIZE``).

    Returns:
        list[ClipRecord]: Parsed sign + IDLE records with ``subject_id``
        and ``session_id`` populated for ``group_safe_split``.

    Raises:
        FileNotFoundError: If the raw folder does not exist or contains
            no clip files, with expected layout instructions.
        ValueError: If a clip's keypoint data cannot be interpreted.
    """
    root_dir = Path(root_dir)
    if label_to_id is None:
        label_to_id = load_label_map(_default_labels_path())[0]

    layout_hint = (
        "Expected directory layout:\n"
        "    <root_dir>/<subject_id>/<session_id>/<clip_id>.json|.npz|.npy\n\n"
        "Each clip file must carry 2D hand/upper-body keypoints "
        "((T,21,2) or (T,42,2), or left_hand_xy/right_hand_xy arrays), "
        "optionally left/right wrist IMU (\"{side}_imu\" or "
        "\"{side}_imu_acc\" + \"{side}_imu_gyro\") and metadata "
        "(gloss/label, signer_id/subject_id, session_id, fps) in-file or "
        "in a sibling <clip_id>.json."
    )
    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"SIGMA-ASL dataset folder not found: {root_dir}\n\n{layout_hint}"
        )

    data_files = sorted(
        [p for p in root_dir.rglob("*.npz") if p.is_file()]
        + [p for p in root_dir.rglob("*.npy") if p.is_file()]
    )
    annot_stems = {p.stem for p in data_files}
    json_clips = sorted(
        p
        for p in root_dir.rglob("*.json")
        if p.is_file() and p.stem not in annot_stems
    )
    ordered = data_files + json_clips
    if not ordered:
        raise FileNotFoundError(
            f"No SIGMA-ASL clip files (.json/.npz/.npy) found under {root_dir}.\n\n"
            f"{layout_hint}"
        )

    cfg = {
        "target_fps": float(target_fps),
        "include_unmapped_as_idle": bool(include_unmapped_as_idle),
        "sample_idle_segments": bool(sample_idle_segments),
        "idle_kp_vel_max": float(idle_kp_vel_max),
        "idle_imu_da_max": float(idle_imu_da_max),
        "idle_min_frames": int(idle_min_frames),
    }
    records: list[ClipRecord] = []
    for path in ordered:
        rel = path.relative_to(root_dir)
        parts = rel.parts
        subject_fb = parts[0] if parts else "S00"
        session_fb = parts[1] if len(parts) >= 3 else "default"
        try:
            records.extend(
                _sigma_parse_one(path, subject_fb, session_fb, label_to_id, cfg)
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return records


def parse_ninapro_dir(
    root_dir: str | Path,
    label_to_id: dict | None = None,
    *,
    movement_map: dict[int, str] | None = None,
    semg_channels: int = DEFAULT_SEMG_CHANNELS,
    target_fps: float = TARGET_FPS,
    rms_window_s: float = 0.15,
    rms_mode: str = "centered",
    norm_mode: str = "mvc",
    mvc_quantile: float = 0.95,
    eps: float = 1e-6,
    dominant_wrist: str = "left",
    default_fs: float | None = None,
) -> list[ClipRecord]:
    """Parse NinaPro ``.mat``/``.npz`` recordings into sEMG ClipRecords.

    Each file (typically one per subject/session) carries raw forearm EMG:

    * ``emg`` — (T, 8|10|12|16) float; the first 8 ring channels are kept
      (``emg[:, :8]``),
    * ``restimulus`` (fallback ``stimulus``) — per-sample movement id;
      ``0`` marks rest,
    * ``rerepetition`` (fallback ``repetition``) — per-sample repetition id,
    * ``subject`` — subject id (used as ``subject_id``),
    * ``acc`` — optional (T, 3) forearm accelerometer,
    * ``emg_fs`` / ``fs`` / ``freq`` / ``sample_rate`` — optional sample
      rate; when absent defaults to 200 Hz for 8-channel (DB5-style) or
      2000 Hz for 10-channel (DB2-style) recordings.

    A causal or centered sliding-window RMS envelope is computed over a
    150-200 ms window (``int(rms_window_s * fs)`` samples), normalized
    per channel with a z-score or MVC-quantile rule (``eps`` prevents
    divide-by-zero), then resampled/decimated to ``target_fps`` (30 Hz).
    ``restimulus == 0`` runs become ``IDLE`` ClipRecords; non-zero movement
    ids are translated through the explicit ``movement_map`` into
    ``label_to_id`` (unmapped ids are ignored). The packed per-frame layout
    is ``[left_hand(42), right_hand(42), left_imu(6), right_imu(6),
    semg(8)]``: the 84 pose dims stay zero, the optional (z-scored) 3-axis
    ``acc`` is placed into the dominant-wrist IMU slots, and the 8 RMS
    channels land in indices ``[96:104]``.

    Args:
        root_dir (str | Path): Dataset root.
        label_to_id (dict | None): Label map; defaults to ``labels.json``.
        movement_map (dict[int, str] | None): Map of NinaPro movement ids
            to gloss names, e.g. ``{1: "HELLO", 2: "THANK_YOU"}``.
        semg_channels (int): sEMG columns per frame (default 8).
        target_fps (float): Resampled frame rate (default 30 Hz).
        rms_window_s (float): RMS envelope window in seconds (default 0.15).
        rms_mode (str): ``"centered"`` (default) or ``"causal"``.
        norm_mode (str): ``"mvc"`` (default) or ``"zscore"`` per-channel
            envelope normalization.
        mvc_quantile (float): Quantile used for MVC normalization
            (default 0.95).
        eps (float): Denominator safety epsilon (default 1e-6).
        dominant_wrist (str): ``"left"`` (default) or ``"right"`` — which
            IMU slots receive the 3-axis accelerometer.
        default_fs (float | None): Force the source sample rate instead of
            auto-detecting it.

    Returns:
        list[ClipRecord]: IDLE + mapped-movement records.

    Raises:
        FileNotFoundError: If the folder does not exist or holds no
            ``.mat``/``.npz`` files, with expected layout instructions.
        ImportError: If scipy is unavailable for ``.mat`` files.
        ValueError: If a file lacks ``emg``/``restimulus`` or has fewer
            than 8 EMG channels.
    """
    root_dir = Path(root_dir)
    if label_to_id is None:
        label_to_id = load_label_map(_default_labels_path())[0]
    if semg_channels != DEFAULT_SEMG_CHANNELS:
        raise ValueError(
            f"parse_ninapro_dir packs exactly {DEFAULT_SEMG_CHANNELS} sEMG "
            f"channels into the (T, {get_feature_dim(semg_channels)}) frame "
            f"layout; got semg_channels={semg_channels}"
        )

    layout_hint = (
        "Expected directory layout:\n"
        "    <root_dir>/**/<recording>.mat   or   <recording>.npz\n\n"
        "Each file must carry emg (T, C>=8), restimulus (per-sample movement "
        "id; 0 = rest), and optional acc (T,3), subject, emg_fs."
    )
    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"NinaPro dataset folder not found: {root_dir}\n\n{layout_hint}"
        )

    files = sorted(
        [p for p in root_dir.rglob("*.mat") if p.is_file()]
        + [p for p in root_dir.rglob("*.npz") if p.is_file()]
    )
    if not files:
        raise FileNotFoundError(
            f"No NinaPro .mat/.npz files found under {root_dir}.\n\n{layout_hint}"
        )
    if any(p.suffix == ".mat" for p in files) and _scipy_loadmat is None:
        raise ImportError(
            "scipy is required to parse NinaPro .mat files; install it with "
            "'pip install scipy'"
        )

    cfg = {
        "movement_map": dict(movement_map) if movement_map else {},
        "semg_channels": int(semg_channels),
        "target_fps": float(target_fps),
        "rms_window_s": float(rms_window_s),
        "rms_mode": rms_mode,
        "norm_mode": norm_mode,
        "mvc_quantile": float(mvc_quantile),
        "eps": float(eps),
        "dominant_wrist": dominant_wrist,
        "default_fs": default_fs,
    }
    records: list[ClipRecord] = []
    for path in files:
        records.extend(_ninapro_parse_one(path, root_dir, label_to_id, cfg))
    return records


def _flatten_mat_struct(data: dict) -> dict:
    """Recursively unwrap MATLAB struct/object arrays into plain dicts."""
    out = {}
    for key, value in data.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
            item = value.item()
            if isinstance(item, dict):
                out.update(_flatten_mat_struct(item))
                continue
            out[key] = item
        else:
            out[key] = value
    return out


@dataclasses.dataclass
class _NinaproRaw:
    """Raw per-file NinaPro fields resolved with fuzzy key fallbacks."""

    emg: np.ndarray
    restimulus: np.ndarray | None
    rerepetition: np.ndarray | None
    acc: np.ndarray | None
    subject: object
    fs: float


def _ninapro_load(path: Path) -> _NinaproRaw:
    """Load one NinaPro .mat/.npz file into resolved raw fields."""
    if path.suffix == ".mat":
        if _scipy_loadmat is None:
            raise ImportError(
                "scipy is required to parse NinaPro .mat files; install it with "
                "'pip install scipy'"
            )
        raw = _scipy_loadmat(str(path), squeeze_me=False, struct_as_record=False)
        data = _flatten_mat_struct(raw)
    else:
        with np.load(path, allow_pickle=False) as loader:
            data = {k: np.asarray(loader[k]) for k in loader.files}

    def field(*keys):
        for k in keys:
            if k in data:
                return data[k]
        return None

    emg = np.asarray(field("emg", "emg_raw"), dtype=np.float32)
    if emg.ndim != 2:
        raise ValueError(f"{path}: 'emg' must be (T, C), got {emg.shape}")
    n_ch = emg.shape[1]
    if n_ch < DEFAULT_SEMG_CHANNELS:
        raise ValueError(
            f"{path}: 'emg' has {n_ch} channels; at least 8 are required"
        )
    emg = emg[:, :DEFAULT_SEMG_CHANNELS]  # first 8 forearm ring channels

    restimulus = field("restimulus", "stimulus")
    if restimulus is not None:
        restimulus = np.asarray(restimulus).reshape(-1)
    rerepetition = field("rerepetition", "repetition")
    if rerepetition is not None:
        rerepetition = np.asarray(rerepetition).reshape(-1)
    acc = field("acc", "acceleration")
    if acc is not None:
        acc = np.asarray(acc, dtype=np.float32)
        if acc.ndim == 2 and 1 in acc.shape:
            acc = acc.reshape(-1, max(acc.shape))
        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f"{path}: 'acc' must be (T, 3), got {acc.shape}")

    fs = None
    for k in ("emg_fs", "fs", "freq", "sample_rate", "emg.fs"):
        v = field(k)
        if v is not None and fs is None:
            scalar = _first_scalar({k: v}, k)
            if scalar is not None:
                fs = float(scalar)
    if fs is None:
        fs = 2000.0 if n_ch == 10 else 200.0  # DB2 (10ch) vs DB5 (8ch)

    return _NinaproRaw(
        emg=emg,
        restimulus=restimulus,
        rerepetition=rerepetition,
        acc=acc,
        subject=field("subject"),
        fs=fs,
    )


def _semg_rms(emg: np.ndarray, win: int, mode: str) -> np.ndarray:
    """Sliding-window RMS envelope over ``emg`` (T, C) -> (T, C)."""
    t, c = emg.shape
    x2 = emg.astype(np.float64) ** 2
    cs = np.concatenate([np.zeros((1, c), dtype=np.float64), np.cumsum(x2, axis=0)])
    idx = np.arange(t)
    if mode == "causal":
        lo = np.maximum(0, idx - win + 1)
        hi = idx + 1
    else:  # centered (truncated at the edges)
        half = win // 2
        lo = np.maximum(0, idx - half)
        hi = np.minimum(t, idx + (win - half))
    sums = cs[hi] - cs[lo]
    counts = np.maximum(hi - lo, 1)[:, None].astype(np.float64)
    return np.sqrt(sums / counts)


def _normalize_semg(rms: np.ndarray, norm_mode: str, mvc_quantile: float, eps: float):
    """Per-channel envelope normalization: 'mvc' (quantile) or 'zscore'."""
    if norm_mode == "mvc":
        scale = np.quantile(rms, float(mvc_quantile), axis=0)
        return rms / (scale + eps)
    mean = rms.mean(axis=0)
    std = rms.std(axis=0)
    return (rms - mean) / (std + eps)


def _resample_to_len(arr: np.ndarray, src_len: int, dst_len: int) -> np.ndarray:
    """Linear interpolation from src_len to dst_len samples (float32 out)."""
    if dst_len == arr.shape[0]:
        return arr
    if arr.ndim == 0:
        return arr
    idx = np.linspace(0.0, src_len - 1.0, dst_len)
    flat = arr.astype(np.float64).reshape(src_len, -1)
    out = np.empty((dst_len, flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(idx, np.arange(src_len, dtype=np.float64), flat[:, c])
    return out.reshape((dst_len,) + arr.shape[1:]).astype(np.float32)


def _labels_to_len(labels: np.ndarray, src_len: int, dst_len: int) -> np.ndarray:
    """Nearest-neighbor resample for per-sample label vectors."""
    if dst_len == labels.shape[0]:
        return labels
    idx = np.round(np.linspace(0.0, src_len - 1.0, dst_len)).astype(np.int64)
    return labels[idx]


def _ninapro_parse_one(
    path: Path, root_dir: Path, label_to_id: dict | None, cfg: dict
) -> list[ClipRecord]:
    """Parse a single NinaPro file into per-segment ClipRecords."""
    if label_to_id is None:
        label_to_id = load_label_map(_default_labels_path())[0]
    raw = _ninapro_load(path)
    default_fs = cfg.get("default_fs")
    fs = float(default_fs) if default_fs is not None else float(raw.fs)
    t_src = raw.emg.shape[0]
    if t_src == 0:
        _log.info("skipping NinaPro file %s: empty emg", path)
        return []

    # --- RMS envelope + normalization + resample to target_fps ----------
    win = max(1, int(cfg["rms_window_s"] * fs))
    rms = _semg_rms(raw.emg, win, cfg["rms_mode"])
    rms_norm = _normalize_semg(rms, cfg["norm_mode"], cfg["mvc_quantile"], cfg["eps"])
    dst_len = max(1, round(t_src * cfg["target_fps"] / fs))
    rms_dst = _resample_to_len(rms_norm, t_src, dst_len).astype(np.float32)

    acc_dst = None
    if raw.acc is not None:
        acc = raw.acc.astype(np.float64)
        acc_norm = (acc - acc.mean(axis=0)) / (acc.std(axis=0) + cfg["eps"])
        acc_dst = _resample_to_len(acc_norm, t_src, dst_len).astype(np.float32)

    stim_src = raw.restimulus
    if stim_src is None:
        stim = np.zeros(dst_len, dtype=np.int64)
    else:
        stim = _labels_to_len(stim_src.astype(np.int64), t_src, dst_len)
    rep = raw.rerepetition
    if rep is not None:
        rep = _labels_to_len(rep.astype(np.int64), t_src, dst_len)

    # --- Subject / session ----------------------------------------------
    subject_value = raw.subject
    if subject_value is None:
        rel = path.relative_to(root_dir).parts
        subject_id = rel[0] if rel else "U"
    else:
        sval = _first_scalar({"subject": subject_value}, "subject")
        if sval is None:
            subject_id = "U"
        elif isinstance(sval, str):
            subject_id = sval
        else:
            subject_id = f"S{int(sval)}"
    session_id = path.stem

    records: list[ClipRecord] = []
    # One record per contiguous (stimulus, repetition) run.
    boundaries = [0]
    prev = stim[0]
    for i in range(1, dst_len):
        if stim[i] != prev:
            boundaries.append(i)
            prev = stim[i]
    boundaries.append(dst_len)

    for k in range(len(boundaries) - 1):
        s, e = boundaries[k], boundaries[k + 1] - 1
        seg_len = e - s + 1
        if seg_len <= 0:
            continue
        stim_val = int(stim[s])
        rep_val = int(rep[s]) if rep is not None else 0
        if stim_val == 0:
            gloss = "IDLE"
        else:
            gloss = cfg["movement_map"].get(int(stim_val))
            if gloss is None:
                _log.info(
                    "skipping NinaPro segment %s:%d: movement id %d unmapped",
                    path.name, k, stim_val,
                )
                continue
        gloss = normalize_gloss(gloss)
        if gloss not in label_to_id:
            _log.info(
                "skipping NinaPro segment %s:%d: gloss %r not in label map",
                path.name, k, gloss,
            )
            continue

        clip_id = f"{session_id}__s{stim_val}_r{rep_val}_{k:02d}"
        kw = {}
        if acc_dst is not None:
            seg = acc_dst[s : e + 1]
            imu6 = np.concatenate([seg, np.zeros((seg.shape[0], 3), np.float32)], axis=1)
            if cfg["dominant_wrist"] == "left":
                kw["left_imu"] = imu6
            else:
                kw["right_imu"] = imu6
        records.append(
            ClipRecord(
                clip_id=clip_id,
                subject_id=subject_id,
                session_id=session_id,
                gloss=gloss,
                semg_rms=rms_dst[s : e + 1],
                **kw,
            )
        )
    return [sanitize_clip_record(r, source=path.name) for r in records]


def _parse_normalized_npz_dir(
    root_dir: str | Path,
    dataset_name: str,
    required_keys: tuple,
    has_gloss_annotations: bool,
) -> list[ClipRecord]:
    """Shared implementation for the ``<subject>/<session>/<clip>.npz`` parsers."""
    root_dir = Path(root_dir)
    layout_hint = (
        "Expected directory layout:\n"
        f"    <root_dir>/\n"
        f"      <subject_id>/<session_id>/<clip_id>.npz\n\n"
        f"Each .npz must contain at least: {', '.join(required_keys)}\n"
        f"(also supported: left_present, right_present, left_imu, "
        f"right_imu, semg_rms)."
    )
    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"{dataset_name} dataset folder not found: {root_dir}\n\n"
            f"{layout_hint}\n\n"
            f"Download the raw {dataset_name} release and preprocess it into "
            f"this normalized per-clip .npz layout, or point at an existing "
            f"root directory."
        )

    clip_paths = sorted(root_dir.rglob("*.npz"))
    if not clip_paths:
        raise FileNotFoundError(
            f"No .npz clip files found under {root_dir}.\n\n{layout_hint}"
        )

    clips = []
    for npz_path in clip_paths:
        rel = npz_path.relative_to(root_dir)
        parts = rel.parts
        subject_id = parts[0]
        session_id = parts[1] if len(parts) >= 3 else "default"
        with np.load(npz_path, allow_pickle=False) as loader:
            clip_id = npz_path.stem
            gloss = "IDLE"
            if has_gloss_annotations:
                ann_path = npz_path.with_suffix(".json")
                if ann_path.is_file():
                    with open(ann_path, "r", encoding="utf-8") as f:
                        gloss = str(json.load(f).get("gloss", gloss))

            missing = [k for k in required_keys if k not in loader.files]
            if missing:
                raise ValueError(
                    f"{npz_path}: missing required arrays {missing}; expected "
                    f"at least {', '.join(required_keys)}"
                )
            clips.append(
                ClipRecord(
                    clip_id=clip_id,
                    subject_id=subject_id,
                    session_id=session_id,
                    gloss=gloss,
                    **_npz_to_fields(loader),
                )
            )
    return clips


# ---------------------------------------------------------------------------
# Group-safe splits & PyTorch dataset
# ---------------------------------------------------------------------------


def group_safe_split(
    samples: list[dict],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_by: str = "subject_id",
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split windows strictly by group so no group straddles two splits.

    Splitting by ``"subject_id"`` gives a leave-one-subject-out style
    split; ``"group_id"`` additionally isolates (subject, session) pairs.

    Args:
        samples (list[dict]): Windows as produced by
            ``extract_sliding_windows``.
        val_ratio (float): Fraction of unique groups for validation.
        test_ratio (float): Fraction of unique groups for test.
        group_by (str): ``"subject_id"`` or ``"group_id"``.
        seed (int): RNG seed for reproducibility.

    Returns:
        tuple[list[dict], list[dict], list[dict]]: ``(train, val, test)``
        with pairwise-disjoint group sets.

    Raises:
        ValueError: On an invalid ``group_by``, not enough unique groups
            for a non-empty train/val/test assignment, or (defensively)
            if the resulting group sets overlap.
    """
    if group_by not in ("subject_id", "group_id"):
        raise ValueError(f"group_by must be 'subject_id' or 'group_id', got {group_by!r}")

    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for sample in samples:
        key = sample[group_by]
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(sample)

    n_groups = len(grouped)
    min_groups = 3
    if n_groups < min_groups:
        raise ValueError(
            f"Need at least {min_groups} unique {group_by!r} groups to split, "
            f"got {n_groups}"
        )

    rng = random.Random(seed)
    perm = rng.sample(order, len(order))

    n_val = max(1, round(n_groups * val_ratio))
    n_test = max(1, round(n_groups * test_ratio))
    # Never starve the training split.
    n_val = min(n_val, n_groups - 2)
    n_test = min(n_test, n_groups - 1 - n_val)

    val_groups = set(perm[:n_val])
    test_groups = set(perm[n_val : n_val + n_test])
    train_groups = set(perm[n_val + n_test :])

    # Defensive: construction guarantees disjointness.
    overlaps = {
        "train|val": train_groups & val_groups,
        "train|test": train_groups & test_groups,
        "val|test": val_groups & test_groups,
    }
    bad = {name: groups for name, groups in overlaps.items() if groups}
    if bad:
        raise ValueError(f"Group overlap detected in split: {bad}")

    if not (train_groups and val_groups and test_groups):
        raise ValueError(
            f"Cannot form non-empty train/val/test with {n_groups} groups, "
            f"val_ratio={val_ratio}, test_ratio={test_ratio}"
        )

    def collect(group_set):
        return [s for key in order if key in group_set for s in grouped[key]]

    return collect(train_groups), collect(val_groups), collect(test_groups)


class SignWindowDataset(Dataset):
    """PyTorch dataset over extracted windows.

    Args:
        samples (list[dict]): Windows as produced by
            ``extract_sliding_windows``.
        window_size (int): Expected window length (default 30).
        semg_channels (int): sEMG feature width (default 8).
    """

    def __init__(
        self,
        samples: list[dict],
        window_size: int = WINDOW_SIZE,
        semg_channels: int = DEFAULT_SEMG_CHANNELS,
    ):
        self.samples = list(samples)
        self.feature_dim = get_feature_dim(semg_channels)
        self.window_size = window_size
        # Validate eagerly so shape bugs surface at construction time.
        for s in self.samples:
            w = s["window"]
            if w.shape != (window_size, self.feature_dim):
                raise ValueError(
                    f"sample window has shape {w.shape}, expected "
                    f"({window_size}, {self.feature_dim})"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        window = torch.from_numpy(np.asarray(sample["window"])).float()
        label = torch.tensor(int(sample["label"]), dtype=torch.long)
        return window, label


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _clip_length(clip: ClipRecord) -> int:
    """Number of frames in a clip (max length of any temporal array)."""
    lengths = [
        len(arr)
        for arr in (
            clip.left_hand_xy,
            clip.right_hand_xy,
            clip.left_present,
            clip.right_present,
            clip.left_imu,
            clip.right_imu,
            clip.semg_rms,
        )
        if arr is not None
    ]
    return max(lengths, default=0)


def _at(arr: np.ndarray | None, i: int):
    """Index a per-frame array, or return None when the modality is absent."""
    return None if arr is None else arr[i]


def _present(mask: np.ndarray | None, i: int) -> bool:
    """Per-frame presence flag; defaults to True when no mask is stored."""
    return True if mask is None else bool(mask[i])


def _npz_to_fields(loader: np.lib.npyio.NpzFile) -> dict:
    """Extract the ClipRecord array fields present in an .npz archive."""
    fields = {}
    for key in _NPZ_KEYS:
        if key in loader.files:
            fields[key] = np.asarray(loader[key])
    return fields
