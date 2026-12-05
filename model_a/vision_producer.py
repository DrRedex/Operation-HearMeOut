"""Step 3 (Model A): live vision bridge — camera frames -> ``[0:84]`` pose.

This is the *front-end sensor bridge* for the Sign Spotter pipeline: it
captures frames from a USB/CSI camera index, a video file, or a pipeline
string, runs a 21-keypoint hand-pose detector (``YOLO11n-Pose`` trained
on the 21-point Hand Keypoints dataset — one ``(21, 3)`` ``(x, y,
visibility)`` array per detected hand), and maps the detected hands into
the exact per-frame layout consumed by ``model_a.features`` /
``model_a.live_spotter``:

    [0:42]  left  hand normalized  (21 landmarks x (x, y) -> 42)
    [42:84] right hand normalized  (21 landmarks x (x, y) -> 42)
    [84:90] left  wrist IMU        (zero-filled here; filled in Step 3 audio)
    [90:96] right wrist IMU        (zero-filled here)
    [96:104] reserved sEMG          (zero-filled here)
    -----------------------------------------------
    total                          104 per frame at 30 Hz

Hand normalization reproduces ``features.normalize_hand_keypoints``:
each hand is centered on the wrist (keypoint 0) and divided by the max
Euclidean distance from the wrist across all 21 landmarks, with NaN/Inf
sanitized to 0.0 and a **clean zero-fill** whenever one or both hands
leave the frame.

Threading model
---------------
``FrameCapture`` runs the camera read loop on a daemon thread and pushes
into a :class:`LatestFrameBuffer` — a *latest-frame-only slot*, not a
queue. A slow consumer (YOLO + feature mapping + spotter inference)
always reads the freshest frame; frames produced while it is busy are
overwritten in place and counted as dropped, so queue lag can never
accumulate.

Detector backends
-----------------
* ``UltralyticsPoseDetector`` — ``.pt`` / ``.onnx`` / TensorRT ``.engine``
  via the ``ultralytics`` package (the standard cross-format loader; the
  ``.engine`` path additionally needs the ``tensorrt`` Python bindings,
  which are present on the Jetson Orin Nano image).
* ``OnnxPoseDetector`` — best-effort pure-``onnxruntime`` fallback for
  ``.onnx`` graphs (laptop without ultralytics), with optional
  ``TensorrtExecutionProvider`` acceleration on the Orin Nano.
* ``InjectedHandDetector`` — wraps any ``infer_fn(frame) ->
  list[HandDetection]`` callable for headless unit tests.

Run the headless smoke check (no camera, no model weights, no temp
files; only NumPy is required) from the repo root::

    python -m model_a.vision_producer --smoke
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from model_a.features import (
    DEFAULT_SEMG_CHANNELS,
    HAND_FEATURES,
    IMU_FEATURES,
    NUM_KEYPOINTS,
    build_frame_feature,
)

_log = logging.getLogger(__name__)

#: Width of the two-hand pose block ``[0:84]`` (21 x (x, y) per hand).
POSE_DIM = HAND_FEATURES * 2

#: Full per-frame width ``[0:104]`` (pose + 12 IMU + 8 reserved sEMG).
FRAME_DIM = POSE_DIM + IMU_FEATURES + DEFAULT_SEMG_CHANNELS

#: End of the pose block.
POSE_END = POSE_DIM

__all__ = [
    "FRAME_DIM",
    "POSE_DIM",
    "FrameCapture",
    "FrameSample",
    "HandDetection",
    "HandDetector",
    "InjectedHandDetector",
    "LatestFrameBuffer",
    "OnnxPoseDetector",
    "UltralyticsPoseDetector",
    "VisionProducer",
    "assign_handedness",
    "build_pose84",
    "create_hand_detector",
    "detections_to_frame",
    "detections_to_frame84",
]

#: OpenCV property ids used without importing cv2 at module scope.
_CAP_PROP_FRAME_WIDTH = 3
_CAP_PROP_FRAME_HEIGHT = 4
_CAP_PROP_FPS = 5

#: Video extensions that should be treated as files (not pipeline strings).
_VIDEO_SUFFIXES = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mjpg", ".mjpeg"}
)


def _require_cv2():
    """Import cv2 lazily, raising a helpful error when it is absent."""
    try:
        import cv2  # pyright: ignore[reportMissingImports]

        return cv2
    except ImportError as exc:  # pragma: no cover - env dependent
        raise ImportError(
            "OpenCV is required for camera/video capture and image "
            "preprocessing: `pip install opencv-python`"
        ) from exc


def _to_numpy_any(value):
    """Coerce a torch tensor / array / scalar to float32 numpy (None-safe)."""
    if value is None:
        return None
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()  # torch tensor, detached from the graph
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy = getattr(value, "numpy", None)
        if callable(numpy):
            value = numpy()
    return np.asarray(value, dtype=np.float32)


# ---------------------------------------------------------------------------
# Latest-frame-only slot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameSample:
    """One captured frame as returned by :meth:`LatestFrameBuffer.get`."""

    frame: np.ndarray
    timestamp_s: float
    generation: int


class LatestFrameBuffer:
    """Thread-safe **latest-frame-only** slot (never a queue).

    Producers :meth:`put` frames; consumers :meth:`get` the newest frame
    written since their previous successful read in O(1). Frames produced
    while a slow consumer is busy processing are overwritten in place and
    counted as ``dropped_frames`` — inference always receives the freshest
    image and queue latency can never accumulate.

    The stored array is returned by reference; the producer must not
    mutate a frame after :meth:`put` (``cv2.VideoCapture.read`` already
    hands back a fresh array each call, so this holds for the capture
    thread in this module).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._timestamp_s: float = 0.0
        self._generation: int = 0  # every put() bumps this
        self._consumed: int = 0  # latest generation handed to a consumer
        self._puts = 0
        self._gets = 0

    # -- producer ---------------------------------------------------------

    def put(self, frame, timestamp_s: float | None = None) -> int:
        """Store the newest frame, overwriting any unread older frame.

        Args:
            frame (np.ndarray): The frame (any dtype/shape; kept by
                reference — do not mutate it afterwards).
            timestamp_s (float | None): Optional monotonic timestamp;
                defaults to ``time.perf_counter()``.

        Returns:
            int: The new generation id.
        """
        ts = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        with self._cond:
            self._frame = np.asarray(frame)
            self._timestamp_s = ts
            self._generation += 1
            self._puts += 1
            self._cond.notify_all()
            return self._generation

    # -- consumer ---------------------------------------------------------

    def get(self, timeout: float | None = 0.0) -> FrameSample | None:
        """Return the newest frame written since the previous successful get.

        Args:
            timeout (float | None): Seconds to wait for a fresh frame.
                ``None`` blocks indefinitely; ``0`` (default) returns
                immediately.

        Returns:
            FrameSample | None: The freshest unread frame, or ``None`` on
            timeout. Only samples written *after* the last returned one
            are served, so a slow consumer never re-reads stale frames.
        """
        with self._cond:
            target = self._consumed + 1
            arrived = self._cond.wait_for(
                lambda: self._generation >= target, timeout=timeout
            )
            if not arrived:
                return None
            self._consumed = self._generation
            self._gets += 1
            assert self._frame is not None  # generation advanced => frame stored
            return FrameSample(self._frame, self._timestamp_s, self._generation)

    def peek(self) -> FrameSample | None:
        """Non-consuming look at the latest frame (or None if never fed)."""
        with self._cond:
            if self._frame is None:
                return None
            return FrameSample(self._frame, self._timestamp_s, self._generation)

    # -- introspection ----------------------------------------------------

    @property
    def dropped_frames(self) -> int:
        """Frames overwritten before any consumer read them (put - get)."""
        return self._puts - self._gets

    @property
    def puts(self) -> int:
        return self._puts

    @property
    def gets(self) -> int:
        return self._gets

    def clear(self) -> None:
        """Reset the slot and all counters (e.g. at stream switch)."""
        with self._cond:
            self._frame = None
            self._timestamp_s = 0.0
            self._generation = 0
            self._consumed = 0
            self._puts = 0
            self._gets = 0
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Detection payload & handedness assignment
# ---------------------------------------------------------------------------


@dataclass
class HandDetection:
    """One detected hand with 21 pose keypoints.

    Attributes:
        keypoints_xyv (np.ndarray): ``(21, 3)`` float32 ``(x, y,
            visibility)`` in image pixel coordinates (MediaPipe landmark
            order — index 0 is the wrist).
        conf (float): Detection confidence.
        handedness (str): ``"left"`` / ``"right"`` when the detector model
            outputs a class label, else ``"unknown"`` (resolved by
            :func:`assign_handedness`).
        bbox_xyxy (tuple | None): ``(x1, y1, x2, y2)`` bounding box.
        cls (int | None): Raw model class id (if any).
    """

    keypoints_xyv: np.ndarray
    conf: float = 0.0
    handedness: str = "unknown"
    bbox_xyxy: tuple[float, float, float, float] | None = None
    cls: int | None = None

    def __post_init__(self) -> None:
        kp = np.asarray(self.keypoints_xyv, dtype=np.float32)
        if kp.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(
                f"keypoints_xyv must be ({NUM_KEYPOINTS}, 3) (x, y, vis), "
                f"got {kp.shape}"
            )
        self.keypoints_xyv = kp

    @property
    def keypoints_xy(self) -> np.ndarray:
        """``(21, 2)`` float32 landmark coordinates (x, y)."""
        return self.keypoints_xyv[:, :2]

    @property
    def wrist(self) -> np.ndarray:
        """Landmark 0 (the wrist) as ``(2,)`` float32."""
        return self.keypoints_xy[0]

    @property
    def center_x(self) -> float:
        """Bounding-box center x, falling back to the mean keypoint x."""
        if self.bbox_xyxy is not None:
            x1, _, x2, _ = self.bbox_xyxy
            return float((x1 + x2) / 2.0)
        return float(np.mean(self.keypoints_xyv[:, 0]))


def assign_handedness(
    detections: list[HandDetection],
    image_width: int,
    *,
    mirrored: bool = False,
    prefer_detector: bool = True,
) -> dict[str, HandDetection | None]:
    """Assign each detection to the ``"left"`` or ``"right"`` model slot.

    Order of preference:

    1. **Detector labels** (``prefer_detector=True``): a detection whose
       model already emitted ``handedness`` in ``{"left", "right"}`` is
       taken at face value.
    2. **Positional fallback**: the remaining (and detector-agnostic)
       hands are split around the image center line.

    The positional rule reproduces the repo's calibration convention
    (``record_calibration.py`` feeding raw, *non-mirrored* webcam frames
    through MediaPipe and slotting ``label == "Left"`` into the left
    slot): a hand on the *image-left* half lands in the **left** slot and
    one on the *image-right* half in the **right** slot. For mirrored /
    selfie captures (flipped preview) pass ``mirrored=True`` to swap.

    If two detections collide on one slot, the higher-confidence one wins
    and the loser is dropped (the other slot may stay empty).

    Args:
        detections (list[HandDetection]): Detected hands.
        image_width (int): Frame width in pixels.
        mirrored (bool): True when the frames are horizontally mirrored
            (selfie preview); defaults to the non-mirrored calibration
            convention.
        prefer_detector (bool): Trust model-issued handedness labels
            before the positional rule (default True).

    Returns:
        dict[str, HandDetection | None]: ``{"left": ..., "right": ...}``,
        each entry ``None`` when that side is absent this frame.
    """
    left: HandDetection | None = None
    right: HandDetection | None = None
    half = float(image_width) / 2.0

    def place(side: str, det: HandDetection) -> None:
        nonlocal left, right
        if side == "left":
            if left is None or det.conf > left.conf:
                left = det
        else:
            if right is None or det.conf > right.conf:
                right = det

    for det in detections:
        if not np.isfinite(det.keypoints_xyv[:, :2]).any():
            continue  # degenerate detection, skip
        if prefer_detector and det.handedness in ("left", "right"):
            place(det.handedness, det)
            continue
        image_left = det.center_x < half
        side = "left" if image_left else "right"
        if mirrored:
            side = "right" if side == "left" else "left"
        place(side, det)

    return {"left": left, "right": right}


# ---------------------------------------------------------------------------
# Detection -> [0:84] / [0:104] feature vectors
# ---------------------------------------------------------------------------


def build_pose84(
    left_hand_xy,
    right_hand_xy,
    *,
    left_present: bool = True,
    right_present: bool = True,
) -> np.ndarray:
    """Build the ``[0:84]`` pose block from raw ``(21, 2)`` hand landmarks.

    Ordering/normalization follow ``features.normalize_hand_keypoints``
    exactly (it is delegated to ``features.build_frame_feature`` and the
    first 84 columns are kept): ``[0:42]`` = left hand (wrist-centered,
    divided by max wrist distance), ``[42:84]`` = right hand, and — the
    clean zero-fill contract — a missing/degenerate hand contributes 42
    zeros so windows stay well-formed at 30 Hz while a hand is out of
    frame. The trailing IMU/sEMG columns ``[84:104]`` are dropped.

    Args:
        left_hand_xy (np.ndarray | None): ``(21, 2)`` left-hand landmarks.
        right_hand_xy (np.ndarray | None): ``(21, 2)`` right-hand landmarks.
        left_present (bool): Whether the left hand is tracked (enforced
            even if coordinates are supplied, mirroring the dataset path).
        right_present (bool): Whether the right hand is tracked.

    Returns:
        np.ndarray: Contiguous float32 vector of shape ``(84,)``.
    """
    frame = build_frame_feature(
        left_hand_xy=left_hand_xy,
        right_hand_xy=right_hand_xy,
        left_present=left_present,
        right_present=right_present,
    )
    return np.ascontiguousarray(frame[:POSE_END]).astype(np.float32, copy=False)


def detections_to_frame(
    detections: list[HandDetection],
    image_width: int,
    *,
    mirrored: bool = False,
    prefer_detector: bool = True,
    semg: np.ndarray | None = None,
    semg_channels: int = DEFAULT_SEMG_CHANNELS,
) -> np.ndarray:
    """Map detected hands into one full ``(104,)`` float32 frame.

    Builds the exact layout ``features.build_frame_feature`` produces:
    ``[0:42]`` left, ``[42:84]`` right, ``[84:96]`` zero IMU, and the
    reserved sEMG block ``[96:104]`` zero-filled (or overlaid with an
    optional 8-channel envelope, matching ``live_spotter``). Hands that
    are out of frame map to clean 42-dim zero blocks.

    Args:
        detections (list[HandDetection]): Hands detected in the frame
            (may be empty).
        image_width (int): Frame width in pixels (handedness rule).
        mirrored (bool): See :func:`assign_handedness`.
        prefer_detector (bool): See :func:`assign_handedness`.
        semg (np.ndarray | None): Optional ``(semg_channels,)`` sEMG
            envelope to overlay on ``[96:104]``.
        semg_channels (int): Reserved sEMG width (default 8).

    Returns:
        np.ndarray: ``(104,)`` float32 frame feature vector.

    Raises:
        ValueError: If ``semg`` has the wrong width.
    """
    sides = assign_handedness(
        detections, image_width, mirrored=mirrored, prefer_detector=prefer_detector
    )
    left_det = sides["left"]
    right_det = sides["right"]

    frame = build_frame_feature(
        left_hand_xy=left_det.keypoints_xy if left_det is not None else None,
        right_hand_xy=right_det.keypoints_xy if right_det is not None else None,
        left_present=left_det is not None,
        right_present=right_det is not None,
        semg_channels=semg_channels,
    )
    if semg is not None:
        semg_vec = np.asarray(semg, dtype=np.float32).reshape(-1)
        if semg_vec.shape[0] != semg_channels:
            raise ValueError(
                f"semg must have {semg_channels} channels, got "
                f"{semg_vec.shape[0]}"
            )
        frame = frame.copy()
        frame[-semg_channels:] = semg_vec
    return frame


def detections_to_frame84(
    detections: list[HandDetection],
    image_width: int,
    *,
    mirrored: bool = False,
    prefer_detector: bool = True,
) -> np.ndarray:
    """Like :func:`detections_to_frame`, but returns only the ``(84,)``
    pose block ``[0:84]`` (discarding the zero IMU/sEMG columns)."""
    frame = detections_to_frame(
        detections,
        image_width,
        mirrored=mirrored,
        prefer_detector=prefer_detector,
    )
    return np.ascontiguousarray(frame[:POSE_END]).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Detector backends
# ---------------------------------------------------------------------------


class HandDetector:
    """Protocol for anything that maps a BGR frame to detected hands."""

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        """Run hand-pose inference on one BGR frame.

        Args:
            frame_bgr (np.ndarray): HxWx3 BGR uint8 image.

        Returns:
            list[HandDetection]: Detected hands (may be empty).
        """
        raise NotImplementedError


class InjectedHandDetector(HandDetector):
    """Headless test hook: wraps ``infer_fn(frame) -> list[HandDetection]``.

    Lets unit tests drive the full capture -> mapping pipeline with a
    stub detector and no camera, GPU, or model weights.
    """

    def __init__(self, infer_fn: Callable[[np.ndarray], list[HandDetection]]) -> None:
        if not callable(infer_fn):
            raise TypeError(f"infer_fn must be callable, got {type(infer_fn)!r}")
        self.infer_fn = infer_fn
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        self.calls += 1
        return list(self.infer_fn(frame_bgr))


class UltralyticsPoseDetector(HandDetector):
    """``YOLO11n-Pose`` via the ``ultralytics`` package.

    One backend across formats — ``.pt`` (torch) and ``.onnx``
    (onnxruntime) on laptop, TensorRT ``.engine`` on the Jetson Orin Nano
    (requires the ``tensorrt`` Python bindings, which ship with the
    Orin Nano image). ``ultralytics.YOLO(path)`` detects the format from
    the file extension, so switching devices only means pointing at a
    different artifact.

    Model contract: 21-point hand keypoints, one ``(21, 3)`` ``(x, y,
    visibility)`` array per detection. When the model was trained with a
    2-class head (left/right), the class id is mapped to
    ``HandDetection.handedness`` via ``cls_to_hand``.
    """

    #: Fallback class-id -> side map for 2-class hand-pose heads.
    DEFAULT_CLS_TO_HAND: ClassVar[dict[int, str]] = {0: "left", 1: "right"}

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf_thres: float = 0.25,
        device: str = "cpu",
        imgsz: int = 640,
        cls_to_hand: dict[int, str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "UltralyticsPoseDetector requires the ultralytics package: "
                "`pip install ultralytics` (add 'tensorrt' for .engine "
                "files on the Jetson Orin Nano)."
            ) from exc

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"pose model not found: {path}")
        self.model_path = path
        self.conf_thres = float(conf_thres)
        self.device = device
        self.imgsz = int(imgsz)
        self.cls_to_hand = dict(cls_to_hand or self.DEFAULT_CLS_TO_HAND)
        _log.info(
            "loading %s on device=%r (conf>=%.2f)",
            path.name,
            device,
            self.conf_thres,
        )
        self.model = YOLO(str(path))  # handles .pt / .onnx / .engine

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf_thres,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return self.parse_results(results, self.cls_to_hand)

    @staticmethod
    def parse_results(
        results, cls_to_hand: dict[int, str] | None = None
    ) -> list[HandDetection]:
        """Convert ultralytics pose ``Results`` into ``HandDetection``s.

        Pure-NumPy conversion (tensors are detached/cpu'd defensively) so
        it can be exercised headlessly with stub result objects.

        Args:
            results: The list returned by ``model.predict`` (first entry
                used).
            cls_to_hand (dict[int, str] | None): Class id -> side map.

        Returns:
            list[HandDetection]: Detected hands.
        """
        cls_to_hand = cls_to_hand or UltralyticsPoseDetector.DEFAULT_CLS_TO_HAND
        try:
            r = results[0]
        except (TypeError, IndexError, KeyError):
            return []

        kpts_obj = getattr(r, "keypoints", None)
        r_boxes = getattr(r, "boxes", None)
        if kpts_obj is None or r_boxes is None:
            return []
        kpts = _to_numpy_any(getattr(kpts_obj, "data", None))
        if kpts is None:
            return []
        if kpts.ndim != 3 or kpts.shape[1] != NUM_KEYPOINTS or kpts.shape[0] == 0:
            return []
        if kpts.shape[2] >= 3:
            xyv = kpts[:, :NUM_KEYPOINTS, :3]
        else:  # visibility channel missing -> assume fully visible
            xyv = np.concatenate(
                [kpts[:, :NUM_KEYPOINTS, :2], np.ones(kpts.shape[:2] + (1,))],
                axis=-1,
            ).astype(np.float32)

        xyxy = _to_numpy_any(getattr(r_boxes, "xyxy", None))
        confs = _to_numpy_any(getattr(r_boxes, "conf", None))
        cls_raw = _to_numpy_any(getattr(r_boxes, "cls", None))
        if cls_raw is None:
            cls_ids = None
        else:
            cls_ids = np.asarray(cls_raw, dtype=np.int64).reshape(-1)

        out: list[HandDetection] = []
        for i in range(xyv.shape[0]):
            if not np.isfinite(xyv[i, :, :2]).any():
                continue
            cls_i = int(cls_ids[i]) if cls_ids is not None and i < len(cls_ids) else None
            bbox = None
            if xyxy is not None and i < len(xyxy):
                box = xyxy[i]
                bbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            conf = float(confs[i]) if confs is not None and i < len(confs) else 0.0
            out.append(
                HandDetection(
                    keypoints_xyv=xyv[i],
                    conf=conf,
                    handedness=cls_to_hand.get(cls_i, "unknown")
                    if cls_i is not None
                    else "unknown",
                    bbox_xyxy=bbox,
                    cls=cls_i,
                )
            )
        return out


class OnnxPoseDetector(HandDetector):
    """Best-effort pure-``onnxruntime`` fallback for ``.onnx`` pose graphs.

    Used when ``ultralytics`` is not installed (laptop). Handles the two
    standard YOLO11-pose export layouts:

    * end-to-end (NMS embedded): ``(1, max_det, 4 + 1 + 3*21)`` = ``(1,
      max_det, 68)``, coordinates already mapped back to the *original*
      image space by the export;
    * raw (no NMS): ``(1, 4 + 1 + 3*21, N)`` = ``(1, 68, N)`` in
      letterboxed pixels, scaled back here with the saved
      ratio/padding, followed by class-agnostic NMS.

    On the Jetson Orin Nano this also accelerates ``.onnx`` through
    ``TensorrtExecutionProvider`` when available (mirroring
    ``live_spotter``'s provider priority). Prefer
    :class:`UltralyticsPoseDetector` for ``.engine`` files.
    """

    #: Execution-provider priority for the Orin Nano (filtered at runtime).
    PREFERRED_PROVIDERS: ClassVar[list[str]] = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        imgsz: int = 640,
        providers: list[str] | None = None,
        cls_to_hand: dict[int, str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "OnnxPoseDetector requires onnxruntime: `pip install onnxruntime`"
            ) from exc

        path = Path(model_path)
        if path.suffix.lower() != ".onnx":
            raise ValueError(
                f"OnnxPoseDetector expects a .onnx graph, got {path.name}"
            )
        if not path.is_file():
            raise FileNotFoundError(f"pose model not found: {path}")
        self._ort = ort
        self.model_path = path
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.imgsz = int(imgsz)
        self.cls_to_hand = dict(cls_to_hand or {0: "left", 1: "right"})

        available = set(ort.get_available_providers())
        requested = providers or self.PREFERRED_PROVIDERS
        active = [p for p in requested if p in available] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)

        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=active)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = list(self.session.get_providers())

    # -- preprocessing -----------------------------------------------------

    @staticmethod
    def _letterbox(img: np.ndarray, new_shape: int = 640, color=(114, 114, 114)):
        """Ultralytics-compatible letterbox: returns (padded, ratio, pad)."""
        cv2 = _require_cv2()
        h, w = img.shape[:2]
        r = min(new_shape / h, new_shape / w)
        new_w, new_h = round(w * r), round(h * r)
        dw, dh = (new_shape - new_w) / 2.0, (new_shape - new_h) / 2.0
        resized = cv2.resize(
            img, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )
        return padded, float(r), (float(left), float(top))

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        padded, ratio, (px, py) = self._letterbox(frame_bgr, new_shape=self.imgsz)
        # BGR -> RGB, HWC -> CHW, uint8 -> float32 in [0, 1].
        blob = (
            padded[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        )
        meta = {
            "ratio": ratio,
            "pad_left": px,
            "pad_top": py,
            "conf_thres": self.conf_thres,
            "iou_thres": self.iou_thres,
            "orig": (int(frame_bgr.shape[1]), int(frame_bgr.shape[0])),
        }
        return np.ascontiguousarray(blob), meta

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        blob, meta = self._preprocess(frame_bgr)
        outs = self.session.run([self.output_name], {self.input_name: blob})
        raw = _to_numpy_any(outs[0])
        return self._parse_outs(raw, meta) if raw is not None else []

    # -- output parsing (pure NumPy; headless-testable) --------------------

    @staticmethod
    def _parse_outs(outs: np.ndarray, meta: dict) -> list[HandDetection]:
        """Parse YOLO11-pose ONNX outputs into :class:`HandDetection`s.

        Pure NumPy so the smoke check can validate it without a session.
        See the class docstring for the two supported layouts.
        """
        out = np.asarray(outs, dtype=np.float32)
        if out.ndim == 2:
            out = out[None, ...]
        nk = NUM_KEYPOINTS
        row = 4 + 1 + 3 * nk  # 68

        if out.ndim == 3 and out.shape[2] == row and out.shape[1] != row:
            # end-to-end (NMS in graph): (B, max_det, 68); coords original.
            dets = out[0]
            letterboxed = False
        elif out.ndim == 3 and out.shape[1] == row:
            # raw: (B, 68, N); coords in letterboxed pixels.
            dets = out[0].T
            letterboxed = True
        else:
            return []

        boxes = dets[:, :4]
        confs = dets[:, 4]
        kpts = dets[:, 5:].reshape(-1, nk, 3)

        keep = np.isfinite(confs) & (confs >= float(meta.get("conf_thres", 0.25)))
        boxes, confs, kpts = boxes[keep], confs[keep], kpts[keep]
        if boxes.shape[0] == 0:
            return []

        idx = OnnxPoseDetector._nms_agnostic(boxes, confs, float(meta.get("iou_thres", 0.45)))
        boxes, confs, kpts = boxes[idx], confs[idx], kpts[idx]

        if letterboxed:
            r = float(meta.get("ratio", 1.0))
            px = float(meta.get("pad_left", 0.0))
            py = float(meta.get("pad_top", 0.0))
            if r > 0:
                boxes = (boxes - np.array([px, py, px, py])) / r
                kpts = kpts.copy()
                kpts[..., 0] = (kpts[..., 0] - px) / r
                kpts[..., 1] = (kpts[..., 1] - py) / r

        out_dets: list[HandDetection] = []
        for bbox, conf, kpt in zip(boxes, confs, kpts):
            if not np.isfinite(kpt[:, :2]).any():
                continue
            box = bbox
            out_dets.append(
                HandDetection(
                    keypoints_xyv=np.asarray(kpt, dtype=np.float32),
                    conf=float(conf),
                    bbox_xyxy=(
                        float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    ),
                )
            )
        return out_dets

    @staticmethod
    def _nms_agnostic(
        boxes: np.ndarray, scores: np.ndarray, iou_thres: float
    ) -> np.ndarray:
        """Class-agnostic NMS over ``(N, 4)`` xyxy boxes; returns indices."""
        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        order = np.argsort(-scores)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
            order = rest[iou <= iou_thres]
        return np.asarray(keep, dtype=np.int64)


def create_hand_detector(
    model_path: str | Path | None = None,
    *,
    infer_fn: Callable[[np.ndarray], list[HandDetection]] | None = None,
    backend: str = "auto",
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    device: str = "cpu",
    imgsz: int = 640,
    cls_to_hand: dict[int, str] | None = None,
) -> HandDetector:
    """Factory: pick a detector backend from availability and model suffix.

    Priority: ``infer_fn`` (test hook) -> ``backend`` selection ->
    ``ultralytics`` (any of ``.pt`` / ``.onnx`` / TensorRT ``.engine``) ->
    pure-onnxruntime fallback for ``.onnx``.

    Args:
        model_path (str | Path | None): Pose model artifact; required
            unless ``infer_fn`` is given.
        infer_fn: Optional ``frame -> list[HandDetection]`` stub for
            headless tests.
        backend (str): ``"auto"`` (default), ``"ultralytics"`` or
            ``"onnx"``.
        conf_thres (float): Detection confidence threshold.
        iou_thres (float): NMS IoU threshold (ONNX fallback only).
        device (str): torch device for the ultralytics backend
            (e.g. ``"cpu"``, ``"cuda:0"``).
        imgsz (int): Inference image size (ultralytics letterbox).
        cls_to_hand (dict[int, str] | None): Class id -> side map.

    Returns:
        HandDetector: A ready-to-use detector.

    Raises:
        ValueError: If inputs are inconsistent.
        ImportError: If no backend can be satisfied without extra deps.
    """
    if infer_fn is not None:
        return InjectedHandDetector(infer_fn)
    if model_path is None:
        raise ValueError("model_path (or infer_fn for tests) is required")
    path = Path(model_path)
    suffix = path.suffix.lower()

    if backend == "auto":
        try:
            import ultralytics  # noqa: F401  # pyright: ignore[reportMissingImports]

            backend = "ultralytics"
        except ImportError:
            if suffix == ".onnx":
                backend = "onnx"
            else:
                raise ImportError(
                    f"no detector backend for {path.name}: install 'ultralytics' "
                    "(handles .pt / .onnx / TensorRT .engine) or, for .onnx "
                    "files only, 'onnxruntime'; alternatively pass infer_fn "
                    "for headless tests"
                ) from None

    if backend == "ultralytics":
        return UltralyticsPoseDetector(
            path,
            conf_thres=conf_thres,
            device=device,
            imgsz=imgsz,
            cls_to_hand=cls_to_hand,
        )
    if backend == "onnx":
        return OnnxPoseDetector(
            path,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            imgsz=imgsz,
            cls_to_hand=cls_to_hand,
        )
    raise ValueError(f"unknown backend {backend!r}")


# ---------------------------------------------------------------------------
# Frame capture (camera / video file / pipeline string)
# ---------------------------------------------------------------------------


class FrameCapture:
    """Background camera reader into a :class:`LatestFrameBuffer`.

    Supports: an integer source (USB camera index), a video *file* path,
    or a backend/pipeline string (e.g. an ``nvarguscamerasrc`` gstreamer
    pipeline for a CSI camera on the Jetson Orin Nano). Reads run on a
    daemon thread and each frame is written through
    :meth:`LatestFrameBuffer.put` — the latest-frame-only slot, so a slow
    downstream consumer never builds queue lag.
    """

    def __init__(
        self,
        source,
        buffer: LatestFrameBuffer | None = None,
        *,
        name: str = "capture",
        retry_interval_s: float = 0.25,
    ) -> None:
        self.source = source
        self.buffer = buffer if buffer is not None else LatestFrameBuffer()
        self.name = name
        self.retry_interval_s = float(retry_interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._is_file = False
        self.frames_read = 0
        self.read_failures = 0
        self.ended = False
        self.error: Exception | None = None
        self._width = 0
        self._height = 0
        self._fps = 0.0

    # -- source resolution -------------------------------------------------

    @staticmethod
    def _resolve_source(source) -> tuple[object, bool]:
        """Return ``(cv2 source arg, is_file)`` with helpful validation."""
        if isinstance(source, (int, np.integer)):
            return int(source), False
        text = str(source)
        path = Path(text)
        if path.is_file():
            return text, True
        # Not an existing file: only accept obvious video paths (clear
        # error) — anything else is treated as a backend/pipeline string.
        if (
            path.suffix.lower() in _VIDEO_SUFFIXES
            or "/" in text
            or "\\" in text
        ):
            raise FileNotFoundError(
                f"video file not found: {text!r} (suffix "
                f"{path.suffix or '(none)'!r})"
            )
        return text, False

    def open(self) -> FrameCapture:
        """Open the video source and read its metadata (idempotent)."""
        if self._cap is not None:
            return self
        cv2 = _require_cv2()
        src_arg, is_file = self._resolve_source(self.source)
        self._is_file = is_file
        cap = cv2.VideoCapture(src_arg)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"could not open video source {self.source!r} "
                f"(cv2 {cv2.__version__})"
            )
        self._cap = cap
        self._width = int(cap.get(_CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(_CAP_PROP_FRAME_HEIGHT))
        self._fps = float(cap.get(_CAP_PROP_FPS))
        _log.info(
            "opened %s -> %dx%d @ %.1f fps (file=%s)",
            self.source,
            self._width,
            self._height,
            self._fps,
            is_file,
        )
        return self

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> FrameCapture:
        """Open the source and launch the capture thread (idempotent)."""
        if self._thread is not None:
            return self
        self.open()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"frame-capture-{self.name}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, join_timeout: float = 2.0) -> None:
        """Signal the capture thread to stop and join it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:  # noqa: BLE001 - best-effort release
                _log.debug("video source release failed: %r", exc)

    def _run(self) -> None:
        if self._cap is None:
            self.open()
        cap = self._cap
        assert cap is not None  # start() guarantees an opened source
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.read_failures += 1
                    if self._is_file:
                        self.ended = True  # natural end of a video file
                        break
                    self._stop.wait(self.retry_interval_s)
                    continue
                self.frames_read += 1
                self.buffer.put(frame, timestamp_s=time.perf_counter())
        except Exception as exc:  # noqa: BLE001 - device read errors land here
            self.error = exc
            _log.exception("frame capture thread failed")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:  # noqa: BLE001 - best-effort release
                    _log.debug("video source release failed: %r", exc)

    # -- introspection -----------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def fps(self) -> float:
        return self._fps

    def stats(self) -> dict:
        return {
            "source": str(self.source),
            "frame_size": self.frame_size,
            "fps": self.fps,
            "frames_read": int(self.frames_read),
            "read_failures": int(self.read_failures),
            "dropped_frames": int(self.buffer.dropped_frames),
            "buffer_generation": int(self.buffer.puts),
            "ended": bool(self.ended),
            "error": repr(self.error) if self.error else None,
        }


# ---------------------------------------------------------------------------
# End-to-end producer bridge
# ---------------------------------------------------------------------------


class VisionProducer:
    """Composes capture -> detection -> handedness -> feature frames.

    Owns the :class:`LatestFrameBuffer` that the (optional)
    :class:`FrameCapture` thread feeds; ``produce_once()`` drains the
    *freshest* frame, runs the detector, and maps the hands into the
    ``(104,)`` float32 frame vector that ``live_spotter.process_frame``
    consumes (pose occupies ``[0:84]``; IMU/sEMG are zero-filled until the
    audio bridge arrives). ``feed()`` lets headless tests inject frames
    directly without a camera.
    """

    def __init__(
        self,
        detector: HandDetector,
        capture: FrameCapture | None = None,
        *,
        mirrored: bool = False,
        prefer_detector: bool = True,
        semg_channels: int = DEFAULT_SEMG_CHANNELS,
        max_fps: float = 0.0,
        name: str = "vision",
    ) -> None:
        self.detector = detector
        self.mirrored = mirrored
        self.prefer_detector = prefer_detector
        self.semg_channels = int(semg_channels)
        self.name = name
        self.max_fps = float(max_fps)

        self._frames = LatestFrameBuffer()
        self._capture = None
        if capture is not None:
            capture.buffer = self._frames  # capture feeds our slot
            self._capture = capture

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.on_feature: Callable[[np.ndarray], None] | None = None

        # Live statistics.
        self.frames_processed = 0
        self.frames_with_hands = 0
        self.detections_total = 0
        self.processing_times_ms: list[float] = []
        self.last_frame: np.ndarray | None = None
        self.last_latency_ms = 0.0

    # -- input paths -------------------------------------------------------

    @property
    def frames(self) -> LatestFrameBuffer:
        return self._frames

    def feed(self, frame_bgr: np.ndarray, timestamp_s: float | None = None) -> int:
        """Headless path: inject one frame directly into the buffer."""
        return self._frames.put(frame_bgr, timestamp_s=timestamp_s)

    # -- one-shot processing ----------------------------------------------

    def produce_once(self, timeout: float = 0.0) -> np.ndarray | None:
        """Run one full step on the freshest frame; None when none pending.

        Returns:
            np.ndarray | None: ``(104,)`` float32 frame feature, or None
            if no new frame had arrived within ``timeout``. Pose occupies
            ``[0:84]``; ``[84:104]`` is zero-filled IMU/sEMG.
        """
        sample = self._frames.get(timeout=timeout)
        if sample is None:
            return None
        t0 = time.perf_counter()
        dets = self.detector.detect(sample.frame)
        image_width = int(sample.frame.shape[1])
        frame = detections_to_frame(
            dets,
            image_width,
            mirrored=self.mirrored,
            prefer_detector=self.prefer_detector,
            semg_channels=self.semg_channels,
        )
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.frames_processed += 1
        if dets:
            self.frames_with_hands += 1
        self.detections_total += len(dets)
        self.processing_times_ms.append(self.last_latency_ms)
        if len(self.processing_times_ms) > 10_000:  # bounded bookkeeping
            self.processing_times_ms = self.processing_times_ms[-5_000:]
        self.last_frame = frame
        return frame

    # -- threaded loop -----------------------------------------------------

    def start(
        self, on_feature: Callable[[np.ndarray], None] | None = None
    ) -> VisionProducer:
        """Start capture (if any) and the producer loop on a daemon thread.

        ``on_feature(frame104)`` is invoked for every produced frame. When
        ``max_fps`` is set, the loop paces itself (e.g. 30 for the
        spotter cadence).
        """
        if self._thread is not None:
            return self
        if on_feature is not None:
            self.on_feature = on_feature
        if self._capture is not None:
            self._capture.start()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"vision-producer-{self.name}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, join_timeout: float = 2.0) -> None:
        """Stop the loop and the capture thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        if self._capture is not None:
            self._capture.stop(join_timeout=join_timeout)

    def _run(self) -> None:
        min_interval = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            frame = self.produce_once(timeout=0.1)
            if frame is not None and self.on_feature is not None:
                self.on_feature(frame)
            if min_interval > 0:
                remaining = min_interval - (time.perf_counter() - t0)
                if remaining > 0:
                    self._stop.wait(remaining)

    # -- introspection -----------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_pose84(self) -> np.ndarray | None:
        """``(84,)`` pose block of the most recent frame (or None)."""
        if self.last_frame is None:
            return None
        return np.ascontiguousarray(self.last_frame[:POSE_END]).astype(
            np.float32, copy=False
        )

    def stats(self) -> dict:
        times = np.asarray(self.processing_times_ms, dtype=np.float64)
        latency: dict = {"mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "n": 0}
        if times.size:
            latency = {
                "mean_ms": float(times.mean()),
                "p95_ms": float(np.percentile(times, 95)),
                "max_ms": float(times.max()),
                "n": int(times.size),
            }
        return {
            "frames_processed": int(self.frames_processed),
            "frames_with_hands": int(self.frames_with_hands),
            "detections_total": int(self.detections_total),
            "dropped_frames": int(self._frames.dropped_frames),
            "processing_latency_ms": latency,
            "capture": self._capture.stats() if self._capture else None,
        }


# ---------------------------------------------------------------------------
# CLI / headless smoke check
# ---------------------------------------------------------------------------


def _run_smoke() -> dict:
    """Headless smoke check: imports, layout summary, (84,) shape check.

    Uses only NumPy (synthetic landmarks); requires no camera, no cv2, no
    model weights, and writes no files.
    """
    print("[smoke] import ok: model_a.vision_producer")
    print("[layout] [0:84] = left_hand(42) + right_hand(42); "
          "[84:104] = left_imu(6) + right_imu(6) + semg(8) -> 104 total")
    print("[layout] per hand: 21 MediaPipe landmarks (index 0 = wrist), "
          "wrist-centered, divided by max wrist-distance "
          "(features.normalize_hand_keypoints); missing hand -> 42 zeros")
    print("[layout] handedness default = non-mirrored calibration convention "
          "(image-left -> left slot, image-right -> right slot; "
          "mirrored=True swaps)")

    rng = np.random.default_rng(0)
    left_xy = (rng.random((NUM_KEYPOINTS, 2), dtype=np.float32) * 100.0) + 50.0
    right_xy = (rng.random((NUM_KEYPOINTS, 2), dtype=np.float32) * 80.0) + 40.0

    # Both hands present: left block can be non-zero, right block too.
    f84 = build_pose84(left_xy, right_xy)
    assert f84.shape == (POSE_DIM,), f"shape: {f84.shape}"
    assert f84.dtype == np.float32, f"dtype: {f84.dtype}"
    assert np.isfinite(f84).all(), "non-finite values in pose vector"
    assert np.any(f84[:HAND_FEATURES] != 0.0), "left block unexpectedly zero"
    print(f"[smoke] build_pose84(left, right) -> shape={f84.shape}, "
          f"dtype={f84.dtype.name}, finite=True")

    # Clean zero-fill when the right hand is out of frame.
    f81 = build_pose84(left_xy, right_hand_xy=None, right_present=False)
    assert f81.shape == (POSE_DIM,)
    assert np.all(f81[HAND_FEATURES:] == 0.0), "right block must zero-fill"
    print(f"[smoke] one hand missing -> right block zero-filled "
          f"(all-zeros={bool(np.all(f81[HAND_FEATURES:] == 0.0))})")

    # Detection-level path with explicit handedness + zero-fill.
    dets = [
        HandDetection(
            keypoints_xyv=np.concatenate(
                [left_xy, np.ones((NUM_KEYPOINTS, 1), np.float32)], axis=1
            ),
            conf=0.9,
            bbox_xyxy=(30.0, 30.0, 120.0, 220.0),  # image-left half
        ),
        HandDetection(
            keypoints_xyv=np.concatenate(
                [right_xy, np.ones((NUM_KEYPOINTS, 1), np.float32)], axis=1
            ),
            conf=0.8,
            bbox_xyxy=(520.0, 30.0, 610.0, 220.0),  # image-right half
        ),
    ]
    f104 = detections_to_frame(dets, image_width=640)
    assert f104.shape == (FRAME_DIM,), f"frame shape: {f104.shape}"
    assert f104.dtype == np.float32
    assert np.any(f104[:HAND_FEATURES] != 0.0) and np.any(
        f104[HAND_FEATURES:POSE_DIM] != 0.0
    )
    assert np.all(f104[POSE_DIM:] == 0.0)  # IMU + sEMG stay zero here
    f104b = detections_to_frame([dets[0]], image_width=640)
    assert np.all(f104b[HAND_FEATURES:POSE_DIM] == 0.0)
    print(f"[smoke] detections_to_frame -> shape={f104.shape}, "
          f"dtype={f104.dtype.name}, [84:104] zero")

    # Pure-NumPy ONNX output-parser check (no session/cv2 needed).
    nk = NUM_KEYPOINTS
    row = 4 + 1 + 3 * nk
    end2end = np.zeros((1, 5, row), dtype=np.float32)
    end2end[0, 0, :4] = [10.0, 20.0, 200.0, 300.0]
    end2end[0, 0, 4] = 0.9
    for j in range(nk):  # x, y, vis
        end2end[0, 0, 5 + 3 * j] = 10.0 + j
        end2end[0, 0, 6 + 3 * j] = 20.0 + j
        end2end[0, 0, 7 + 3 * j] = 1.0
    parsed = OnnxPoseDetector._parse_outs(
        end2end,
        {"conf_thres": 0.25, "iou_thres": 0.45, "ratio": 1.0},
    )
    assert len(parsed) == 1, f"parse count: {len(parsed)}"
    kp = parsed[0].keypoints_xyv
    assert kp.shape == (nk, 3) and kp.dtype == np.float32
    assert np.allclose(kp[:, 2], 1.0), "visibility channel must round-trip"
    print(f"[smoke] onnx end2end parser -> {len(parsed)} hand(s), "
          f"keypoints_xyv={kp.shape} {kp.dtype.name}")

    print("[smoke] PASS — no temp files written")
    return {
        "import_ok": True,
        "pose84_shape": list(f84.shape),
        "frame104_shape": list(f104.shape),
        "dtype": str(f84.dtype),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 3 (Model A) vision bridge: camera/video frames -> "
                    "[0:84] pose features for the Sign Spotter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Print the features.py [0:84] layout summary and run the "
             "headless (84,) float32 shape check — no camera, no model, "
             "no temp files.",
    )
    parser.add_argument(
        "--source",
        default=0,
        help="Camera index (int), video file path, or a backend/pipeline "
             "string (e.g. an nvarguscamerasrc CSI gstreamer pipeline on "
             "the Jetson Orin Nano).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="YOLO11n-Pose artifact: .pt / .onnx (laptop) or TensorRT "
             ".engine (Jetson Orin Nano).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "ultralytics", "onnx"],
        default="auto",
        help="Detector backend: auto picks ultralytics (any format), or "
             "falls back to pure onnxruntime for .onnx.",
    )
    parser.add_argument("--conf-thres", type=float, default=0.25,
                        help="Detection confidence threshold.")
    parser.add_argument("--iou-thres", type=float, default=0.45,
                        help="NMS IoU threshold (onnxruntime backend).")
    parser.add_argument("--device", type=str, default="cpu",
                        help="torch device for the ultralytics backend.")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Letterbox inference size (pixels).")
    parser.add_argument(
        "--mirrored",
        action="store_true",
        help="Frames are horizontally mirrored (selfie preview); swaps the "
             "positional left/right assignment.",
    )
    parser.add_argument("--limit-frames", type=int, default=None,
                        help="Process at most N frames (replay/smoke).")
    parser.add_argument("--max-fps", type=float, default=0.0,
                        help="Optional producer pacing in frames/sec (e.g. 30).")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _run_live(args) -> dict:
    """Detect hands on the selected source and print pose/feature frames."""
    detector = create_hand_detector(
        args.model,
        backend=args.backend,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        device=args.device,
        imgsz=args.imgsz,
    )
    _log.info("detector ready: %s", detector.__class__.__name__)

    capture = FrameCapture(args.source)
    producer = VisionProducer(detector, capture, mirrored=args.mirrored,
                              max_fps=args.max_fps)
    seen = [0]

    def on_feature(frame104: np.ndarray) -> None:
        seen[0] += 1
        left_live = bool(np.any(frame104[:HAND_FEATURES] != 0.0))
        right_live = bool(np.any(frame104[HAND_FEATURES:POSE_END] != 0.0))
        print(
            f"[pose] frame={seen[0]:4d} left={'X' if left_live else '-'} "
            f"right={'X' if right_live else '-'} "
            f"latency={producer.last_latency_ms:6.2f}ms"
        )
        if args.limit_frames and seen[0] >= args.limit_frames:
            producer.stop()

    print(f"[producer] source={capture.source!r} model={args.model} "
          f"backend={detector.__class__.__name__} "
          f"mirrored={args.mirrored}")
    producer.start(on_feature=on_feature)
    try:
        while producer.is_running or capture.is_running:
            # Natural end of a video file: drain whatever remains.
            if capture.ended and producer.frames_processed >= capture.frames_read:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("[producer] interrupted")
    finally:
        producer.stop()

    stats = producer.stats()
    lat = stats["processing_latency_ms"]
    print("-" * 60)
    print(f"[summary  ] frames_processed={stats['frames_processed']} "
          f"frames_with_hands={stats['frames_with_hands']} "
          f"dropped={stats['dropped_frames']}")
    print(f"[summary  ] detection latency mean={lat['mean_ms']:.2f}ms "
          f"p95={lat['p95_ms']:.2f}ms n={lat['n']}")
    return stats


def main(argv=None) -> dict:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if args.smoke:
        return _run_smoke()
    if args.model is None:
        raise SystemExit(
            "live mode requires --model (a YOLO11n-Pose .pt / .onnx / "
            ".engine artifact); headless '--smoke' needs no model."
        )
    return _run_live(args)


if __name__ == "__main__":
    main()
