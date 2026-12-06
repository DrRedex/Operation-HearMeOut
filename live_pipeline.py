"""Step 3 (end-to-end): 30 Hz live sensor loop — vision + IMU/sEMG -> speech.

This module is the *last bridge* of the wearable pipeline: it fuses the
two Step 3 front-ends into one 30 Hz loop and routes every frame through
the full real-time chain::

    USB/CSI camera or video file                    Arduino wrist boards
    (model_a.vision_producer) ....................  (model_a.udp_receiver)
            |  (104,) pose [0:84]                        |  (20,) sensor vec
            |                                            |    [0:12] IMU
            v                                            v   [12:20] sEMG
        assemble_104_frame(pose84, sensor_vec20)  ->  (104,) float32, finite
            |
            v
        LiveSpotter (dual-path debounce: whole-word latch + letter cooldown)
            |
            v
        UtteranceAccumulator  (SPELL:X-Y-Z letter coalescing, 21-IDLE commit)
            |
            v
        SpeechOrchestrator -> LlamaServerClient (Qwen/Qwen3-1.7B Q4_K_M GGUF,
            rolling 3-turn ASRContextBuffer partner context) -> TTSOutput
            (Piper ONNX; deterministic headless PCM fallback)
            |
            v
        spoken phrase + streamed PCM audio

Sensor alignment
----------------
Each camera frame is timestamped ``frame_idx / fps``; the UDP bridge's
:meth:`~model_a.udp_receiver.UdpReceiver.get_latest_vector` picks the
nearest-timestamped IMU/sEMG sample within ``max_age_s`` (0.1 s default)
and zero-fills anything absent or stale, so ``assemble_104_frame`` always
emits a **finite** ``(104,)`` float32 vector. When no UDP receiver is
attached (or the Arduino is silent), the pipeline degrades to *webcam-only
fallback*: the ``[84:104]`` sensor block is cleanly zero-filled and the
loop keeps running at 30 Hz.

Lifecycle
---------
:class:`LivePipeline` owns exactly three resources — the capture thread
(if any), the UDP listener pool, and its own 30 Hz loop thread. ``start()``
/ ``stop()`` (or the blocking context-manager :meth:`LivePipeline.run`)
start and join all of them; nothing is leaked. Every dependency
(camera, pose model, spotter ONNX, ``llama-server`` URL, piper binary) is
optional for the headless paths: the CLI checks use scripted components plus
a real localhost UDP socket and never touch hardware, model weights, or the
filesystem.

Run the headless smoke / contract checks / simulated end-to-end loop (no
temp files, stdlib + NumPy only) from the repo root::

    python live_pipeline.py --smoke
    python live_pipeline.py --sim --frames 240

And the real loop on the device (Jetson Orin Nano defaults)::

    python live_pipeline.py --live --camera 0 --pose-model yolov11n-pose.engine \
        --url http://127.0.0.1:8080 --piper-cmd piper --piper-model en_US.og.onnx
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from typing import Self  # Python 3.11+
except ImportError:
    from typing_extensions import Self

import numpy as np

from model_a.features import (
    BOTH_HANDS_FEATURES,
    DEFAULT_SEMG_CHANNELS,
    FRAME_FEATURES,
    IMU_FEATURES,
)
from model_a.live_spotter import SpotEvent
from model_a.udp_receiver import (
    DEFAULT_LEFT_PORT,
    DEFAULT_MAX_AGE_S,
    DEFAULT_RIGHT_PORT,
    VEC_DIM,
    UdpReceiver,
    overlay_frame,
    send_simulated_packet,
)
from model_a.vision_producer import FRAME_DIM, POSE_DIM, POSE_END

_log = logging.getLogger("live_pipeline")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Nominal pipeline cadence (matches the spotter/accumulator 30 Hz contract).
DEFAULT_FPS: float = 30.0
#: How long produce_once() waits for a fresh camera frame each iteration.
DEFAULT_FRAME_TIMEOUT_S: float = 0.25
#: Sensor staleness gate (same default as udp_receiver).
DEFAULT_SENSOR_MAX_AGE_S: float = DEFAULT_MAX_AGE_S
#: Consecutive empty iterations before the loop treats the source as ended.
DEFAULT_IDLE_EXHAUSTION_S: float = 2.0

# Re-exported dims so run_model_b reports can reference the layout without
# importing the sensor/vision modules themselves.
__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_FRAME_TIMEOUT_S",
    "DEFAULT_LEFT_PORT",
    "DEFAULT_RIGHT_PORT",
    "DEFAULT_SENSOR_MAX_AGE_S",
    "FRAME_DIM",
    "POSE_DIM",
    "VEC_DIM",
    "LivePipeline",
    "LivePipelineConfig",
    "ScriptedSpotter",
    "ScriptedVision",
    "assemble_104_frame",
    "sensor_available",
    "simulated_sensor_loop",
]

#: Layout anchors into the fused (104,) frame (referenced in reports/docs).
_IMU_START = POSE_END  # 84
_SEMG_START = POSE_END + IMU_FEATURES  # 96


# ---------------------------------------------------------------------------
# Frame fusion
# ---------------------------------------------------------------------------


def assemble_104_frame(
    pose_84,
    sensor_vec_20=None,
) -> np.ndarray:
    """Fuse a ``(84,)`` pose block and an optional ``(20,)`` sensor vector.

    Builds the exact ``(104,)`` float32 layout that ``features.py`` /
    ``LiveSpotter`` consume::

        [0:84]   pose  (left 42 + right 42 wrist-centered hands)
        [84:96]  IMU   (left acc_xyz,gyro_xyz 6 + right 6)
        [96:104] sEMG  (8 channels)

    Overlay semantics delegate to ``udp_receiver.overlay_frame`` (the
    single source of truth for the ``[84:96]`` / ``[96:104]`` slicing); a
    ``None`` sensor vector (or one the caller chose to drop — webcam-only
    fallback) zero-fills the sensor block. Every output element is finite
    float32 regardless of the inputs: NaN/Inf in either block is replaced
    with ``0.0``.

    Args:
        pose_84: ``(84,)`` wrist-centered, hand-scale-normalized pose.
        sensor_vec_20: Optional ``(20,)`` vector ``[0:12]`` IMU +
            ``[12:20]`` sEMG (e.g. ``UdpReceiver.get_latest_vector``).

    Returns:
        np.ndarray: Contiguous ``(104,)`` float32 frame, fully finite.

    Raises:
        ValueError: On a wrong-shaped ``pose_84`` or ``sensor_vec_20``.
    """
    pose = np.asarray(pose_84, dtype=np.float32).reshape(-1)
    if pose.shape[0] != POSE_DIM:
        raise ValueError(
            f"pose_84 must be ({POSE_DIM},), got {pose.shape}"
        )
    base = np.zeros(FRAME_FEATURES, dtype=np.float32)
    base[:POSE_DIM] = np.where(np.isfinite(pose), pose, 0.0)

    if sensor_vec_20 is not None:
        vec = np.asarray(sensor_vec_20, dtype=np.float32).reshape(-1)
        if vec.shape[0] != VEC_DIM:
            raise ValueError(
                f"sensor_vec_20 must be ({VEC_DIM},), got {vec.shape}"
            )
        base = overlay_frame(base, vec)
    out = np.ascontiguousarray(
        np.where(np.isfinite(base), base, 0.0).astype(np.float32)
    )
    return out


def sensor_available(
    receiver: Any,
    target_ts: float,
    max_age_s: float = DEFAULT_SENSOR_MAX_AGE_S,
) -> bool:
    """True when at least one wrist stream can serve a sample near the frame.

    Uses the receiver's public ``stats()``: a stream is *alive* for
    ``target_ts`` when it has buffered samples and the frame lies within
    the ring's retained window ``[newest - retention_s, newest]`` roughly
    ``max_age_s`` beyond either edge (the ring holds the last ~2 s of
    telemetry, so early frames during a long capture still count as fused
    as long as their timestamp is reachable by sample alignment).
    ``None`` receiver (webcam-only fallback) is never available.

    Args:
        receiver: A started :class:`~model_a.udp_receiver.UdpReceiver`.
        target_ts: Camera frame timestamp in seconds (``frame_idx / fps``).
        max_age_s: Staleness gate.

    Returns:
        bool: Whether fresh telemetry exists for this frame.
    """
    if receiver is None:
        return False
    try:
        stats = receiver.stats()
    except Exception:  # noqa: BLE001 - never-halt pipeline boundary
        return False
    retention: float = float(stats.get("retention_s", 0.0))
    for role in ("left", "right"):
        entry = stats.get(role, {})
        last_ts = entry.get("last_ts_s")
        if entry.get("samples", 0) <= 0 or last_ts is None:
            continue
        newest = float(last_ts)
        oldest = newest - retention
        if (
            float(target_ts) >= oldest - max_age_s
            and float(target_ts) <= newest + max_age_s
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class LivePipelineConfig:
    """Tunables for the 30 Hz live loop.

    Attributes:
        fps: Nominal loop cadence; also the spotter/accumulator frame rate
            used for the ``frame_idx / fps`` sensor-alignment timestamps.
        pace: When True (default) the loop sleeps to ``1/fps`` between
            frames — real-time operation. Set False to run flat-out
            (headless tests, simulations, CI).
        frame_timeout_s: How long ``produce_once`` waits for a fresh frame
            per iteration.
        sensor_max_age_s: Staleness gate handed to ``get_latest_vector``.
        idle_exhaustion_s: Consecutive no-frame runtime before the loop
            declares the video source ended and stops (natural end of a
            file-based source).
    """

    fps: float = DEFAULT_FPS
    pace: bool = True
    frame_timeout_s: float = DEFAULT_FRAME_TIMEOUT_S
    sensor_max_age_s: float = DEFAULT_SENSOR_MAX_AGE_S
    idle_exhaustion_s: float = DEFAULT_IDLE_EXHAUSTION_S

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")
        if self.frame_timeout_s < 0:
            raise ValueError(
                f"frame_timeout_s must be >= 0, got {self.frame_timeout_s}"
            )
        if self.sensor_max_age_s < 0:
            raise ValueError(
                f"sensor_max_age_s must be >= 0, got {self.sensor_max_age_s}"
            )
        if self.idle_exhaustion_s <= 0:
            raise ValueError(
                f"idle_exhaustion_s must be > 0, got {self.idle_exhaustion_s}"
            )


# ---------------------------------------------------------------------------
# Headless components (deterministic stand-ins for hardware/model backends)
# ---------------------------------------------------------------------------


class ScriptedSpotter:
    """Deterministic :class:`~model_a.live_spotter.LiveSpotter` stand-in.

    Implements the duck-typed ``process_frame(frame) -> SpotEvent | None``
    contract :class:`UtteranceAccumulator` requires, emitting one real
    :class:`~model_a.live_spotter.SpotEvent` per planned frame index. Used
    by the smoke check and the simulated end-to-end loop so the spotter ->
    accumulator -> orchestrator chain is exercised with zero model weights.
    """

    def __init__(
        self,
        plan: Mapping[int, str] | Sequence[tuple[int, str]] = (),
        *,
        conf: float = 0.93,
    ) -> None:
        if isinstance(plan, Mapping):
            items = list(plan.items())
        else:
            items = [(int(f), str(g)) for f, g in plan]
        self.plan: dict[int, str] = dict(items)
        self.conf = float(conf)
        self.frames_seen = 0
        self.events: list[SpotEvent] = []

    def process_frame(
        self,
        frame,
        timestamp_s: float | None = None,
    ) -> SpotEvent | None:
        """Emit the planned gloss for this frame index, else ``None``."""
        idx = self.frames_seen
        self.frames_seen += 1
        gloss = self.plan.get(idx)
        if gloss is None:
            return None
        ev = SpotEvent(
            gloss=gloss,
            label_id=0,
            conf=self.conf,
            frame_idx=idx,
            timestamp_s=(
                float(timestamp_s)
                if timestamp_s is not None
                else idx / DEFAULT_FPS
            ),
            latency_ms=0.0,
        )
        self.events.append(ev)
        return ev

    def reset(self) -> None:
        """Clear the frame counter and emitted-event history."""
        self.frames_seen = 0
        self.events = []

    def summary(self) -> dict[str, Any]:
        return {
            "backend": "scripted",
            "frames_processed": int(self.frames_seen),
            "emitted_events": [e.gloss for e in self.events],
        }


class ScriptedVision:
    """Headless vision producer handing out synthetic ``(104,)`` frames.

    Mirrors :meth:`~model_a.vision_producer.VisionProducer.produce_once`
    (``timeout`` ignored — frames are always immediately available) and
    serves exactly ``n_frames`` deterministic, finite pose frames before
    returning ``None``. The fake spotter ignores the contents; the pose
    values are only there so ``assemble_104_frame`` sees a realistic,
    finite ``[0:84]`` block.
    """

    def __init__(self, n_frames: int = 0, *, pose_scale: float = 0.01) -> None:
        self.n_frames = int(n_frames)
        self.pose_scale = float(pose_scale)
        self.produced = 0

    def produce_once(self, _timeout: float = 0.0):
        """Return the next synthetic ``(104,)`` float32 frame or ``None``."""
        if self.produced >= self.n_frames:
            return None
        self.produced += 1
        frame = np.zeros(FRAME_DIM, dtype=np.float32)
        ramp = np.linspace(-1.0, 1.0, POSE_DIM, dtype=np.float32)
        frame[:POSE_DIM] = ramp * self.pose_scale
        return frame


# ---------------------------------------------------------------------------
# The 30 Hz live loop
# ---------------------------------------------------------------------------


class LivePipeline:
    """End-to-end 30 Hz sensor loop fusing vision + IMU/sEMG -> speech.

    Owns the loop thread (and optionally a camera capture object and the
    UDP receiver) and drives one complete pipeline step per frame:

    ``produce_once`` (vision) -> ``assemble_104_frame`` (with the nearest
    UDP sensor vector, webcam-only zero-fill when stale) ->
    ``orchestrator.step(frame)``, which runs the wrapped
    :class:`~model_a.live_spotter.LiveSpotter` dual-path debounce, buffers
    emitted glosses in :class:`UtteranceAccumulator` (``SPELL:X-Y-Z``
    coalescing), and on an IDLE-commit hands the payload to the SLM + TTS.

    Args:
        vision: Anything exposing ``produce_once(timeout) -> (104,) float32
            | None`` — e.g. a ``VisionProducer`` (un-threaded; feed it a
            started :class:`~model_a.vision_producer.FrameCapture`) or a
            :class:`ScriptedVision` for tests.
        spotter: ``LiveSpotter`` (or ``ScriptedSpotter``) with a
            ``process_frame``/``step`` method.
        orchestrator: A :class:`~model_b.orchestrator.SpeechOrchestrator`
            whose ``accumulator`` must wrap ``spotter`` (validated).
        udp: Optional started/startable
            :class:`~model_a.udp_receiver.UdpReceiver`. ``None`` selects
            the webcam-only fallback (sensor columns always zero).
        capture: Optional :class:`~model_a.vision_producer.FrameCapture`
            whose lifecycle the pipeline owns (started/stopped with it).
        config: :class:`LivePipelineConfig` tuning.
    """

    def __init__(
        self,
        *,
        vision: Any,
        spotter: Any,
        orchestrator: Any,
        udp: UdpReceiver | None = None,
        capture: Any | None = None,
        config: LivePipelineConfig | None = None,
    ) -> None:
        self.vision = vision
        self.spotter = spotter
        self.orchestrator = orchestrator
        self.udp = udp
        self._capture = capture
        self.config = config if config is not None else LivePipelineConfig()
        if (
            getattr(self.orchestrator.accumulator, "spotter", None)
            is not spotter
        ):
            raise ValueError(
                "orchestrator.accumulator must be a UtteranceAccumulator "
                "wrapping the given spotter (so frames route spotter -> "
                "accumulator -> orchestrator exactly once)"
            )
        self._produce: Callable[[float], object | None]
        produce = getattr(self.vision, "produce_once", None)
        if not callable(produce):
            raise TypeError(
                "vision must expose produce_once(timeout) -> (104,) float32 "
                f"| None; got {type(vision).__name__}"
            )
        self._produce = produce

        self.frame_idx = 0
        self.frames_fed = 0
        self.frames_with_sensor = 0
        self.fallback_frames = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.errors: list[str] = []

    # -- lifecycle ----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> LivePipeline:
        """Start capture + UDP listeners and the 30 Hz loop thread."""
        if self._thread is not None:
            return self
        self._stop.clear()
        if self._capture is not None:
            self._capture.start()
        if self.udp is not None:
            self.udp.start()
        self._thread = threading.Thread(
            target=self._loop, name="live-pipeline", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, join_timeout: float = 2.0) -> None:
        """Stop the loop thread, UDP listeners, and the capture thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        if self.udp is not None:
            self.udp.stop(join_timeout=join_timeout)
        if self._capture is not None:
            self._capture.stop(join_timeout=join_timeout)

    def run(
        self,
        *,
        max_frames: int | None = None,
        max_seconds: float | None = None,
        pace: bool | None = None,
    ) -> dict[str, Any]:
        """Blocking bounded loop on the calling thread + clean shutdown.

        Starts the capture/UDP resources, runs the loop until ``max_frames``
        frames are fed, ``max_seconds`` elapse, the source ends, or the
        pipeline is stopped, then joins every resource and returns the
        :meth:`summary`. Prefer this for headless tests/simulations; use
        :meth:`start`/:meth:`stop` for a daemonized live service.
        """
        if self._thread is not None:
            raise RuntimeError(
                "pipeline already running in background; stop() it first"
            )
        if self._capture is not None:
            self._capture.start()
        if self.udp is not None:
            self.udp.start()
        try:
            self._loop(
                max_frames=max_frames,
                max_seconds=max_seconds,
                pace=pace,
            )
        finally:
            if self.udp is not None:
                self.udp.stop()
            if self._capture is not None:
                self._capture.stop()
        return self.summary()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # -- loop internals -------------------------------------------------------

    def _loop(
        self,
        *,
        max_frames: int | None = None,
        max_seconds: float | None = None,
        pace: bool | None = None,
    ) -> None:
        cfg = self.config
        use_pace = cfg.pace if pace is None else bool(pace)
        min_interval = 1.0 / cfg.fps if use_pace and cfg.fps > 0 else 0.0
        idle_limit = max(10, round(cfg.fps * cfg.idle_exhaustion_s))
        start_wall = time.perf_counter()
        idle = 0
        while not self._stop.is_set():
            if max_frames is not None and self.frames_fed >= int(max_frames):
                break
            if max_seconds is not None and (
                time.perf_counter() - start_wall >= float(max_seconds)
            ):
                break
            t0 = time.perf_counter()
            try:
                advanced = self._step()
            except Exception as exc:  # noqa: BLE001 - pipeline boundary
                self.errors.append(f"{type(exc).__name__}: {exc}")
                _log.exception("live pipeline step failed")
                break
            idle = 0 if advanced else idle + 1
            if not advanced and idle >= idle_limit:
                _log.info("sensor/vision source ended after %d idle frames", idle)
                break
            if min_interval > 0:
                remaining = min_interval - (time.perf_counter() - t0)
                if remaining > 0:
                    self._stop.wait(remaining)

    def _produce_frame(self):
        """Fresh ``(104,)`` float32 frame from the vision source or None."""
        out = self._produce(self.config.frame_timeout_s)
        if out is None:
            return None
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        if arr.shape != (FRAME_DIM,):
            raise ValueError(
                f"vision feature frame must be ({FRAME_DIM},), got {arr.shape}"
            )
        return arr

    def _step(self) -> bool:
        """One pipeline iteration. Returns True when a frame was consumed."""
        cfg = self.config
        frame = self._produce_frame()
        if frame is None:
            return False
        target_ts = self.frame_idx / cfg.fps
        sensor_vec: np.ndarray | None = None
        if self.udp is not None:
            sensor_vec = self.udp.get_latest_vector(
                target_ts, max_age_s=cfg.sensor_max_age_s
            )
        full = assemble_104_frame(frame[:POSE_DIM], sensor_vec)
        fresh = (
            sensor_available(self.udp, target_ts, cfg.sensor_max_age_s)
            if self.udp is not None
            else False
        )
        self.frame_idx += 1
        self.frames_fed += 1
        if fresh:
            self.frames_with_sensor += 1
        else:
            self.fallback_frames += 1
        # Spotter (dual-path debounce) -> accumulator (SPELL coalescing) ->
        # orchestrator (SLM + TTS + rolling 3-turn context) in one call.
        self.orchestrator.step(full)
        return True

    # -- reporting ------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """JSON-serializable pipeline report (frames, speech, lifecycle)."""
        spotter_summary = getattr(self.spotter, "summary", None)
        spotter = (
            spotter_summary()
            if callable(spotter_summary)
            else {"frames_processed": int(getattr(self.spotter, "frames_seen", 0))}
        )
        return {
            "fps": float(self.config.fps),
            "frame_dim": FRAME_DIM,
            "pose_dim": POSE_DIM,
            "sensor_vec_dim": VEC_DIM,
            "frames_fed": int(self.frames_fed),
            "frames_with_sensor": int(self.frames_with_sensor),
            "fallback_frames": int(self.fallback_frames),
            "utterance_count": len(self.orchestrator.results),
            "utterances": [
                r.to_dict() for r in self.orchestrator.results
            ],
            "context_turns": [
                {"speaker": t.speaker, "text": t.text}
                for t in self.orchestrator.asr.turns()
            ],
            "context_cap": 3,
            "errors": list(self.errors),
            "spotter": spotter,
            "sensor": self.udp.stats() if self.udp is not None else None,
            "lifecycle": {
                "loop_thread_alive": self.is_running,
                "udp_running": bool(
                    self.udp is not None and self.udp.is_running
                ),
                "capture_running": bool(
                    self._capture is not None
                    and getattr(self._capture, "is_running", False)
                ),
            },
        }


# ---------------------------------------------------------------------------
# Simulated end-to-end loop (shared by --sim and run_model_b --mode sensors)
# ---------------------------------------------------------------------------


def simulated_sensor_loop(
    n_frames: int = 240,
    glosses: Sequence[str] = ("HELLO", "WATER"),
    *,
    sensor_span_frac: float = 1.0,
    pace: bool = False,
    sensor_hz: float = 50.0,
) -> dict[str, Any]:
    """Deterministic full-loop run with scripted vision + loopback UDP.

    Builds real ``UtteranceAccumulator`` / ``SpeechOrchestrator`` /
    ``ASRContextBuffer`` / ``TTSOutput`` components, a real loopback
    :class:`UdpReceiver` on ephemeral ports pre-filled with simulated
    wrist telemetry (``send_simulated_packet``), and a scripted spotter
    whose plan emits one gloss per utterance slot. No camera, no model
    weights, no llama-server, no piper binary, and no files are touched.

    Args:
        n_frames: Frames to feed (30 Hz cadence bookkeeping).
        glosses: Glosses emitted by the scripted spotter, one per
            utterance, spaced so the 21-IDLE commit window (0.70 s @ 30 FPS)
            cleanly separates them.
        sensor_span_frac: Fraction of the timeline pre-filled with
            simulated telemetry (``1.0`` = every frame fused; ``0.0`` =
            pure webcam-only fallback).
        pace: Real-time pacing (False = run flat-out for CI/tests).
        sensor_hz: Simulated per-wrist packet rate.

    Returns:
        dict: :meth:`LivePipeline.summary` plus the receiver's ``udp``
        stats, fully JSON-serializable.
    """
    from model_b.asr_context import ASRContextBuffer
    from model_b.orchestrator import (
        MockTranslatorClient,
        SpeechOrchestrator,
    )
    from model_b.tts_output import TTSOutput
    from model_b.utterance_buffer import UtteranceAccumulator

    n = max(1, int(n_frames))
    glosses = tuple(glosses) or ("HELLO", "WATER")
    plan = {40 + i * 90: gloss for i, gloss in enumerate(glosses)}

    spotter = ScriptedSpotter(plan)
    accumulator = UtteranceAccumulator(spotter=spotter)
    orchestrator = SpeechOrchestrator(
        accumulator=accumulator,
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    orchestrator.partner_speech("Good morning, how can I help you?")

    rx = UdpReceiver(
        host="127.0.0.1",
        left_port=0,
        right_port=0,
        max_age_s=DEFAULT_SENSOR_MAX_AGE_S,
    )
    rx.start()
    try:
        span_s = (n / DEFAULT_FPS) * max(0.0, min(1.0, float(sensor_span_frac)))
        t = 0.0
        while t <= span_s:
            ts_ms = t * 1000.0
            send_simulated_packet(
                rx.left_port,
                host="127.0.0.1",
                ts_ms=ts_ms,
                imu=(t, -t, 0.5, 0.1, 0.2, 0.3),
                emg=tuple(0.1 * (i + 1) for i in range(DEFAULT_SEMG_CHANNELS)),
                fmt="csv",
            )
            send_simulated_packet(
                rx.right_port,
                host="127.0.0.1",
                ts_ms=ts_ms,
                imu=(0.5 * t, 0.25, -0.25, 0.3, 0.2, 0.1),
                fmt="binary",
            )
            t += 1.0 / float(sensor_hz)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and rx.stats()["left"]["packets"] < 1:
            time.sleep(0.005)

        pipeline = LivePipeline(
            vision=ScriptedVision(n_frames=n),
            spotter=spotter,
            orchestrator=orchestrator,
            udp=rx,
            config=LivePipelineConfig(fps=DEFAULT_FPS, pace=bool(pace)),
        )
        report = pipeline.run(max_frames=n)
        report["udp"] = rx.stats()
        return report
    finally:
        rx.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_pipeline",
        description=(
            "Step 3 end-to-end 30 Hz live sensor loop: vision pose + "
            "wrist IMU/sEMG -> sign spotter -> SLM -> Piper TTS."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Headless smoke/contract checks — no camera, weights, or temp files.",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Run the simulated end-to-end loop (scripted vision/spotter + "
             "loopback UDP) without hardware.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run the real loop (requires --camera and --pose-model).",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="USB camera index, video file path, or gstreamer pipeline string.",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=None,
        help="YOLO11n-Pose artifact (.pt / .onnx / .engine).",
    )
    parser.add_argument(
        "--spotter-onnx",
        type=Path,
        default=Path(__file__).resolve().parent / "model_a" / "model_a.onnx",
        help="model_a SignSpotterBiGRU ONNX graph.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path(__file__).resolve().parent / "model_a" / "labels.json",
        help="labels.json (shared vocabulary).",
    )
    parser.add_argument(
        "--conf-thres", type=float, default=0.25,
        help="Pose-detection confidence threshold.",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device for ultralytics (cpu / cuda:0).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Pose-detection input size.",
    )
    parser.add_argument(
        "--left-port", type=int, default=DEFAULT_LEFT_PORT,
        help="Left wrist UDP listen port (0 = ephemeral).",
    )
    parser.add_argument(
        "--right-port", type=int, default=DEFAULT_RIGHT_PORT,
        help="Right wrist UDP listen port (0 = ephemeral).",
    )
    parser.add_argument(
        "--udp-host", type=str, default="0.0.0.0",
        help="UDP bind address (127.0.0.1 for localhost-only testing).",
    )
    parser.add_argument(
        "--no-udp", action="store_true",
        help="Webcam-only fallback: skip the UDP receiver entirely.",
    )
    parser.add_argument(
        "--url", default=None,
        help="llama-server origin (e.g. http://127.0.0.1:8080); default: "
             "headless MockTranslatorClient.",
    )
    parser.add_argument(
        "--piper-cmd", default=None,
        help="Piper binary path (with --piper-model enables real TTS).",
    )
    parser.add_argument(
        "--piper-model", default=None,
        help="Piper .onnx voice file (with --piper-cmd).",
    )
    parser.add_argument(
        "--frames", type=int, default=240,
        help="Simulated-loop frame count (and live loop cap when set).",
    )
    parser.add_argument(
        "--max-seconds", type=float, default=None,
        help="Live loop wall-clock cap (None = run until Ctrl-C).",
    )
    parser.add_argument(
        "--glosses",
        nargs="+",
        default=["HELLO", "WATER"],
        metavar="GLOSS",
        help="Simulated spotter plan: one gloss per utterance.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def _run_smoke() -> dict[str, Any]:
    """Headless contract checks: fusion, fallback, routing, lifecycle."""
    from model_b.asr_context import ASRContextBuffer
    from model_b.orchestrator import (
        MockTranslatorClient,
        SpeechOrchestrator,
    )
    from model_b.tts_output import TTSOutput
    from model_b.utterance_buffer import UtteranceAccumulator

    def check(name: str, cond: object) -> None:
        assert cond, name
        print(f"  PASS {name}")

    print("[smoke] import ok: live_pipeline")
    print(f"[layout] [0:84] = pose (left 42 + right 42); "
          f"[84:96] = IMU left(6)+right(6); [96:104] = sEMG({DEFAULT_SEMG_CHANNELS})")
    print(f"[layout] {DEFAULT_FPS} Hz loop; sensor max age "
          f"{DEFAULT_SENSOR_MAX_AGE_S:.2f} s; webcam-only fallback = zero-filled tail")

    # -- 1. assemble_104_frame contract -----------------------------------
    pose = np.linspace(-1.0, 1.0, POSE_DIM, dtype=np.float32)
    solo = assemble_104_frame(pose, None)
    check("vision-only frame is (104,) float32 finite",
          solo.shape == (FRAME_DIM,) and solo.dtype == np.float32
          and bool(np.isfinite(solo).all()))
    check("vision-only keeps [0:84] pose",
          bool(np.allclose(solo[:POSE_DIM], pose)))
    check("vision-only zero-fills [84:104]",
          bool(np.all(solo[POSE_DIM:] == 0.0)))

    vec = np.linspace(-2.0, 2.0, VEC_DIM, dtype=np.float32)
    fused = assemble_104_frame(pose, vec)
    check("fused writes [84:96] from vec[0:12]",
          bool(np.allclose(fused[BOTH_HANDS_FEATURES : _SEMG_START], vec[:12])))
    check("fused writes [96:104] from vec[12:20]",
          bool(np.allclose(fused[_SEMG_START:], vec[12:])))
    check("fused leaves [0:84] untouched",
          bool(np.allclose(fused[:POSE_DIM], pose)))

    dirty = np.zeros(VEC_DIM, dtype=np.float32)
    dirty[1], dirty[2] = float("nan"), float("inf")
    sanitized = assemble_104_frame(pose, dirty)
    check("NaN/Inf sensor payload sanitized to 0.0",
          sanitized[BOTH_HANDS_FEATURES + 1] == 0.0
          and sanitized[BOTH_HANDS_FEATURES + 2] == 0.0
          and bool(np.isfinite(sanitized).all()))

    bad_pose = np.zeros(10, dtype=np.float32)
    bad_vec = np.zeros(5, dtype=np.float32)
    for shape_case, shape_name in (
        ((bad_pose, None), "short pose"),
        ((pose, bad_vec), "short sensor vec"),
    ):
        try:
            assemble_104_frame(*shape_case)
            raise AssertionError(f"{shape_name} did not raise")
        except ValueError:
            check(f"assemble rejects {shape_name}", True)

    # -- 2. loopback UDP receiver + alignment -----------------------------
    rx = UdpReceiver(
        host="127.0.0.1", left_port=0, right_port=0,
        max_age_s=DEFAULT_SENSOR_MAX_AGE_S,
    )
    rx.start()
    try:
        check("empty ring -> sensor unavailable",
              sensor_available(rx, 0.5) is False)
        ok_l = send_simulated_packet(
            rx.left_port, host="127.0.0.1", ts_ms=500.0,
            imu=(1, 2, 3, 4, 5, 6),
            emg=tuple(0.1 * (i + 1) for i in range(DEFAULT_SEMG_CHANNELS)),
            fmt="csv",
        )
        ok_r = send_simulated_packet(
            rx.right_port, host="127.0.0.1", ts_ms=500.0,
            imu=(10, 11, 12, 13, 14, 15), fmt="binary",
        )
        check("simulated left+right packets sent", ok_l and ok_r)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (
            rx.stats()["left"]["packets"] < 1
            or rx.stats()["right"]["packets"] < 1
        ):
            time.sleep(0.005)
        check("aligned frame -> sensor available",
              sensor_available(rx, 0.5) is True)
        check("stale frame -> sensor unavailable",
              sensor_available(rx, 9.0) is False)
        v = rx.get_latest_vector(0.5)
        joined = assemble_104_frame(pose, v)
        check("fusion lands left IMU [84:90]",
              bool(np.allclose(joined[84:90], [1, 2, 3, 4, 5, 6])))
        check("fusion lands right IMU [90:96]",
              bool(np.allclose(joined[90:96], [10, 11, 12, 13, 14, 15])))
        check("fusion lands sEMG [96:104]",
              bool(np.isclose(joined[96], 0.1, atol=1e-6) and np.isclose(joined[103], 0.8, atol=1e-6)))
    finally:
        rx.stop()
    check("receiver joins cleanly (no leaked sockets/threads)",
          rx.is_running is False)

    # -- 3. full routing + coalescing + lifecycle -------------------------
    plan = {40: "HELLO", 45: "F", 46: "A", 47: "I", 48: "Z", 140: "WATER"}
    spotter = ScriptedSpotter(plan)
    accumulator = UtteranceAccumulator(spotter=spotter)
    orchestrator = SpeechOrchestrator(
        accumulator=accumulator,
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    orchestrator.partner_speech("Good morning, how can I help you?")
    pipe = LivePipeline(
        vision=ScriptedVision(n_frames=200),
        spotter=spotter,
        orchestrator=orchestrator,
        config=LivePipelineConfig(fps=DEFAULT_FPS, pace=False),
    )
    report = pipe.run(max_frames=200)
    check("loop fed exactly 200 frames", report["frames_fed"] == 200)
    check("two utterances committed", report["utterance_count"] == 2)
    gestures1 = [g["gloss"] for g in report["utterances"][0]["utterance"]["gestures"]]
    check("letters coalesced into SPELL:F-A-I-Z: " + str(gestures1),
          gestures1 == ["HELLO", "SPELL:F-A-I-Z"])
    check("spoken text non-empty both utterances",
          bool(report["utterances"][0]["spoken_text"])
          and bool(report["utterances"][1]["spoken_text"]))
    check("partner context rolled into 3-turn cap",
          len(report["context_turns"]) <= 3
          and report["context_turns"][0]["speaker"] == "partner")
    check("lifecycle clean after run()",
          report["lifecycle"]["loop_thread_alive"] is False
          and report["lifecycle"]["udp_running"] is False)
    check("zero pipeline errors", report["errors"] == [])

    # -- webcam-only fallback (no UDP attached) ---------------------------
    spotter2 = ScriptedSpotter({40: "HELLO"})
    orch2 = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(spotter=spotter2),
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    pipe2 = LivePipeline(
        vision=ScriptedVision(n_frames=100),
        spotter=spotter2,
        orchestrator=orch2,
        config=LivePipelineConfig(fps=DEFAULT_FPS, pace=False),
    )
    report2 = pipe2.run(max_frames=100)
    check("vision-only: every frame fell back to zeroed sensors",
          report2["fallback_frames"] == 100
          and report2["frames_with_sensor"] == 0)
    check("vision-only: utterance still commits",
          report2["utterance_count"] == 1
          and bool(report2["utterances"][0]["spoken_text"]))

    # -- threaded lifecycle smoke -----------------------------------------
    spotter3 = ScriptedSpotter({5: "YES"})
    pipe3 = LivePipeline(
        vision=ScriptedVision(n_frames=20),
        spotter=spotter3,
        orchestrator=SpeechOrchestrator(
            accumulator=UtteranceAccumulator(spotter=spotter3),
            asr=ASRContextBuffer(),
            llm_client=MockTranslatorClient(),
            tts=TTSOutput(),
        ),
        config=LivePipelineConfig(fps=DEFAULT_FPS, pace=True),
    )
    pipe3.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and pipe3.is_running:
        time.sleep(0.02)
    pipe3.stop()
    check("threaded start/stop joins without leaks", pipe3.is_running is False)

    print("[smoke] PASS — assemble/fusion/fallback/routing/lifecycle verified; "
          "no temp files written")
    return {
        "import_ok": True,
        "frame_shape": [FRAME_DIM],
        "fused_sensor_nonzero": bool(np.any(fused[BOTH_HANDS_FEATURES:] != 0.0)),
        "utterance_count": report["utterance_count"],
        "fallback_frames": report2["fallback_frames"],
    }


def _run_sim(args) -> dict[str, Any]:
    """Headless simulated end-to-end loop (no hardware)."""
    print(f"[sim ] scripted 30 Hz loop, {args.frames} frames, "
          f"glosses={list(args.glosses)}")
    report = simulated_sensor_loop(
        n_frames=args.frames,
        glosses=tuple(args.glosses),
        sensor_span_frac=1.0,
        pace=False,
    )
    print(f"[sim ] frames={report['frames_fed']} "
          f"sensor-fused={report['frames_with_sensor']} "
          f"fallback={report['fallback_frames']} "
          f"utterances={report['utterance_count']}")
    for u in report["utterances"]:
        print(f"[sim ]   {u['spoken_text']!r} "
              f"({u['chunk_count']} chunks, {u['bytes_emitted']} bytes)")
    return report


def _run_live(args) -> dict[str, Any]:
    """Real loop: camera + pose model + UDP sensors + llama-server + Piper."""
    from model_a.live_spotter import LiveSpotter, SpotterConfig
    from model_a.udp_receiver import UdpReceiver
    from model_a.vision_producer import (
        FrameCapture,
        VisionProducer,
        create_hand_detector,
    )
    from model_b.asr_context import ASRContextBuffer
    from model_b.orchestrator import (
        LlamaServerClient,
        MockTranslatorClient,
        SpeechOrchestrator,
    )
    from model_b.tts_output import TTSOutput
    from model_b.utterance_buffer import UtteranceAccumulator

    if args.camera is None:
        raise SystemExit(
            "--live requires --camera (camera index, video file, or "
            "pipeline string); pass --sim for a headless simulated run"
        )
    if args.pose_model is None:
        raise SystemExit("--live requires --pose-model (YOLO11n-Pose artifact)")

    capture = FrameCapture(args.camera, name="live")
    detector = create_hand_detector(
        args.pose_model,
        conf_thres=args.conf_thres,
        device=args.device,
        imgsz=args.imgsz,
    )
    vision = VisionProducer(detector, capture=capture, max_fps=0.0)
    spotter = LiveSpotter(
        args.spotter_onnx,
        args.labels,
        config=SpotterConfig(fps=DEFAULT_FPS),
    )
    accumulator = UtteranceAccumulator(spotter=spotter, fps=DEFAULT_FPS)
    if args.url:
        llm_client: Any = LlamaServerClient(base_url=args.url, timeout=5.0)
    else:
        llm_client = MockTranslatorClient()
    tts = TTSOutput(
        piper_cmd=args.piper_cmd,
        piper_model=args.piper_model,
    ) if args.piper_model else TTSOutput()
    orchestrator = SpeechOrchestrator(
        accumulator=accumulator,
        asr=ASRContextBuffer(),
        llm_client=llm_client,
        tts=tts,
    )
    udp = None
    if not args.no_udp:
        udp = UdpReceiver(
            left_port=args.left_port,
            right_port=args.right_port,
            host=args.udp_host,
            max_age_s=DEFAULT_SENSOR_MAX_AGE_S,
        )
    pipe = LivePipeline(
        vision=vision,
        spotter=spotter,
        orchestrator=orchestrator,
        udp=udp,
        capture=capture,
        config=LivePipelineConfig(fps=DEFAULT_FPS, pace=True),
    )
    udp_desc = (
        f"left:{args.left_port} right:{args.right_port}"
        if udp is not None
        else "none (webcam-only)"
    )
    print(f"[live] camera={args.camera!r} pose={args.pose_model} "
          f"udp={udp_desc} llm={args.url or 'mock'}")
    pipe.start()
    deadline = (
        time.perf_counter() + args.max_seconds
        if args.max_seconds
        else None
    )
    try:
        while deadline is None or time.perf_counter() < deadline:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[live] interrupted")
    finally:
        pipe.stop()
    summary = pipe.summary()
    print(f"[live] frames={summary['frames_fed']} "
          f"sensor-fused={summary['frames_with_sensor']} "
          f"fallback={summary['fallback_frames']} "
          f"utterances={summary['utterance_count']}")
    return summary


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if args.smoke:
        return _run_smoke()
    if args.sim:
        return _run_sim(args)
    if args.live:
        return _run_live(args)
    raise SystemExit(
        "choose a mode: --smoke (contract checks), --sim (headless "
        "simulated loop), or --live (real camera + sensors + SLM + TTS)"
    )


if __name__ == "__main__":
    main()
