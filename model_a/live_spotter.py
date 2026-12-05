"""Stage 8: real-time streaming inference & debouncing engine for Model A.

``LiveSpotter`` wraps a ``model_a.onnx`` graph (input ``"input"``
``(1, 30, 104)`` float32, output ``"logits"`` ``(1, num_classes)``
float32 where ``num_classes`` is resolved dynamically from
``labels.json``) and turns a continuous 30 FPS frame stream into clean
``SpotEvent`` emissions:

- a preallocated circular ring buffer keeps the last ``window_size``
  frames so no per-frame heap churn occurs during inference,
- a 4-stage debounce state machine (threshold -> streak -> cooldown ->
  re-arm latch) suppresses spikes (< ``min_streak`` consecutive votes),
  duplicates from a held sign (> ``cooldown_frames`` with the sign still
  on screen), and re-triggers after a return to ``IDLE``,
- single-letter fingerspelling tokens ("A".."Z", resolved dynamically
  against the active label map) use a shorter ``letter_cooldown_frames``
  and re-fire identical consecutive letters once that cooldown elapses,
  without requiring a return to ``IDLE`` between letters.

The module imports no GUI/camera/display dependencies, so it runs
headless on the Jetson Orin Nano over SSH or systemd.

Run the CLI (replay a recorded session frame by frame):

    python -m model_a.live_spotter --replay-manifest data/calibration/user_01/session_X/manifest.json
    python -m model_a.live_spotter --replay-npz data/.../take_0000.npz
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from model_a.dataset import clip_to_frame_matrix, load_manifest_clips
from model_a.features import (
    DEFAULT_SEMG_CHANNELS,
    build_frame_feature,
    load_label_map,
)

#: Provider priority for the Jetson Orin Nano; filtered against what
#: ``onnxruntime`` actually exposes at runtime.
PREFERRED_PROVIDERS = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

#: Default intra-op thread budget — the Orin Nano 8 GB has 6 cores, so
#: a handful of threads beats oversubscription.
DEFAULT_INTRA_OP_THREADS = 4


def _np_softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (float32-safe)."""
    x = np.asarray(x, dtype=np.float32)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Configuration & event/debug payloads
# ---------------------------------------------------------------------------


@dataclass
class SpotterConfig:
    """Tunable parameters for the streaming debounce engine.

    Attributes:
        window_size (int): Ring-buffer length in frames (default 30).
        num_features (int): Per-frame feature width F (default 104).
        fps (float): Nominal stream rate, used for timestamps and
            ``timestamp_s`` when a caller doesn't supply one.
        conf_threshold (float): Top-1 confidence needed for a frame to
            count toward a streak.
        min_streak (int): Consecutive same-sign windows (>= threshold)
            before an event may fire.
        cooldown_frames (int): Frames after a whole-word emission during
            which no new emission is allowed.
        letter_cooldown_frames (int): Frames after a fingerspelling
            letter emission during which no new letter may emit (default
            7, i.e. ~0.23 s at 30 Hz). Letters may re-fire identical
            consecutive letters once this cooldown elapses without
            returning to IDLE.
        rearm_on_idle (bool): If True, re-emitting the *same* gloss
            requires the classifier to return to IDLE (or drop below
            ``rearm_conf_threshold``) first — prevents duplicate triggers
            while a user holds a sign for > 0.5 s. Applies to whole-word
            signs only; letter emissions ignore the latch.
        rearm_conf_threshold (float): Confidence below which the re-arm
            latch is cleared even without an IDLE frame.
        inference_stride (int): Run ONNX inference every N frames once
            the buffer is full (default 1 = every frame at 30 Hz).
        providers (list[str] | None): Execution providers in priority
            order; ``None`` uses :data:`PREFERRED_PROVIDERS` filtered
            against ``ort.get_available_providers()``.
    """

    window_size: int = 30
    num_features: int = 104
    fps: float = 30.0
    conf_threshold: float = 0.75
    min_streak: int = 4
    cooldown_frames: int = 15
    letter_cooldown_frames: int = 7
    rearm_on_idle: bool = True
    rearm_conf_threshold: float = 0.45
    inference_stride: int = 1
    providers: list[str] | None = None

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.num_features < 1:
            raise ValueError(
                f"num_features must be >= 1, got {self.num_features}"
            )
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")
        if not (0.0 <= self.conf_threshold <= 1.0):
            raise ValueError(
                f"conf_threshold must be in [0, 1], got {self.conf_threshold}"
            )
        if not (0.0 <= self.rearm_conf_threshold <= 1.0):
            raise ValueError(
                "rearm_conf_threshold must be in [0, 1], got "
                f"{self.rearm_conf_threshold}"
            )
        if self.min_streak < 1:
            raise ValueError(f"min_streak must be >= 1, got {self.min_streak}")
        if self.cooldown_frames < 0:
            raise ValueError(
                f"cooldown_frames must be >= 0, got {self.cooldown_frames}"
            )
        if self.letter_cooldown_frames < 0:
            raise ValueError(
                "letter_cooldown_frames must be >= 0, got "
                f"{self.letter_cooldown_frames}"
            )
        if self.inference_stride < 1:
            raise ValueError(
                f"inference_stride must be >= 1, got {self.inference_stride}"
            )


@dataclass
class SpotEvent:
    """A debounced, emitted sign detection."""

    gloss: str
    label_id: int
    conf: float
    frame_idx: int
    timestamp_s: float
    latency_ms: float


def _make_debug(
    *,
    frame_idx: int,
    timestamp_s: float,
    gloss: str,
    label_id: int,
    conf: float,
    streak_gloss: str | None,
    streak_count: int,
    cooldown_remaining: int,
    latched_gloss: str | None,
    emitted: SpotEvent | None,
    letter_streak_gloss: str | None = None,
    letter_streak_count: int = 0,
) -> dict:
    """Lightweight per-frame inspection payload for ``return_debug=True``."""
    return {
        "frame_idx": frame_idx,
        "timestamp_s": timestamp_s,
        "raw_gloss": gloss,
        "label_id": label_id,
        "raw_conf": float(conf),
        "streak_gloss": streak_gloss,
        "streak_count": streak_count,
        "letter_streak_gloss": letter_streak_gloss,
        "letter_streak_count": letter_streak_count,
        "cooldown_remaining": cooldown_remaining,
        "latched_gloss": latched_gloss,
        "emitted_event": emitted,
    }


# ---------------------------------------------------------------------------
# Streaming engine
# ---------------------------------------------------------------------------


class LiveSpotter:
    """ONNX-backed streaming sign spotter with a 4-stage debounce state
    machine (threshold -> streak -> cooldown -> re-arm latch).

    Whole-word signs (any non-letter gloss) follow the classic latch
    semantics: after a fire, re-emitting the *same* gloss requires a
    return to ``IDLE`` (or a drop below ``rearm_conf_threshold``) when
    ``rearm_on_idle`` is True. Single-letter fingerspelling tokens use a
    separate shorter ``letter_cooldown_frames`` and do *not* consult the
    latch, so identical consecutive letters ("L" -> "L" in "HELLO") can
    be emitted as fast as the letter cooldown allows, with no IDLE gap
    required between letters.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        labels_path: str | Path | None = None,
        config: SpotterConfig | None = None,
        session_options=None,
    ) -> None:
        """Create the engine.

        Args:
            onnx_path (str | Path): Exported ``model_a.onnx`` graph.
            labels_path (str | Path | None): ``labels.json`` (defaults to
                ``model_a/labels.json``).
            config (SpotterConfig | None): Engine tuning (defaults).
            session_options: Optional pre-built ``ort.SessionOptions``;
                otherwise a tuned default (graph optimizations on, a
                clean intra-op thread budget) is created.

        Raises:
            ImportError: If ``onnxruntime`` is not installed.
            FileNotFoundError: If the ONNX graph or labels file is missing.
        """
        try:
            import onnxruntime as ort  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "onnxruntime is required by LiveSpotter: `pip install onnxruntime`"
            ) from exc
        self._ort = ort

        self.config = config or SpotterConfig()
        labels_path = Path(
            labels_path
            or Path(__file__).resolve().parent / "labels.json"
        )
        if not Path(onnx_path).is_file():
            raise FileNotFoundError(f"ONNX graph not found: {onnx_path}")
        if not labels_path.is_file():
            raise FileNotFoundError(f"labels file not found: {labels_path}")
        _, id_to_label = load_label_map(labels_path)
        self.id_to_label = {int(k): v for k, v in id_to_label.items()}

        # Provider resolution: filter the requested priority list by what
        # this onnxruntime build exposes, CPU as the floor.
        available = set(ort.get_available_providers())
        requested = self.config.providers or PREFERRED_PROVIDERS
        providers = [p for p in requested if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        opts = session_options or ort.SessionOptions()
        if session_options is None:
            opts.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            opts.intra_op_num_threads = min(
                os.cpu_count() or 1, DEFAULT_INTRA_OP_THREADS
            )

        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=providers
        )
        # Bind I/O dynamically from the graph, never from hardcoded names.
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = list(self.session.get_providers())

        # Preallocated buffers: ring holds the chronological window; the
        # (1, window, F) buffer is what onnxruntime consumes, so steady-
        # state inference produces no per-frame NumPy allocations.
        ws, nf = self.config.window_size, self.config.num_features
        self._ring = np.zeros((ws, nf), dtype=np.float32)
        self._inference_buf = np.zeros((1, ws, nf), dtype=np.float32)

        # Fingerspelling tokens are resolved dynamically against the
        # active label map (single uppercase letter glosses, e.g.
        # "A".."Z" at ids 41..66 today) — never hardcoded id ranges.
        self._letter_label_ids = frozenset(
            label_id
            for label_id, gloss in self.id_to_label.items()
            if isinstance(gloss, str)
            and len(gloss) == 1
            and gloss.isalpha()
            and gloss.isupper()
        )
        self._letter_glosses = frozenset(
            self.id_to_label[i] for i in self._letter_label_ids
        )

        # Streaming statistics (measured, not estimated).
        self.latency_records_ms: list[float] = []
        self.elapsed_s: float = 0.0
        self.inference_calls: int = 0
        self._total_wall: float = 0.0

        self.reset()

    # -- lifecycle ------------------------------------------------------

    def reset(self) -> None:
        """Clear the ring buffer, streak/cooldown state, and re-arm latch."""
        self._ring.fill(0.0)
        self.frames_seen = 0
        self.frame_idx = -1
        self.streak_gloss: str | None = None
        self.streak_count = 0
        self.letter_streak_gloss: str | None = None
        self.letter_streak_count = 0
        self.cooldown_remaining = 0
        self.latched_gloss: str | None = None
        self.events: list[SpotEvent] = []
        # Last inference payload (for debug views before the first run).
        self._last_gloss: str = "—"
        self._last_label: int = -1
        self._last_conf: float = 0.0

    # -- frame feeding --------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_s: float | None = None,
        return_debug: bool = False,
    ) -> SpotEvent | dict | None:
        """Ingest one (104,) float32 frame and run the debounce machine.

        Args:
            frame (np.ndarray): Per-frame feature vector ``(num_features,)``.
            timestamp_s (float | None): Stream timestamp; defaults to
                ``frame_idx / fps``.
            return_debug (bool): If True, return a debug dict instead of
                a ``SpotEvent`` (useful for live monitoring).

        Returns:
            SpotEvent | None: Emitted event on a debounced fire, else
            None. With ``return_debug=True`` a dict is returned instead
            (its ``"emitted_event"`` key holds the event or None).

        Raises:
            ValueError: If the frame's shape is wrong or it contains
                NaN/Inf values.
        """
        frame_arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame_arr.shape != (self.config.num_features,):
            raise ValueError(
                f"frame must be ({self.config.num_features},), got shape "
                f"{frame_arr.shape} (was {np.asarray(frame).shape})"
            )
        if not np.isfinite(frame_arr).all():
            raise ValueError(
                "frame contains NaN/Inf values — refusing to feed the model"
            )

        self.frame_idx += 1
        if timestamp_s is None:
            timestamp_s = self.frame_idx / self.config.fps
        self._ring[self.frames_seen % self.config.window_size] = frame_arr
        self.frames_seen += 1

        if self.frames_seen < self.config.window_size:
            if return_debug:
                return self._debug_dict(timestamp_s, emitted=None)
            return None

        # inference_stride: run ONNX every N frames once primed.
        primed = self.frames_seen - self.config.window_size
        if primed % self.config.inference_stride != 0:
            if return_debug:
                return self._debug_dict(timestamp_s, emitted=None)
            return None

        emitted = self._infer_and_update(timestamp_s)
        if return_debug:
            return self._debug_dict(timestamp_s, emitted=emitted)
        return emitted

    def process_raw_frame(
        self,
        left_hand_xy,
        right_hand_xy,
        left_present: bool = True,
        right_present: bool = True,
        left_imu=None,
        right_imu=None,
        semg=None,
        semg_channels: int = DEFAULT_SEMG_CHANNELS,
        timestamp_s: float | None = None,
        return_debug: bool = False,
    ) -> SpotEvent | dict | None:
        """Build one (104,) frame from raw modal inputs and spot it.

        Routes through ``features.build_frame_feature`` (wrist-centered +
        hand-scale-normalized pose, 12 IMU dims) and overlays an optional
        8-channel sEMG envelope onto columns ``[96:104]``, matching the
        exact layout ``dataset.clip_to_frame_matrix`` produces.
        """
        frame = build_frame_feature(
            left_hand_xy=left_hand_xy,
            right_hand_xy=right_hand_xy,
            left_present=left_present,
            right_present=right_present,
            left_imu=left_imu,
            right_imu=right_imu,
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
        return self.process_frame(
            frame, timestamp_s=timestamp_s, return_debug=return_debug
        )

    # -- internals ------------------------------------------------------

    def _debug_dict(self, timestamp_s: float, emitted: SpotEvent | None) -> dict:
        primed = self.frames_seen >= self.config.window_size
        return _make_debug(
            frame_idx=self.frame_idx,
            timestamp_s=timestamp_s,
            gloss=self._last_gloss if primed else "—",
            label_id=self._last_label if primed else -1,
            conf=self._last_conf if primed else 0.0,
            streak_gloss=self.streak_gloss,
            streak_count=self.streak_count,
            letter_streak_gloss=self.letter_streak_gloss,
            letter_streak_count=self.letter_streak_count,
            cooldown_remaining=self.cooldown_remaining,
            latched_gloss=self.latched_gloss,
            emitted=emitted,
        )

    def _chronological_window(self) -> np.ndarray:
        """Copy the ring's last `window_size` frames in temporal order."""
        pos = self.frames_seen % self.config.window_size
        if pos == 0:
            self._inference_buf[0] = self._ring
        else:
            self._inference_buf[0] = np.concatenate(
                [self._ring[pos:], self._ring[:pos]], axis=0
            )
        return self._inference_buf

    def _infer_and_update(self, timestamp_s: float) -> SpotEvent | None:
        cfg = self.config
        window = self._chronological_window()

        t0 = time.perf_counter()
        logits = self.session.run(
            [self.output_name], {self.input_name: window}
        )[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._total_wall += dt_ms / 1000.0
        self.elapsed_s = self._total_wall
        self.inference_calls += 1
        self.latency_records_ms.append(dt_ms)
        if len(self.latency_records_ms) > 100_000:  # bounded bookkeeping
            self.latency_records_ms = self.latency_records_ms[50_000:]

        probs = _np_softmax(np.asarray(logits, dtype=np.float32)[0])
        if not np.isfinite(probs).all():
            raise RuntimeError("model produced non-finite probabilities")
        self._last_label = int(np.argmax(probs))
        self._last_conf = float(probs[self._last_label])
        self._last_gloss = self.id_to_label.get(
            self._last_label, str(self._last_label)
        )
        gloss, conf = self._last_gloss, self._last_conf

        # 1) Cooldown countdown (before the fire check). Shared by both
        #    the whole-word and letter paths.
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        # 2) Re-arm latch: cleared when back to IDLE or low confidence.
        #    Applies to the whole-word re-arm latch; the letter path also
        #    needs a clear latch so a spell session right after a held
        #    whole-word sign is never blocked by the leftover latch.
        if gloss == "IDLE" or conf < cfg.rearm_conf_threshold:
            self.latched_gloss = None

        # 3) Non-sign / low-confidence frame resets both streaks.
        if gloss == "IDLE" or conf < cfg.conf_threshold:
            self.streak_gloss = None
            self.streak_count = 0
            self.letter_streak_gloss = None
            self.letter_streak_count = 0
            return None

        # 4) Fingerspelling path: single-letter tokens use a shorter
        #    cooldown and ignore the re-arm latch, so identical
        #    consecutive letters (e.g. "L" -> "L" in "HELLO") re-emit
        #    once letter_cooldown_frames elapse with no IDLE required.
        if self._last_label in self._letter_label_ids:
            # A separate letter streak, keyed to the letter gloss.
            if gloss == self.letter_streak_gloss:
                self.letter_streak_count += 1
            else:
                self.letter_streak_gloss = gloss
                self.letter_streak_count = 1
            # Leave the whole-word streak untouched so the next whole-word
            # sign starts from a clean slate after a spell session.
            if self.streak_gloss is not None:
                self.streak_gloss = None
                self.streak_count = 0
            # A latched whole-word sign must never block a letter fire.
            if self.latched_gloss is not None:
                self.latched_gloss = None

            if (
                self.letter_streak_count >= cfg.min_streak
                and self.cooldown_remaining == 0
            ):
                self.cooldown_remaining = cfg.letter_cooldown_frames
                # Reset the letter streak so the cooldown window drives the
                # gap between identical consecutive letters (no IDLE needed).
                self.letter_streak_gloss = None
                self.letter_streak_count = 0
                event = SpotEvent(
                    gloss=gloss,
                    label_id=self._last_label,
                    conf=conf,
                    frame_idx=self.frame_idx,
                    timestamp_s=timestamp_s,
                    latency_ms=dt_ms,
                )
                self.events.append(event)
                return event
            return None

        # 5) Whole-word path (non-letter signs): strength/cooldown/re-arm
        #    latch semantics, unchanged from the classic behavior.
        self.letter_streak_gloss = None
        self.letter_streak_count = 0
        if gloss == self.streak_gloss:
            self.streak_count += 1
        else:
            self.streak_gloss = gloss
            self.streak_count = 1

        # Fire iff streak primed, cooldown clear, and not latched.
        if (
            self.streak_count >= cfg.min_streak
            and self.cooldown_remaining == 0
            and (not cfg.rearm_on_idle or gloss != self.latched_gloss)
        ):
            self.cooldown_remaining = cfg.cooldown_frames
            self.latched_gloss = gloss
            event = SpotEvent(
                gloss=gloss,
                label_id=self._last_label,
                conf=conf,
                frame_idx=self.frame_idx,
                timestamp_s=timestamp_s,
                latency_ms=dt_ms,
            )
            self.events.append(event)
            return event
        return None

    # -- reporting ------------------------------------------------------

    def latency_stats_ms(self) -> dict:
        """mean / p95 / max inference latency over recorded calls."""
        lat = self.latency_records_ms
        if not lat:
            return {"mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "n": 0}
        arr = np.asarray(lat, dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()),
            "n": int(arr.size),
        }

    def summary(self) -> dict:
        """Measured engine statistics (frames, latency, effective FPS)."""
        stats = self.latency_stats_ms()
        elapsed = self.elapsed_s
        return {
            "frames_processed": int(self.frames_seen),
            "inference_calls": int(self.inference_calls),
            "elapsed_s": float(elapsed),
            "effective_fps": float(self.frames_seen / elapsed) if elapsed > 0 else float("inf"),
            "latency": stats,
            "active_providers": list(self.active_providers),
            "emitted_events": [e.gloss for e in self.events],
        }


# ---------------------------------------------------------------------------
# CLI replay runner
# ---------------------------------------------------------------------------


def _frame_stream_from_npz(path: Path) -> np.ndarray:
    """(T, 104) float32 frame matrix from a recorded take npz."""
    with np.load(path, allow_pickle=False) as loader:
        if "features" in loader.files:
            arr = np.asarray(loader["features"], dtype=np.float32)
        else:
            raise ValueError(
                f"{path} has no 'features' key (keys: {sorted(loader.files)})"
            )
    if arr.ndim != 2 or arr.shape[1] != 104:
        raise ValueError(
            f"replay npz must hold (T, 104) features, got {arr.shape}"
        )
    return arr


def _frame_stream_from_manifest(path: Path) -> np.ndarray:
    """Concatenated (T, 104) frame matrix from a session manifest."""
    clips = load_manifest_clips(path)
    if not clips:
        raise ValueError(f"manifest {path} contains no clips")
    parts = [clip_to_frame_matrix(clip) for clip in clips]
    return np.concatenate(parts, axis=0).astype(np.float32)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay recorded sessions frame-by-frame through the "
                    "LiveSpotter streaming engine."
    )
    parser.add_argument("--onnx-path", type=Path,
                        default=Path(__file__).resolve().parent / "model_a.onnx")
    parser.add_argument("--labels-path", type=Path,
                        default=Path(__file__).resolve().parent / "labels.json")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay-npz", type=Path, default=None,
                     help="Recorded take npz with (T, 104) 'features'.")
    src.add_argument("--replay-manifest", type=Path, default=None,
                     help="Session manifest.json (clips replayed back to "
                          "back, frame by frame).")
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--min-streak", type=int, default=4)
    parser.add_argument("--cooldown-frames", type=int, default=15)
    parser.add_argument("--letter-cooldown-frames", type=int, default=7)
    parser.add_argument("--rearm-conf-threshold", type=float, default=0.45)
    parser.add_argument("--inference-stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--no-rearm-on-idle", action="store_false",
                        dest="rearm_on_idle", default=True,
                        help="Disable duplicate suppression for a held sign; "
                             "repeat emissions may fire during a long hold.")
    parser.add_argument("--limit-frames", type=int, default=None,
                        help="Replay at most N frames (smoke tests).")
    return parser


def main(argv=None) -> dict:
    args = build_arg_parser().parse_args(argv)

    config = SpotterConfig(
        fps=args.fps,
        conf_threshold=args.conf_threshold,
        min_streak=args.min_streak,
        cooldown_frames=args.cooldown_frames,
        letter_cooldown_frames=args.letter_cooldown_frames,
        rearm_on_idle=args.rearm_on_idle,
        rearm_conf_threshold=args.rearm_conf_threshold,
        inference_stride=args.inference_stride,
    )
    spotter = LiveSpotter(
        onnx_path=args.onnx_path,
        labels_path=args.labels_path,
        config=config,
    )
    print(f"[engine    ] providers={spotter.active_providers}  "
          f"input={spotter.input_name!r} output={spotter.output_name!r}")

    if args.replay_manifest:
        frames = _frame_stream_from_manifest(args.replay_manifest)
        source = str(args.replay_manifest)
    else:
        frames = _frame_stream_from_npz(args.replay_npz)
        source = str(args.replay_npz)
    if args.limit_frames is not None:
        frames = frames[: args.limit_frames]
    print(f"[replay    ] {frames.shape[0]} frames @ {config.fps} fps "
          f"from {source}")

    t_start = time.perf_counter()
    for i, frame in enumerate(frames):
        event = spotter.process_frame(frame, timestamp_s=i / config.fps)
        if isinstance(event, SpotEvent):
            print(
                f"[event     ] frame={event.frame_idx:4d} "
                f"t={event.timestamp_s:6.2f}s {event.gloss:<10s} "
                f"conf={event.conf:.3f} infer={event.latency_ms:6.2f}ms"
            )
    wall = time.perf_counter() - t_start
    summary = spotter.summary()
    summary["wall_s"] = wall
    stats = summary["latency"]
    fps_stream = frames.shape[0] / wall if wall > 0 else 0.0
    print("-" * 70)
    print(f"[summary   ] frames={summary['frames_processed']} "
          f"infer_calls={summary['inference_calls']} "
          f"efficient_fps={fps_stream:.1f} (stream wall {wall:.2f}s)")
    print(f"[summary   ] latency mean={stats['mean_ms']:.3f}ms "
          f"p95={stats['p95_ms']:.3f}ms max={stats['max_ms']:.3f}ms "
          f"({stats['n']} calls)  ['< 33 ms' target: "
          f"{'PASS' if stats['max_ms'] < 33.0 else 'FAIL'}]")
    print(f"[summary   ] emitted glosses: {summary['emitted_events']}")
    return summary


if __name__ == "__main__":
    main()
