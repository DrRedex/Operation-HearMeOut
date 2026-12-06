"""Stage B6 (Model B): rolling ASR/dialogue context buffer + live speech bridge.

:class:`ASRContextBuffer` is the conversation memory feeding the
Translator SLM. It keeps at most :data:`MAX_CONTEXT_TURNS` (3) turns of
dialogue as validated :class:`~model_b.slm_schema.ContextTurn` entries —
the same object/contract the SLM payload uses — so the orchestrator can
build ``SLMInputPayload(context=...)`` with zero conversion.

Speech front-end (Step 3, Model B)
----------------------------------
The buffer also wires the *live microphone* path — silero-vad (ONNX, CPU,
512-sample chunks @ 16 kHz, < 1 ms per chunk) with **pre-roll** and
**silence hangover** segmentation in front of whisper.cpp:

1. :class:`SileroVadSegmenter` — whole-buffer segmentation: slice the PCM
   into 512-sample chunks, score each chunk with silero (``.onnx`` model
   file supplied at runtime — never downloaded by this module), then run
   the pre-roll/hangover boundary state machine (:func:`probs_to_segments`)
   to get ``(start_s, end_s)`` speech segments.
2. :class:`SpeechStreamSegmenter` — incremental streaming version for a
   live mic thread: ``feed(audio)`` returns only speech segments that have
   *closed* (trailing silence exceeded the hangover window), and
   ``flush()`` force-closes anything still open at end-of-stream.
3. :class:`WhisperCppRunner` — passes each completed segment to
   ``whisper-cli`` (subprocess CLI; works with any GGML model such as
   ``ggml-tiny.en.bin`` / ``ggml-base.en.bin`` — the ``…-q5_0.bin``
   quantized variants are equally valid — or POSTs the segment WAV to a
   whisper.cpp HTTP ``/inference`` endpoint (see
   :class:`WhisperCppConfig`).
4. :meth:`ASRContextBuffer.process_speech_stream` / ``feed_audio`` /
   ``flush_audio`` glue segmentation -> transcription -> rolling
   3-turn partner context.

Every heavy dependency is optional and injectable, so headless/CI modes
keep working with zero models, microphones, or binaries:

- ``vad_fn(audio, sample_rate) -> bool`` — voice-activity gate; the
  default accepts any non-empty audio (clean headless operation),
- ``transcribe_fn(audio, sample_rate) -> str | None`` — any callable ASR
  backend (mock, cloud SDK, whisper.cpp wrapper, …),
- ``chunk_vad_fn(audio_chunk, sample_rate) -> float`` — per-512-sample-chunk
  speech probability (injected; defaults to silero ONNX or a
  dependency-free RMS fallback),
- ``segment_fn(audio, sample_rate) -> list[SpeechSegment]`` — whole-buffer
  segmenter hook for deterministic headless tests.

Run the headless smoke check (no mic, no ONNX weights, no whisper.cpp
binary, no temp files — pure stdlib + NumPy-free) from the repo root::

    python -m model_b.asr_context --smoke
"""

from __future__ import annotations

import argparse
import logging
import math
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from model_b.slm_schema import MAX_CONTEXT_TURNS, ContextTurn

_log = logging.getLogger(__name__)

#: Standard Whisper sample rate.
DEFAULT_SAMPLE_RATE: int = 16000

#: silero-vad processes fixed 512-sample chunks (10 ms at 16 kHz).
SILERO_CHUNK_SAMPLES: int = 512

#: Per-chunk speech probability at or above this counts as voiced.
DEFAULT_VAD_THRESHOLD: float = 0.5

#: Samples kept before speech onset so the transcriber does not clip
#: the first syllable.
DEFAULT_PRE_ROLL_MS: int = 250

#: Silence needed after the last voiced chunk before a segment closes.
DEFAULT_HANGOVER_MS: int = 300

#: Segments shorter than this are treated as noise blips and dropped.
DEFAULT_MIN_SPEECH_MS: int = 250

#: Safety cap on one continuous segment (the streaming buffer also uses
#: this to bound its retention window).
DEFAULT_MAX_SEGMENT_S: float = 30.0

#: RMS gate for the dependency-free ``energy_chunk_vad`` fallback.
DEFAULT_ENERGY_VAD_THRESHOLD: float = 150.0

#: ``(audio, sample_rate) -> bool`` voice-activity detector signature.
VadFn = Callable[[Any, int], bool]
#: ``(audio, sample_rate) -> str | None`` speech-to-text signature.
TranscribeFn = Callable[[Any, int], str | None]
#: ``(audio_chunk, sample_rate) -> float`` single-chunk speech probability
#: (``0.0`` silence .. ``1.0`` speech) — the injectable silero hook.
ChunkVadFn = Callable[[Any, int], float]
#: ``(audio, sample_rate) -> list[SpeechSegment]`` whole-buffer segmenter.
SegmentFn = Callable[[Any, int], list["SpeechSegment"]]


def default_vad(audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bool:
    """Default VAD: non-empty audio counts as speech.

    Headless-friendly: any plausible signal buffer (bytes, bytearray,
    memoryview, or a non-empty sequence of int samples) passes the gate.
    """
    if audio is None:
        return False
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return len(audio) > 0
    try:
        return len(audio) > 0  # type: ignore[arg-type]
    except TypeError:
        return False


def energy_vad(
    audio: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    threshold: float = 150.0,
) -> bool:
    """RMS-based VAD for int16 samples (bytes or iterables of ints).

    Computes the root-mean-square of the PCM samples and passes when it
    clears ``threshold`` — a cheap, dependency-free voice gate that still
    rejects digital silence.
    """
    samples = _samples_of(audio)
    if not samples:
        return False
    return _rms(samples) >= threshold


def normalize_text(text: str) -> str:
    """Collapse whitespace, strip; return ``''`` for blank input."""
    return " ".join(str(text).split())


# -- int16 PCM helpers --------------------------------------------------------


def _samples_of(audio: Any) -> list[int]:
    """Coerce bytes/bytearray/memoryview/iterable to ``list[int]`` int16.

    Trailing odd bytes (invalid int16 framing) are dropped silently so a
    mis-sized mic block can never raise mid-stream.
    """
    if audio is None:
        return []
    if isinstance(audio, (bytes, bytearray, memoryview)):
        mv = memoryview(audio)
        n = mv.nbytes
        if n % 2:
            mv = mv[: n - 1]
        try:
            return [int(s) for s in mv.cast("h")]
        except (TypeError, ValueError):
            return []
    try:
        return [int(s) for s in audio]
    except (TypeError, ValueError):
        return []


def _int16_bytes(samples: list[int]) -> bytes:
    """Little-endian int16 LE PCM bytes with values clamped to int16."""
    return b"".join(
        max(-32768, min(32767, int(s))).to_bytes(2, "little", signed=True)
        for s in samples
    )


def _rms(samples: list[int]) -> float:
    if not samples:
        return 0.0
    total = 0
    for s in samples:
        total += s * s
    return (total / len(samples)) ** 0.5


def _slice_samples(
    samples: list[int],
    start_s: float,
    end_s: float,
    sample_rate: int,
) -> bytes:
    """Slice int16 ``samples`` by segment seconds into PCM bytes."""
    sr = int(sample_rate)
    a = max(0, min(len(samples), round(start_s * sr)))
    b = max(a, min(len(samples), round(end_s * sr)))
    if b <= a:
        return b""
    return _int16_bytes(samples[a:b])


def _slice_audio(
    audio: Any,
    start_s: float,
    end_s: float,
    sample_rate: int,
) -> bytes:
    """Slice any audio buffer by segment seconds into PCM bytes."""
    return _slice_samples(_samples_of(audio), start_s, end_s, sample_rate)


# -- chunk-level VAD ----------------------------------------------------------


def _energy_chunk_prob(samples: list[int], *, threshold: float) -> float:
    """Map one chunk's RMS to a pseudo speech probability in ``[0, 1]``."""
    if not samples:
        return 0.0
    return min(1.0, _rms(samples) / threshold) if threshold > 0 else 0.0


def _energy_chunk_vad_fn(
    chunk: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    threshold: float = DEFAULT_ENERGY_VAD_THRESHOLD,
) -> float:
    """Standalone :data:`ChunkVadFn` built on :func:`energy_chunk_vad`."""
    return _energy_chunk_prob(_samples_of(chunk), threshold=threshold)


def energy_chunk_vad(
    audio: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    threshold: float = DEFAULT_ENERGY_VAD_THRESHOLD,
    chunk_samples: int = SILERO_CHUNK_SAMPLES,
) -> list[float]:
    """Dependency-free per-chunk VAD: RMS mapped to a ``[0, 1]`` probability.

    Slices ``audio`` into ``chunk_samples``-wide windows (512 by default)
    and returns one speech probability per chunk, ``min(1.0, rms /
    threshold)`` — digital silence scores ``0.0``, a strong signal ``1.0``.
    No model weights, no mic, no NumPy: the deterministic stand-in for
    silero in headless tests and demos.
    """
    samples = _samples_of(audio)
    if not samples:
        return []
    out: list[float] = []
    for i in range(0, len(samples), chunk_samples):
        out.append(
            _energy_chunk_prob(samples[i : i + chunk_samples], threshold=threshold)
        )
    return out


# -- segmentation state machine -----------------------------------------------


def probs_to_segments(
    probs: list[float],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    chunk_samples: int = SILERO_CHUNK_SAMPLES,
    threshold: float = DEFAULT_VAD_THRESHOLD,
    pre_roll_s: float = DEFAULT_PRE_ROLL_MS / 1000.0,
    hangover_s: float = DEFAULT_HANGOVER_MS / 1000.0,
    min_speech_s: float = DEFAULT_MIN_SPEECH_MS / 1000.0,
    max_segment_s: float | None = DEFAULT_MAX_SEGMENT_S,
) -> list[SpeechSegment]:
    """Turn per-chunk speech probabilities into pre-roll/hangover segments.

    Pure, state-free detector on the chunk axis (used by both the
    whole-buffer and the streaming segmenters):

    * a run starts ``pre_roll_s`` before the first voiced chunk (clamped
      to the buffer head / to the previous segment),
    * it stays open while silence is shorter than ``hangover_s`` — brief
      gaps within one utterance never split it,
    * it closes ``pre_roll_s`` past the last voiced chunk, and segments
      whose *voiced* body is shorter than ``min_speech_s`` are dropped as
      blips (boundary padding never inflates the acceptance gate),
    * segments longer than ``max_segment_s`` are split into fixed-length
      pieces (set ``None`` to disable).

    Returns boundary-only :class:`SpeechSegment` entries — ``start_s`` /
    ``end_s`` in seconds relative to ``probs[0]``, ``audio`` is ``None``.
    """
    n = len(probs)
    if n == 0:
        return []
    chunk_dur_s = chunk_samples / float(sample_rate)
    pre = math.ceil(pre_roll_s / chunk_dur_s) if pre_roll_s > 0.0 else 0
    hang = math.ceil(hangover_s / chunk_dur_s) if hangover_s > 0.0 else 0
    if hang < 1 and hangover_s > 0.0:
        hang = 1
    minspeech = max(0.0, float(min_speech_s))

    speech = [p >= threshold for p in probs]
    spans: list[tuple[int, int]] = []  # (start_chunk, end_chunk) half-open
    start_chunk = 0
    voiced_start = -1
    has_open = False
    last_speech = -1
    silence = 0
    last_end = 0  # prevent emitted segments from overlapping
    for i, sp in enumerate(speech):
        if sp:
            silence = 0
            if not has_open:
                start_chunk = max(last_end, i - pre)
                voiced_start = i
                has_open = True
            last_speech = i
        else:
            if not has_open:
                continue
            silence += 1
            if silence >= hang:
                end = min(n, last_speech + 1 + pre)
                voiced_dur = (last_speech + 1 - voiced_start) * chunk_dur_s
                if voiced_dur >= minspeech:
                    spans.append((start_chunk, end))
                last_end = end
                has_open = False
                silence = 0
    if has_open:
        end = min(n, last_speech + 1 + pre)
        voiced_dur = (last_speech + 1 - voiced_start) * chunk_dur_s
        if voiced_dur >= minspeech:
            spans.append((start_chunk, end))

    segments: list[SpeechSegment] = []
    for s, e in spans:
        start_s = (s * chunk_samples) / float(sample_rate)
        end_s = (e * chunk_samples) / float(sample_rate)
        if max_segment_s is not None and max_segment_s > 0.0 and end_s - start_s > max_segment_s:
            t = start_s
            while t < end_s - 1e-9:
                piece_end = min(end_s, t + max_segment_s)
                if piece_end - t >= minspeech:
                    segments.append(SpeechSegment(start_s=t, end_s=piece_end))
                t = piece_end
        else:
            if end_s - start_s >= minspeech:
                segments.append(SpeechSegment(start_s=start_s, end_s=end_s))
    return segments


# -- configs / data records ---------------------------------------------------


@dataclass(frozen=True)
class WhisperCppConfig:
    """Configuration for a whisper.cpp runner (CLI or :class:`server`).

    CLI mode runs ``whisper-cli`` with the standard settings::

        whisper-cli -m <model> -f in.wav -otxt --output-file out.txt

    and works with any GGML checkpoint — e.g. ``ggml-tiny.en.bin`` or
    ``ggml-base.en.bin`` (quantized ``…-q5_0.bin`` variants also work)
    placed on the device (this module never downloads weights).  Pass
    extra flags via ``cli_args``
    (``("--language", "en", "--threads", "4")``).
    """

    #: ``whisper-cli``/``whisper-cpp`` binary path (CLI mode).
    binary: str | None = None
    #: GGML whisper model file (CLI mode).
    model: str | None = None
    #: Base URL of a whisper.cpp HTTP server (``http://host:port``).
    server_url: str | None = None
    #: Request/process timeout seconds.
    timeout: float = 30.0
    #: Extra ``whisper-cli`` flags appended after the standard arguments.
    cli_args: tuple[str, ...] = ()


class WhisperCppRunner:
    """Standalone whisper.cpp runner: subprocess CLI or HTTP inference.

    ``run(audio, sample_rate)`` writes a temp WAV (stdlib ``wave``) and
    either invokes ``whisper-cli -m <model> -f <wav> -otxt`` or POSTs the
    WAV to ``<server_url>/inference``. Returns the transcribed text or
    ``None`` when not configured/failed.
    """

    def __init__(self, config: WhisperCppConfig) -> None:
        if config.binary and not Path(config.binary).is_file():
            raise ValueError(f"whisper binary not found: {config.binary}")
        if config.server_url and config.binary:
            raise ValueError("configure either server_url or binary, not both")
        self.config = config

    def run(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> str | None:
        if not audio:
            return None
        if self.config.server_url:
            return self._http(audio, sample_rate)
        if self.config.binary and self.config.model:
            return self._cli(audio, sample_rate)
        return None

    def _write_wav(self, audio: Any, sample_rate: int, path: Path) -> None:
        if isinstance(audio, (bytes, bytearray, memoryview)):
            samples = memoryview(audio).cast("h")
            frames = b"".join(
                int(s).to_bytes(2, "little", signed=True) for s in samples
            )
        else:
            frames = _int16_bytes(_samples_of(audio))
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate))
            wav.writeframes(frames)

    def _cli(self, audio: Any, sample_rate: int) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "in.wav"
            out_path = Path(tmp) / "out.txt"
            self._write_wav(audio, sample_rate, wav_path)
            cmd = [
                self.config.binary,
                "-m",
                self.config.model,
                "-f",
                str(wav_path),
                "-otxt",
                "--output-file",
                str(out_path),
            ]
            cmd.extend(str(a) for a in self.config.cli_args)
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=self.config.timeout,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            if proc.returncode != 0 or not out_path.is_file():
                return None
            text = out_path.read_text(encoding="utf-8", errors="replace").strip()
            return text or None

    def _http(self, audio: Any, sample_rate: int) -> str | None:
        boundary = "----b6whisperboundary"
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "in.wav"
            self._write_wav(audio, sample_rate, wav_path)
            body = bytearray()
            body += (
                f"--{boundary}\r\n"
                "Content-Disposition: form-data; name=\"file\"; "
                "filename=\"in.wav\"\r\n"
                "Content-Type: audio/wav\r\n\r\n"
            ).encode()
            body += wav_path.read_bytes()
            body += f"\r\n--{boundary}--\r\n".encode()
            url = self.config.server_url
            if url is None:
                return None
            req = urllib.request.Request(
                url.rstrip("/") + "/inference",
                data=bytes(body),
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}"
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                    payload = resp.read()
            except OSError:
                return None
        import json

        try:
            data = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError:
            return None
        text = (data.get("text") or "").strip()
        return text or None


@dataclass(frozen=True)
class SileroVadConfig:
    """Pre-roll/hangover segmentation tuning (millisecond parameters)."""

    #: Voiced-chunk gate for the silero speech probability.
    threshold: float = DEFAULT_VAD_THRESHOLD
    #: Samples kept before speech onset so the transcriber never clips.
    pre_roll_ms: int = DEFAULT_PRE_ROLL_MS
    #: Silence needed after the last voiced chunk before a segment closes.
    hangover_ms: int = DEFAULT_HANGOVER_MS
    #: Segments shorter than this are dropped as noise blips.
    min_speech_ms: int = DEFAULT_MIN_SPEECH_MS
    #: Longest continuous segment; ``None`` disables splitting.
    max_segment_s: float | None = DEFAULT_MAX_SEGMENT_S
    #: Chunk width fed to the VAD (silero uses 512).
    chunk_samples: int = SILERO_CHUNK_SAMPLES
    #: Nominal sample rate of the microphone stream.
    sample_rate: int = DEFAULT_SAMPLE_RATE

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(
                f"threshold must be in (0, 1], got {self.threshold}"
            )
        if self.pre_roll_ms < 0 or self.hangover_ms < 0 or self.min_speech_ms < 0:
            raise ValueError("pre_roll_ms / hangover_ms / min_speech_ms must be >= 0")
        if self.max_segment_s is not None and self.max_segment_s <= 0:
            raise ValueError(
                f"max_segment_s must be > 0 or None, got {self.max_segment_s}"
            )
        if self.chunk_samples < 1:
            raise ValueError(f"chunk_samples must be >= 1, got {self.chunk_samples}")
        if self.sample_rate <= 0:
            raise ValueError(
                f"sample_rate must be > 0, got {self.sample_rate}"
            )


@dataclass(frozen=True)
class SpeechSegment:
    """One detected speech region.

    ``start_s``/``end_s`` are seconds (relative to the analyzed buffer or
    stream), ``audio`` holds the mono int16 PCM slice when the producing
    segmenter materialized it (``None`` for pure boundary detectors).
    """

    start_s: float
    end_s: float
    audio: bytes | None = None


@dataclass(frozen=True)
class CompletedSegment:
    """A speech segment closed by the streaming segmenter.

    Unlike :class:`SpeechSegment`, the audio is always materialized —
    the whole point of streaming is to hand exactly these bytes to the
    transcriber while the mic keeps running.
    """

    start_s: float
    end_s: float
    audio: bytes


# -- silero-vad ONNX backend --------------------------------------------------


class _OnnxSileroVad:
    """Stateful silero-vad ONNX session scoring one 512-sample chunk.

    CPU-only by design (< 1 ms/chunk on the Jetson-class targets); the
    stateful GRU state is carried across chunks and reset by :meth:`reset`
    for a fresh pass. Handles both the official ``[0, 1]`` probability
    exports and logit-style exports by pushing raw values through a
    sigmoid when they fall outside the unit interval.
    """

    def __init__(self, model_path: Path, *, sample_rate: int) -> None:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]

        self._session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self._sample_rate = int(sample_rate)
        self._state: Any = _silero_zero_state(self._session)
        self._input_meta = [
            (
                inp.name,
                tuple(
                    int(d) for d in (inp.shape or ()) if isinstance(d, int) and d > 0
                ),
            )
            for inp in self._session.get_inputs()
        ]

    def reset(self) -> None:
        """Zero the GRU state (start of a fresh segmentation pass)."""
        self._state[...] = 0.0

    def __call__(self, chunk: Any, sample_rate: int) -> float:
        import numpy as np  # pyright: ignore[reportMissingImports]

        samples = _samples_of(chunk)
        arr = np.asarray(samples, dtype=np.float32) / 32768.0
        if arr.size < SILERO_CHUNK_SAMPLES:  # pad a partial final chunk
            arr = np.pad(arr, (0, SILERO_CHUNK_SAMPLES - arr.size))
        arr = arr[:SILERO_CHUNK_SAMPLES].reshape(1, 1, SILERO_CHUNK_SAMPLES)
        feeds: dict[str, Any] = {}
        for name, shape in self._input_meta:
            lower = name.lower()
            if "sr" in lower and "state" not in lower:
                feeds[name] = np.array(self._sample_rate, dtype=np.int64)
            elif "state" in lower:
                feeds[name] = self._state
            else:
                feeds[name] = arr
        t0 = time.perf_counter()
        outs = self._session.run(None, feeds)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms >= 1.0:
            _log.debug(
                "silero chunk took %.2f ms (>= 1 ms target)", elapsed_ms
            )
        prob = float(np.asarray(outs[0]).reshape(-1)[0])
        if not 0.0 <= prob <= 1.0:  # logit-style export
            prob = 1.0 / (1.0 + math.exp(-prob))
        prob = min(1.0, max(0.0, prob))
        if len(outs) > 1:
            new_state = np.asarray(outs[1])
            try:
                if new_state.shape != self._state.shape:
                    new_state = new_state.reshape(self._state.shape)
                self._state = new_state
            except (TypeError, ValueError):
                pass
        return prob


def _silero_zero_state(session: Any) -> Any:
    """Build the initial ``(h, c)`` GRU state for the silero ONNX graph."""
    import numpy as np  # pyright: ignore[reportMissingImports]

    default = (2, 1, 128)
    for inp in session.get_inputs():
        if "state" in inp.name.lower():
            dims = [int(d) for d in (inp.shape or ()) if isinstance(d, int) and d > 0]
            if len(dims) >= 2:
                return np.zeros(tuple(dims), dtype=np.float32)
    return np.zeros(default, dtype=np.float32)


# -- segmenters ---------------------------------------------------------------


class SileroVadSegmenter:
    """Whole-buffer VAD segmentation with pre-roll/hangover boundaries.

    Chooses a per-chunk scorer, first match wins:

    * ``chunk_vad_fn`` — injected (deterministic headless tests),
    * ``model_path`` — silero-vad ``.onnx`` on the CPU provider (< 1 ms
      per 512-sample chunk @ 16 kHz),
    * neither — the dependency-free RMS fallback (:data:`ChunkVadFn` over
      :func:`energy_chunk_vad`) so smoke/demos run without any weights.

    :meth:`segment` returns one :class:`SpeechSegment` per detected
    utterance with the int16 PCM slice attached; ``start_s``/``end_s`` are
    relative to the analyzed buffer.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        chunk_vad_fn: ChunkVadFn | None = None,
        config: SileroVadConfig | None = None,
    ) -> None:
        self.config = config or SileroVadConfig()
        self.model_path = Path(model_path) if model_path is not None else None
        self._onnx: _OnnxSileroVad | None = None
        self._injected = chunk_vad_fn is not None
        if model_path is not None:
            self._onnx = _OnnxSileroVad(Path(model_path), sample_rate=self.config.sample_rate)
            self._chunk_vad: ChunkVadFn = self._onnx
        elif chunk_vad_fn is not None:
            self._chunk_vad = chunk_vad_fn
        else:
            self._chunk_vad = _energy_chunk_vad_fn

    @property
    def backend(self) -> str:
        """``"onnx"``, ``"injected"`` or ``"energy"``."""
        if self._onnx is not None:
            return "onnx"
        return "injected" if self._injected else "energy"

    @property
    def available(self) -> bool:
        """Always ``True`` — the energy fallback needs no weights."""
        return True

    def reset(self) -> None:
        """Reset the silero GRU state to silence."""
        if self._onnx is not None:
            self._onnx.reset()

    def segment(
        self,
        audio: Any,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> list[SpeechSegment]:
        """Detect speech boundaries in one audio capture.

        Raises:
            ValueError: When ``sample_rate`` differs from the configured
                stream rate (silero is a fixed-rate 16 kHz model).
        """
        sr = int(sample_rate)
        if sr != self.config.sample_rate:
            raise ValueError(
                f"segmenter is pinned to {self.config.sample_rate} Hz, "
                f"got {sr} Hz"
            )
        if self._onnx is not None:
            self._onnx.reset()  # independent pass per segment() call
        samples = _samples_of(audio)
        if not samples:
            return []
        probs: list[float] = []
        for i in range(0, len(samples), self.config.chunk_samples):
            chunk = samples[i : i + self.config.chunk_samples]
            probs.append(float(self._chunk_vad(chunk, sr)))
        boundaries = probs_to_segments(
            probs,
            sample_rate=sr,
            chunk_samples=self.config.chunk_samples,
            threshold=self.config.threshold,
            pre_roll_s=self.config.pre_roll_ms / 1000.0,
            hangover_s=self.config.hangover_ms / 1000.0,
            min_speech_s=self.config.min_speech_ms / 1000.0,
            max_segment_s=self.config.max_segment_s,
        )
        return [
            SpeechSegment(
                start_s=b.start_s,
                end_s=b.end_s,
                audio=_slice_samples(samples, b.start_s, b.end_s, sr),
            )
            for b in boundaries
        ]


class SpeechStreamSegmenter:
    """Incremental streaming VAD segmenter for live microphone blocks.

    ``feed(audio)`` appends mono int16 PCM (16 kHz) and returns **only
    segments that have closed** — trailing silence longer than the
    hangover window — so a slow whisper.cpp transcription never sees data
    that could still grow. ``flush()`` force-closes anything still open at
    end-of-stream. ``start_s``/``end_s`` are seconds relative to the start
    of the first ``feed``; the GRU state (when silero is used) stays
    continuous across feeds and across retentions.

    Retention is bounded: with the default ``max_segment_s=30`` the oldest
    material is force-closed and dropped, so an endless monologue streams
    out in bounded 30 s pieces instead of leaking memory.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        chunk_vad_fn: ChunkVadFn | None = None,
        config: SileroVadConfig | None = None,
    ) -> None:
        self.config = config or SileroVadConfig()
        self._sample_rate = int(self.config.sample_rate)
        self._chunk_samples = int(self.config.chunk_samples)
        self._onnx: _OnnxSileroVad | None = None
        if chunk_vad_fn is not None:
            self._chunk_vad: ChunkVadFn = chunk_vad_fn
        elif model_path is not None:
            self._onnx = _OnnxSileroVad(
                Path(model_path), sample_rate=self._sample_rate
            )
            self._chunk_vad = self._onnx
        else:
            self._chunk_vad = _energy_chunk_vad_fn

        self._pre_roll_s = self.config.pre_roll_ms / 1000.0
        self._hangover_s = self.config.hangover_ms / 1000.0
        chunk_dur_s = self._chunk_samples / self._sample_rate
        self._hangover_chunks = max(1, math.ceil(self._hangover_s / chunk_dur_s))
        self._pre_roll_chunks = max(0, math.ceil(self._pre_roll_s / chunk_dur_s))
        # Chunks we must keep behind the newest chunk so a closing segment
        # plus its pre-roll is never truncated away prematurely.
        self._lookback = self._hangover_chunks + self._pre_roll_chunks + 1
        max_retained_s = (
            (self.config.max_segment_s or DEFAULT_MAX_SEGMENT_S)
            + self._pre_roll_s
            + self._hangover_s
        )
        self._max_chunks = max(
            self._lookback + 1,
            math.ceil(max_retained_s / chunk_dur_s),
        )
        self.reset()

    @property
    def backend(self) -> str:
        """``"onnx"``, ``"injected"`` or ``"energy"``."""
        if self._onnx is not None:
            return "onnx"
        if self.config is not None and self._chunk_vad is _energy_chunk_vad_fn:
            return "energy"
        return "injected"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def pending_duration_s(self) -> float:
        """Seconds of PCM not yet returned to a caller."""
        return (len(self._pcm) // 2) / self._sample_rate

    def reset(self) -> None:
        """Drop retained audio/probabilities and silence the GRU state."""
        self._pcm = bytearray()
        self._abs_start = 0  # absolute sample index of _pcm[0] (stream-relative)
        self._probs: list[float] = []
        if self._onnx is not None:
            self._onnx.reset()

    def feed(
        self,
        audio: Any,
        sample_rate: int | None = None,
    ) -> list[CompletedSegment]:
        """Append one mic block; return this block's *completed* segments.

        Raises:
            ValueError: When ``sample_rate`` is given and differs from the
                configured stream rate.
        """
        if sample_rate is not None and int(sample_rate) != self._sample_rate:
            raise ValueError(
                f"stream is pinned to {self._sample_rate} Hz, got {sample_rate}"
            )
        sr = self._sample_rate
        samples = _samples_of(audio)
        if not samples:
            return []
        self._pcm += _int16_bytes(samples)

        total = len(self._pcm) // 2
        finished = total // self._chunk_samples  # fully-covered chunks
        new_chunks = finished - len(self._probs)
        if new_chunks <= 0:
            return []
        for j in range(len(self._probs), finished):
            s0 = j * self._chunk_samples
            chunk = [
                int(x) for x in memoryview(self._pcm[s0 * 2 : (s0 + self._chunk_samples) * 2]).cast("h")
            ]
            self._probs.append(float(self._chunk_vad(chunk, sr)))

        n = len(self._probs)
        out: list[CompletedSegment] = []
        if n > self._max_chunks:
            # Retention cap: force-close everything older than `lookback`
            # chunks so the window stays bounded.
            forced = list(self._probs) + [0.0] * self._hangover_chunks
            for seg in self._run_detector(forced):
                seg = self._materialize(seg, sr, total)
                if seg is not None:
                    out.append(seg)
            drop_chunks = max(0, n - self._lookback)
            drop_samples = min(total, drop_chunks * self._chunk_samples)
            if drop_samples > 0:
                del self._pcm[: drop_samples * 2]
                self._abs_start += drop_samples
            if drop_chunks > 0:
                self._probs = self._probs[drop_chunks:]
            return out

        stable_cutoff = max(0, n - self._lookback)
        if stable_cutoff > 0:
            emit: list[SpeechSegment] = []
            for seg in self._run_detector(self._probs):
                end_chunk = math.ceil(seg.end_s * sr / self._chunk_samples)
                if end_chunk <= stable_cutoff:
                    emit.append(seg)
            last_index = -1
            for i, seg in enumerate(emit):
                seg = self._materialize(seg, sr, total)
                if seg is not None:
                    out.append(seg)
                    last_index = i
            if last_index >= 0:
                last = emit[last_index]
                keep_from = max(
                    0,
                    min(total, math.ceil(last.end_s * sr / self._chunk_samples) * self._chunk_samples),
                )
                keep_chunks = keep_from // self._chunk_samples
                if keep_from > 0:
                    del self._pcm[: keep_from * 2]
                    self._abs_start += keep_from
                if keep_chunks > 0:
                    self._probs = self._probs[keep_chunks:]
        return out

    def flush(self) -> list[CompletedSegment]:
        """Force-close any open segment and drain the stream.

        Appends ``hangover`` chunks of zero probability so the detector
        closes an open utterance at its natural ``last speech + pre-roll``
        end; trailing silence or padding beyond the retained buffer is
        clamped away. Resets all retained state afterwards.
        """
        out: list[CompletedSegment] = []
        n = len(self._probs)
        total = len(self._pcm) // 2
        if n > 0 and total > 0:
            forced = list(self._probs) + [0.0] * self._hangover_chunks
            for seg in self._run_detector(forced):
                seg = self._materialize(seg, self._sample_rate, total)
                if seg is not None:
                    out.append(seg)
        self.reset()
        return out

    def _run_detector(self, probs: list[float]) -> list[SpeechSegment]:
        return probs_to_segments(
            probs,
            sample_rate=self._sample_rate,
            chunk_samples=self._chunk_samples,
            threshold=self.config.threshold,
            pre_roll_s=self._pre_roll_s,
            hangover_s=self._hangover_s,
            min_speech_s=self.config.min_speech_ms / 1000.0,
            max_segment_s=None,  # splitting handled by the retention cap
        )

    def _materialize(
        self,
        seg: SpeechSegment,
        sample_rate: int,
        total: int,
    ) -> CompletedSegment | None:
        """Slice one (retention-relative) segment out of the retained PCM."""
        sr = int(sample_rate)
        a = max(0, round(seg.start_s * sr))
        b = min(total, round(seg.end_s * sr))
        if b <= a:
            return None
        return CompletedSegment(
            start_s=(self._abs_start + a) / sr,
            end_s=(self._abs_start + b) / sr,
            audio=bytes(self._pcm[a * 2 : b * 2]),
        )


class ASRContextBuffer:
    """Rolling 3-turn dialogue context with pluggable VAD + ASR.

    Thread-safe: all mutations and snapshots of the turn history are
    guarded by an ``RLock`` so the ASR thread (``transcribe``) can append
    partner turns concurrently with the camera thread consuming
    ``turns()``/``add_turn()`` (e.g. under a systemd-deployed pipeline).

    The Step 3 live-speech path adds three whole-buffer hooks (all
    optional, all headless-safe):

    - ``segmenter`` — a :class:`SileroVadSegmenter` (or anything exposing
      ``segment(audio, sample_rate)``) used by
      :meth:`process_speech_stream`,
    - ``stream_segmenter`` — a :class:`SpeechStreamSegmenter` driven by
      :meth:`feed_audio` / :meth:`flush_audio` on a live mic thread,
    - ``sample_rate`` — the pipeline's nominal mic rate (16 kHz).

    Without them the new methods return ``[]`` and ``transcribe_audio``
    behaves exactly as before, so existing mock/CI wiring is untouched.
    """

    def __init__(
        self,
        *,
        vad_fn: VadFn | None = None,
        transcribe_fn: TranscribeFn | None = None,
        whisper_runner: WhisperCppRunner | None = None,
        segmenter: SileroVadSegmenter | None = None,
        stream_segmenter: SpeechStreamSegmenter | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        if int(sample_rate) <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        self._turns: list[ContextTurn] = []
        self._lock = threading.RLock()
        self._vad_fn = vad_fn or default_vad
        self._transcribe_fn = transcribe_fn
        self.whisper_runner = whisper_runner
        self._segmenter = segmenter
        self._stream_segmenter = stream_segmenter
        self.sample_rate = int(sample_rate)

    # -- context bookkeeping --------------------------------------------------

    def add_turn(
        self,
        speaker: Literal["partner", "user"],
        text: str,
    ) -> ContextTurn | None:
        """Append one normalized turn; evict the oldest past the cap.

        Returns the stored :class:`ContextTurn`, or ``None`` when the
        speaker/text fails the Stage B1 contract (bad speaker, empty
        text) — invalid turns are simply dropped, never stored.
        """
        normalized = normalize_text(text)
        if not normalized:
            return None
        try:
            turn = ContextTurn(speaker=speaker, text=normalized)
        except (TypeError, ValueError):  # pydantic ValidationError subclass
            return None
        with self._lock:
            self._turns.append(turn)
            if len(self._turns) > MAX_CONTEXT_TURNS:
                del self._turns[: len(self._turns) - MAX_CONTEXT_TURNS]
        return turn

    def clear(self) -> None:
        """Drop the whole conversation history."""
        with self._lock:
            self._turns.clear()

    def turns(self) -> list[ContextTurn]:
        """Snapshot of the current context (youngest last), max 3 turns."""
        with self._lock:
            return list(self._turns)

    # -- audio path ------------------------------------------------------------

    def transcribe_audio(
        self,
        audio_bytes_or_samples: Any,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        *,
        vad_fn: VadFn | None = None,
        transcribe_fn: TranscribeFn | None = None,
    ) -> str | None:
        """Run the pluggable VAD + ASR pipeline over one audio capture.

        Returns normalized text or ``None`` (silence, empty transcription,
        or no transcriber configured — headless mode).
        """
        vad = vad_fn or self._vad_fn
        if not vad(audio_bytes_or_samples, sample_rate):
            return None
        return self.transcribe_segment(
            audio_bytes_or_samples,
            sample_rate=sample_rate,
            transcribe_fn=transcribe_fn,
        )

    def transcribe_segment(
        self,
        audio: Any,
        sample_rate: int | None = None,
        *,
        transcribe_fn: TranscribeFn | None = None,
    ) -> str | None:
        """Transcribe one *known-speech* segment, skipping the VAD gate.

        This is the whisper.cpp ingestion path for completed speech
        segments: ``transcribe_fn`` wins over ``whisper_runner`` exactly
        like :meth:`transcribe_audio`, but no voice-activity gate is
        applied — the segmenter already vetted the audio. Returns
        normalized text or ``None`` (no transcriber / empty result).
        """
        sr = sample_rate or self.sample_rate
        transcribe = self._transcribe_fn if transcribe_fn is None else transcribe_fn
        if transcribe is not None:
            raw = transcribe(audio, sr)
        elif self.whisper_runner is not None:
            raw = self.whisper_runner.run(audio, sr)
        else:
            return None
        if not raw:
            return None
        cleaned = normalize_text(raw)
        return cleaned or None

    def process_speech_stream(
        self,
        audio: Any,
        sample_rate: int | None = None,
        *,
        segment_fn: SegmentFn | None = None,
    ) -> list[ContextTurn]:
        """Segment ``audio``, transcribe each segment, append partner turns.

        Uses ``segment_fn`` when given, otherwise the ``segmenter``
        configured at construction; with neither configured it returns
        ``[]`` (headless no-op). Never raises on the audio side: a failing
        segmenter or transcriber contributes no turns, it never halts the
        pipeline.
        """
        sr = sample_rate or self.sample_rate
        seg_fn: SegmentFn | None = segment_fn
        if seg_fn is None and self._segmenter is not None:
            seg_fn = getattr(self._segmenter, "segment", None)
        if seg_fn is None:
            return []
        try:
            segments = list(seg_fn(audio, sr))
        except Exception:  # noqa: BLE001 - never-halt pipeline boundary
            _log.debug("speech segmentation failed", exc_info=True)
            return []
        turns: list[ContextTurn] = []
        for seg in segments:
            seg_audio = seg.audio
            if seg_audio is None:
                seg_audio = _slice_audio(audio, seg.start_s, seg.end_s, sr)
            if not seg_audio:
                continue
            text = self._safe_transcribe(seg_audio, sr)
            if text:
                turn = self.add_turn("partner", text)
                if turn is not None:
                    turns.append(turn)
        return turns

    def feed_audio(
        self,
        audio: Any,
        sample_rate: int | None = None,
    ) -> list[ContextTurn]:
        """Feed one live mic block into the streaming segmenter.

        Returns the partner turns from segments that *closed* during this
        block (``[]`` when no ``stream_segmenter`` is configured, or when
        nothing finished yet).
        """
        if self._stream_segmenter is None:
            return []
        sr = sample_rate or self.sample_rate
        try:
            segments = self._stream_segmenter.feed(audio, sr)
        except Exception:  # noqa: BLE001 - never-halt pipeline boundary
            _log.debug("stream feed failed", exc_info=True)
            return []
        return self._handle_completed(segments, sr)

    def flush_audio(
        self,
        sample_rate: int | None = None,
    ) -> list[ContextTurn]:
        """Force-close any open utterance; returns the final partner turns.

        No-op (``[]``) when no ``stream_segmenter`` is configured —
        mid-session flushes are only meaningful at end-of-capture.
        """
        if self._stream_segmenter is None:
            return []
        sr = sample_rate or self.sample_rate
        try:
            segments = self._stream_segmenter.flush()
        except Exception:  # noqa: BLE001 - never-halt pipeline boundary
            _log.debug("stream flush failed", exc_info=True)
            return []
        return self._handle_completed(segments, sr)

    def _handle_completed(
        self,
        segments: list[CompletedSegment],
        sample_rate: int,
    ) -> list[ContextTurn]:
        turns: list[ContextTurn] = []
        for seg in segments:
            text = self._safe_transcribe(seg.audio, sample_rate)
            if text:
                turn = self.add_turn("partner", text)
                if turn is not None:
                    turns.append(turn)
        return turns

    def _safe_transcribe(self, audio: Any, sample_rate: int) -> str | None:
        try:
            return self.transcribe_segment(audio, sample_rate=sample_rate)
        except Exception:  # noqa: BLE001 - never-halt pipeline boundary
            _log.debug("transcription failed", exc_info=True)
            return None


__all__ = [
    "DEFAULT_ENERGY_VAD_THRESHOLD",
    "DEFAULT_HANGOVER_MS",
    "DEFAULT_MAX_SEGMENT_S",
    "DEFAULT_MIN_SPEECH_MS",
    "DEFAULT_PRE_ROLL_MS",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_VAD_THRESHOLD",
    "SILERO_CHUNK_SAMPLES",
    "ASRContextBuffer",
    "ChunkVadFn",
    "CompletedSegment",
    "SegmentFn",
    "SileroVadConfig",
    "SileroVadSegmenter",
    "SpeechSegment",
    "SpeechStreamSegmenter",
    "TranscribeFn",
    "VadFn",
    "WhisperCppConfig",
    "WhisperCppRunner",
    "default_vad",
    "energy_chunk_vad",
    "energy_vad",
    "normalize_text",
    "probs_to_segments",
]


# ---------------------------------------------------------------------------
# CLI / headless smoke
# ---------------------------------------------------------------------------


def _run_smoke() -> dict:
    """Headless smoke: layout summary + deterministic segmentation checks.

    Uses only the standard library (plus the existing pydantic dependency
    pulled in by ``slm_schema``) — no microphone, no silero ONNX weights,
    no whisper.cpp binary, no NumPy, and it writes no files. Every
    VAD/chunk/segment/transcriber stage is exercised through injectable
    hooks so behaviour is fully deterministic.
    """

    def check(name: str, cond: object) -> None:
        assert cond, name
        print(f"  PASS {name}")

    sr = DEFAULT_SAMPLE_RATE
    cs = SILERO_CHUNK_SAMPLES
    print("[smoke] import ok: model_b.asr_context")
    print("[layout] silero-vad ONNX: CPU, 512-sample chunks @ 16 kHz")
    print("[layout] pre-roll 250 ms / hangover 300 ms / min speech 250 ms")
    print("[layout] hooks: chunk_vad_fn(chunk, sr) -> prob;")
    print("[layout]        segment_fn(audio, sr) -> [SpeechSegment];")
    print("[layout]        transcribe_fn(audio, sr) -> str | None")

    # -- pure boundary detector (deterministic, no audio needed) --------
    def seg_of(probs: list[float]) -> list[SpeechSegment]:
        return probs_to_segments(
            probs, sample_rate=sr, chunk_samples=cs, threshold=0.5,
            pre_roll_s=0.25, hangover_s=0.30, min_speech_s=0.25,
            max_segment_s=None,
        )

    one = seg_of([0.0] * 40 + [0.95] * 40 + [0.0] * 20)
    check("pure detector: one block -> 1 segment", len(one) == 1)
    s0 = one[0]
    check("pure detector: covers speech + pre-roll",
          s0.start_s <= 40 * cs / sr and 80 * cs / sr <= s0.end_s)

    two = seg_of([0.0] * 10 + [0.95] * 8 + [0.0] * 20 + [0.95] * 8 + [0.0] * 10)
    check("pure detector: gap > hangover -> 2 segments", len(two) == 2)

    three = seg_of([0.95] * 8 + [0.0] * 5 + [0.95] * 8)
    check("pure detector: gap < hangover merges into 1", len(three) == 1)

    blip = seg_of([0.0] * 10 + [0.95] * 3 + [0.0] * 10)
    check("pure detector: blip < min speech dropped", len(blip) == 0)

    # -- dependency-free chunk VAD --------------------------------------
    tone = _int16_bytes([12000] * cs + [0] * cs)
    eprobs = energy_chunk_vad(tone, sr, chunk_samples=cs)
    check("energy_chunk_vad: one prob per chunk", len(eprobs) == 2)
    check("energy_chunk_vad: loud chunk -> 1.0", abs(eprobs[0] - 1.0) < 1e-9)
    check("energy_chunk_vad: silence -> 0.0", eprobs[1] == 0.0)
    check("energy_chunk_vad: empty -> []", energy_chunk_vad(b"") == [])

    # -- whole-buffer segmenter (injected chunk VAD, no ONNX) -----------
    def speech_probe(chunk, sample_rate):
        return 0.99 if 7 in _samples_of(chunk) else 0.01

    wav = _int16_bytes([0] * (cs * 20) + [7] * (cs * 40) + [0] * (cs * 25))
    segr = SileroVadSegmenter(chunk_vad_fn=speech_probe)
    segs = segr.segment(wav, sr)
    check("segmenter: backend is injected", segr.backend == "injected")
    check("segmenter: one segment detected", len(segs) == 1)
    check("segmenter: segment has PCM audio",
          segs[0].audio is not None and len(segs[0].audio) > 0)

    # -- streaming segmenter: emit only after hangover, flush closes ----
    stream = SpeechStreamSegmenter(chunk_vad_fn=speech_probe)
    out1 = stream.feed(_int16_bytes([7] * (cs * 20)), sr)
    out2 = stream.feed(_int16_bytes([7] * (cs * 20)), sr)
    check("stream: no close while speech continues", out1 == [] and out2 == [])
    out3 = stream.feed(_int16_bytes([0] * (cs * 30)), sr)
    check("stream: closes after hangover", len(out3) == 1)
    c = out3[0]
    check("stream: stream-relative start ~0", abs(c.start_s) < 0.1)
    check("stream: end in [0.9, 2.2] s", 0.9 <= c.end_s <= 2.2)
    check("stream: audio slice non-empty", len(c.audio) > 0)
    check("stream: retention window bounded after emit",
          0.0 < stream.pending_duration_s < 1.5)
    check("stream: flush on empty -> []", stream.flush() == [])

    st2 = SpeechStreamSegmenter(chunk_vad_fn=speech_probe)
    st2.feed(_int16_bytes([7] * (cs * 30)), sr)
    flushed = st2.flush()
    check("stream: flush force-closes open utterance", len(flushed) == 1)
    check("stream: flush audio non-empty", len(flushed[0].audio) > 0)
    check("stream: rate mismatch raises",
          _raises_stream_rate(st2, _int16_bytes([0] * cs), 48000))

    # -- buffer glue: segmentation -> whisper/injected transcriber -------
    def asr_fn(audio: Any, rate: int) -> str:
        return "hello from smoke asr" if len(_samples_of(audio)) > 0 else ""

    def seg_fn(audio: Any, rate: int) -> list[SpeechSegment]:
        return [SpeechSegment(start_s=0.0, end_s=0.5,
                              audio=_slice_audio(audio, 0.0, 0.5, rate))]

    buf = ASRContextBuffer(transcribe_fn=asr_fn)
    turns = buf.process_speech_stream(_int16_bytes([1000] * 16000), sr,
                                      segment_fn=seg_fn)
    check("buffer: segment -> partner turn",
          len(turns) == 1 and turns[0].speaker == "partner"
          and turns[0].text == "hello from smoke asr")
    for _ in range(4):
        buf.add_turn("partner", "roll")
    check("buffer: 3-turn cap still rolls", len(buf.turns()) == 3)
    check("buffer: headless transcribe_audio -> None",
          ASRContextBuffer().transcribe_audio(b"x" * 8) is None)

    buf2 = ASRContextBuffer(
        stream_segmenter=SpeechStreamSegmenter(chunk_vad_fn=speech_probe),
        transcribe_fn=asr_fn,
    )
    before = len(buf2.turns())
    buf2.feed_audio(_int16_bytes([7] * (cs * 40)), sr)
    after_open = len(buf2.turns())
    buf2.feed_audio(_int16_bytes([0] * (cs * 30)), sr)
    after_close = len(buf2.turns())
    desc = buf2.flush_audio()
    check("buffer: feed_audio appends only on close",
          after_open == before and after_close == before + 1)
    check("buffer: flush after closed stream -> no new turns", desc == [])

    # -- whisper runner config validation ---------------------------------
    runner = WhisperCppRunner(WhisperCppConfig())
    check("whisper: unconfigured run -> None",
          runner.run(_int16_bytes([1000] * 320)) is None)
    try:
        WhisperCppRunner(WhisperCppConfig(binary="/nonexistent/whisper-cli"))
        raise AssertionError("missing binary did not raise")
    except ValueError:
        check("whisper: missing binary raises", True)
    try:
        WhisperCppRunner(WhisperCppConfig(binary="/x",
                                          server_url="http://127.0.0.1:1"))
        raise AssertionError("binary+server did not raise")
    except ValueError:
        check("whisper: binary+server conflict raises", True)

    # -- legacy VAD helpers ------------------------------------------------
    check("default_vad accepts bytes", default_vad(b"\x00\x00"))
    check("energy_vad rejects silence",
          not energy_vad(_int16_bytes([0] * 1600)))
    check("energy_vad accepts tone",
          energy_vad(_int16_bytes([12000] * 800)))
    check("normalize_text collapses ws", normalize_text(" a \n b  ") == "a b")

    print("[smoke] PASS — no mic, no ONNX, no whisper binary,"
          " no temp files written")
    return {
        "import_ok": True,
        "backend": segr.backend,
        "pure_segments": len(one),
        "stream_segment": (round(c.start_s, 3), round(c.end_s, 3)),
        "buffer_turns": len(turns),
        "headless_transcribe": None,
    }


def _raises_stream_rate(
    stream: SpeechStreamSegmenter,
    audio: Any,
    sample_rate: int,
) -> bool:
    try:
        stream.feed(audio, sample_rate)
    except ValueError:
        return True
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 3 (Model B) ASR bridge: silero-vad pre-roll/"
                    "hangover segmentation + whisper.cpp transcription "
                    "into the rolling 3-turn dialogue context.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the headless smoke check — no mic, no ONNX weights, "
             "no whisper.cpp binary, no temp files.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv=None) -> dict:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if args.smoke:
        return _run_smoke()
    print("ASR bridge has no standalone live mode; wire it through the"
          " orchestrator, or run `python -m model_b.asr_context --smoke`.")
    return {"smoke": False}


if __name__ == "__main__":
    main()