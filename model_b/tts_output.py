"""Stage B6 (Model B): TTS output with SLM-output validation.

:class:`TTSOutput` turns the Translator SLM's validated spoken phrase into
audio chunks. Every phrase is re-checked through :class:`SLMOutput`
(``<= 25`` words, no think tags, no JSON/code-fence/markdown) before any
synthesis happens; invalid text raises a clear :class:`pydantic.ValidationError`
(or falls back cleanly when ``fallback_on_invalid=True``).

Two synthesis backends:

- **Piper ONNX** — when ``piper_cmd`` and a ``.onnx`` voice are configured,
  text is piped into ``piper -m <voice.onnx> --output_raw`` and raw S16_LE
  PCM is streamed from its stdout.
- **Mock/headless (default)** — a deterministic PCM generator emits
  non-empty chunks with no piper binary, model, or network. The waveform
  is seeded from the text hash, so the same phrase always produces the
  same byte stream (unit tests, demos, CI).

The orchestrator uses :meth:`speak` to stream chunks (returning the total
bytes emitted) and :meth:`synthesize_stream` for fine-grained control.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from model_b.slm_schema import SLMOutput

#: 16 kHz mono S16_LE.
DEFAULT_SAMPLE_RATE: int = 16000
#: 20 ms of 16 kHz mono S16_LE = 320 samples * 2 bytes.
DEFAULT_CHUNK_BYTES: int = 640
#: Mock synthesis pacing: nominal speaking rate in seconds per word.
MOCK_SECONDS_PER_WORD: float = 0.11
#: Piper raw-PCM sample rate (piper synthesizes at its voice's rate).
PIPER_SAMPLE_RATE: int = 22050

DEFAULT_FALLBACK_TEXT: str = "Sorry, I did not understand that."


def _int16_bytes(samples: list[int]) -> bytes:
    return b"".join(max(-32768, min(32767, int(s))).to_bytes(2, "little", signed=True) for s in samples)


class TTSOutput:
    """Validated text -> PCM chunk streaming (Piper or deterministic mock)."""

    def __init__(
        self,
        *,
        piper_cmd: str | None = None,
        piper_model: str | Path | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        fallback_on_invalid: bool = False,
        fallback_text: str = DEFAULT_FALLBACK_TEXT,
    ) -> None:
        if piper_model is not None and piper_cmd is None:
            raise ValueError("piper_cmd is required when piper_model is set")
        if chunk_bytes < 1:
            raise ValueError(f"chunk_bytes must be >= 1, got {chunk_bytes}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        # Every output phrase must itself pass the spoken-English contract.
        self._fallback_text = SLMOutput(text=fallback_text).text
        self.piper_cmd = piper_cmd
        self.piper_model = str(piper_model) if piper_model is not None else None
        self.sample_rate = int(sample_rate)
        self.chunk_bytes = int(chunk_bytes)
        self.fallback_on_invalid = bool(fallback_on_invalid)
        self._fallback_active: bool | None = None

    # -- validation ----------------------------------------------------------

    def validate(self, text: str) -> str:
        """Run the SLM output contract; return the cleaned phrase.

        Raises:
            pydantic.ValidationError: When the phrase violates the contract
                and ``fallback_on_invalid`` is disabled.
        """
        try:
            return SLMOutput(text=text).text
        except ValidationError:
            if self.fallback_on_invalid:
                self._fallback_active = True
                return self._fallback_text
            self._fallback_active = False
            raise

    def sslm_fallback_used(self) -> bool | None:
        """Whether the most recent :meth:`validate` triggered the fallback."""
        return getattr(self, "_fallback_active", None)

    # -- streaming -----------------------------------------------------------------

    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        """Validate ``text`` and return an iterator over PCM chunks.

        Eager validation: a contract violation raises immediately at call
        time, before any chunk is produced.
        """
        cleaned = self.validate(text)
        if self.piper_model is not None:
            return self._piper_stream(cleaned)
        return self._mock_stream(cleaned)

    def speak(
        self,
        text: str,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> int:
        """Synthesize ``text``, invoke ``on_chunk`` per chunk; return bytes.

        Returns the total number of bytes emitted (``int``) — the TTS half
        of the orchestrator result's ``bytes_emitted`` counter.
        """
        total = 0
        for chunk in self.synthesize_stream(text):
            total += len(chunk)
            if on_chunk is not None:
                on_chunk(chunk)
        return total

    # -- Piper backend -------------------------------------------------------

    def _piper_stream(self, text: str) -> Iterator[bytes]:
        cmd = [
            self.piper_cmd,
            "--model",
            self.piper_model,
            "--output_raw",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        except OSError as exc:
            raise RuntimeError(
                f"failed to start piper ({self.piper_cmd}): {exc}"
            ) from exc
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write((text + "\n").encode("utf-8"))
            proc.stdin.close()
            while True:
                chunk = proc.stdout.read(self.chunk_bytes)
                if not chunk:
                    break
                yield chunk
            proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode not in (0, None):
            raise RuntimeError(f"piper exited with code {proc.returncode}")

    # -- deterministic headless backend ---------------------------------------

    def _mock_stream(self, text: str) -> Iterator[bytes]:
        """Emit deterministic, non-empty PCM chunks derived from ``text``."""
        words = max(1, len(text.split()))
        total_samples = max(
            self.chunk_bytes // 2,  # at least one full chunk
            int(words * MOCK_SECONDS_PER_WORD * self.sample_rate),
        )
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        freq = 180.0 + (seed % 90)  # 180-270 Hz, deterministic per phrase
        phase = seed % 360
        # Simple amplitude envelope to avoid clicks at chunk boundaries.
        samples: list[int] = []
        for i in range(total_samples):
            t = i / self.sample_rate
            attack = min(1.0, i / (self.sample_rate * 0.02))
            release = min(1.0, (total_samples - i) / (self.sample_rate * 0.02))
            env = 0.55 * attack * release
            value = env * 0.7 * 32767 * math.sin(2 * math.pi * freq * t + phase)
            samples.append(int(value))
        # Slice into fixed-size chunks.
        for i in range(0, len(samples), self.chunk_bytes // 2):
            yield _int16_bytes(samples[i : i + self.chunk_bytes // 2])


__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_FALLBACK_TEXT",
    "DEFAULT_SAMPLE_RATE",
    "MOCK_SECONDS_PER_WORD",
    "PIPER_SAMPLE_RATE",
    "TTSOutput",
]
