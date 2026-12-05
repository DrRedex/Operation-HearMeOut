"""Stage B6 (Model B): end-to-end speech orchestrator.

Wires the local edge stack for the Translator SLM:

1. :class:`UtteranceAccumulator` (Stage B1) buffers debounced sign glosses
   from Model A and commits an :class:`~model_b.slm_schema.SLMInputPayload`;
2. :class:`ASRContextBuffer` (Stage B6) keeps the rolling 3-turn dialogue;
3. a translator client (``llama-server`` over stdlib HTTP, or a
   deterministic :class:`MockTranslatorClient` for headless runs) turns the
   payload into plain spoken English;
4. :class:`TTSOutput` validates the phrase with :class:`SLMOutput` and
   streams PCM chunks (Piper or deterministic mock).

:class:`SpeechOrchestrator` joins these pieces and returns a structured
:class:`SpeechResult` for every committed utterance.

Also ships the local-``llama-server`` plumbing: :class:`LlamaServerConfig`
targets ``model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf`` with
``-c 1024`` and :func:`build_llama_server_command` renders the full CLI;
:class:`LlamaServerClient` speaks to ``/v1/chat/completions`` (with
``enable_thinking: false``) or ``/completion`` (with the thinking-disabled
``\\n\\n`` prefill) purely via the Python standard library.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from model_b.asr_context import ASRContextBuffer
from model_b.slm_schema import (
    IM_END,
    MAX_CONTEXT_TURNS,
    SLMInputPayload,
    SLMOutput,
    THINK_CLOSE,
    THINK_OPEN,
)
from model_b.tts_output import TTSOutput
from model_b.utterance_buffer import UtteranceAccumulator

#: Local quantized translator model (Stage B4/B5 artifact).
GGUF_ARTIFACT: Path = (
    Path(__file__).resolve().parent / "artifacts" / "model_b_qwen3_1.7b_q4_k_m.gguf"
)

#: Safe fallback utterance if the SLM output fails validation.
DEFAULT_FALLBACK_TEXT: str = "Sorry, I did not understand that."

#: Strips closed think blocks from raw generation output.
_THINK_BLOCK_RE = re.compile(
    re.escape(THINK_OPEN) + ".*?" + re.escape(THINK_CLOSE), re.DOTALL
)


def strip_think_blocks(text: str) -> str:
    """Remove closed think blocks; leave text after the last one."""
    return _THINK_BLOCK_RE.sub(" ", text)


# ---------------------------------------------------------------------------
# llama-server plumbing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LlamaServerConfig:
    """Configuration for the local ``llama-server`` GGUF inference server."""

    model: str | Path = GGUF_ARTIFACT
    host: str = "127.0.0.1"
    port: int = 8080
    #: Context window — must cover the 3-turn payloads (B3 ceiling: 1024).
    ctx_size: int = 1024
    #: GPU layers; ``99`` = all layers on the Orin Nano's GPU.
    ngl: int = 99
    #: Disable mmap so the 1.1 GB GGUF maps cleanly on the Orin Nano.
    no_mmap: bool = True
    #: Extra raw CLI flags (e.g. ``--jinja``, ``-t``).
    extra_args: tuple[str, ...] = ()

    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def build_llama_server_command(config: LlamaServerConfig | None = None) -> list[str]:
    """Render the ``llama-server`` CLI for the local translator serving.

    Defaults to ``model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf`` with
    ``-c 1024``, ``--host 127.0.0.1 --port 8080``, ``-ngl 99`` and
    ``--no-mmap``.
    """
    cfg = config if config is not None else LlamaServerConfig()
    cmd = [
        "llama-server",
        "-m",
        str(cfg.model),
        "-c",
        str(cfg.ctx_size),
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "-ngl",
        str(cfg.ngl),
    ]
    if cfg.no_mmap:
        cmd.append("--no-mmap")
    cmd.extend(cfg.extra_args)
    return cmd


class LlamaServerClient:
    """Stdlib-only client for a local llama-server / OpenAI-compat endpoint.

    Args:
        base_url: Server origin, e.g. ``http://127.0.0.1:8080``.
        endpoint: ``"chat"`` -> ``/v1/chat/completions`` with
            ``enable_thinking: false``; ``"completion"`` -> llama.cpp-native
            ``/completion`` with the thinking-disabled ``\\n\\n`` prefill.
        timeout: HTTP timeout seconds.

    ``complete`` returns the raw model text (think blocks already
    stripped); the orchestrator validates it with :class:`SLMOutput`.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080",
        endpoint: str = "chat",
        timeout: float = 60.0,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
        model_name: str = "model-b-qwen3-1.7b-q4-k-m",
    ) -> None:
        if endpoint not in ("chat", "completion"):
            raise ValueError(f"endpoint must be 'chat' or 'completion', got {endpoint!r}")
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.timeout = float(timeout)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.model_name = model_name

    # -- public API ---------------------------------------------------------

    def complete(self, payload: SLMInputPayload) -> str:
        """Render the ChatML prompt for ``payload`` and decode the response."""
        if self.endpoint == "chat":
            body: dict[str, Any] = {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": payload.to_chatml(target_response=None, disable_thinking_prefill=True)},
                ],
                "max_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": 1.0,
                "seed": self.seed,
                # Qwen3: server-side thinking suppression.
                "enable_thinking": False,
            }
            url = self.base_url + "/v1/chat/completions"
        else:
            # Native llama.cpp completion: prompt already ends with the
            # empty assistant think-block prefill (thinking disabled at the
            # prompt level, the B3/B4 train-time format).
            prompt = payload.to_chatml(target_response=None, disable_thinking_prefill=True)
            body = {
                "prompt": prompt,
                "n_predict": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": 1.0,
                "seed": self.seed,
                "stop": [IM_END],
                "cache_prompt": True,
            }
            url = self.base_url + "/completion"
        raw = self._post(url, body)
        return self._extract(raw)

    # -- internals ----------------------------------------------------------

    def _post(self, url: str, body: dict[str, Any]) -> str:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"llama-server HTTP {exc.code}: {detail}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"llama-server unreachable at {url}: {exc}") from exc
        if self.endpoint == "chat":
            try:
                return str(data["choices"][0]["message"]["content"])
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(f"unexpected chat response: {data!r}") from exc
        try:
            return str(data["content"])
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"unexpected completion response: {data!r}") from exc

    def _extract(self, raw: str) -> str:
        """Normalize raw generation: think blocks out, prefill residue gone."""
        cleaned = strip_think_blocks(raw)
        # Drop anything before the final assistant marker + prefill (the
        # server should not echo the prompt, but be defensive).
        marker = "<|im_start|>assistant"
        idx = cleaned.rfind(marker)
        if idx >= 0:
            tail = cleaned[idx + len(marker):]
            tail = tail.lstrip("\n")
            cleaned = tail
        return cleaned.strip()


# ---------------------------------------------------------------------------
# Deterministic headless translator
# ---------------------------------------------------------------------------

#: Canned phrase per gloss family (all plain English, <= 25 words, no
#: ALL-CAPS gloss leakage) used by the mock when no canned response is
#: queued — keeps headless demos/tests meaningful without a server.
GLOSS_PHRASES: dict[str, str] = {
    "WATER": "I would like a glass of water.",
    "THIRSTY": "I am thirsty. Could I get some water?",
    "FOOD": "I would like something to eat.",
    "HUNGRY": "I am hungry. Could I have something to eat?",
    "BATHROOM": "I need to use the bathroom.",
    "HELP": "Could you please help me?",
    "EMERGENCY": "This is an emergency. Please call for help.",
    "DOCTOR": "I need to see a doctor.",
    "PAIN": "I am in pain.",
    "TIRED": "I am feeling tired.",
    "STOP": "Please stop.",
    "WAIT": "Could you please wait a moment?",
    "GOODBYE": "Goodbye. It was nice talking with you.",
    "THANK_YOU": "Thank you very much.",
    "GOOD": "That is good.",
    "BAD": "That is not good.",
    "YES": "Yes, that is right.",
    "NO": "No, that is not right.",
    "SAD": "I am feeling sad.",
    "HAPPY": "I am feeling happy.",
    "WHERE": "Where is it?",
    "WHEN": "When is it?",
    "WHO": "Who is that?",
    "WHAT": "What is that?",
    "HOW": "How is that?",
    "NAME": "My name is what I sign.",
    "CALL": "Please call for me.",
    "UNDERSTAND": "I understand.",
    "SORRY": "I am sorry.",
    "MORE": "I would like more, please.",
    "FINISHED": "I am finished.",
    "WANT": "I would like that, please.",
    "NEED": "I need that, please.",
    "LIKE": "I like that.",
    "DONT_LIKE": "I do not like that.",
    "HOME": "I am going home.",
    "WORK": "I am going to work.",
    "SCHOOL": "I am going to school.",
    "PLEASE": "Please.",
}


def gloss_default_response(payload: SLMInputPayload) -> str:
    """Deterministic mock phrase derived from the payload's gloss family."""
    for token in payload.gestures:
        phrase = GLOSS_PHRASES.get(token.gloss)
        if phrase is not None:
            return phrase
    return "I signed, but I need more context."


class MockTranslatorClient:
    """Deterministic headless translator for tests and demos.

    ``responses`` are consumed in order per call; afterwards (or when empty)
    ``responder(payload) -> str`` wins, then :func:`gloss_default_response`.
    Every call is recorded in :attr:`calls` for assertions.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        responder: Callable[[SLMInputPayload], str] | None = None,
    ) -> None:
        self._queue = list(responses or [])
        self.responder = responder
        self.calls: list[SLMInputPayload] = []

    def complete(self, payload: SLMInputPayload) -> str:
        self.calls.append(payload)
        if self._queue:
            return self._queue.pop(0)
        if self.responder is not None:
            return self.responder(payload)
        return gloss_default_response(payload)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeechResult:
    """Structured outcome of one committed utterance."""

    utterance: SLMInputPayload
    spoken_text: str
    chunk_count: int
    bytes_emitted: int
    context_turns: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "utterance": self.utterance.model_dump(mode="json", exclude_none=True),
            "spoken_text": self.spoken_text,
            "chunk_count": self.chunk_count,
            "bytes_emitted": self.bytes_emitted,
            "context_turns": [
                {"speaker": t.speaker, "text": t.text} for t in self.context_turns
            ],
        }


class SpeechOrchestrator:
    """End-to-end pipeline: signs + dialogue -> spoken English + audio."""

    def __init__(
        self,
        *,
        accumulator: UtteranceAccumulator | None = None,
        asr: ASRContextBuffer | None = None,
        llm_client: Any | None = None,
        tts: TTSOutput | None = None,
        fallback_text: str = DEFAULT_FALLBACK_TEXT,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> None:
        self.accumulator = accumulator or UtteranceAccumulator()
        self.asr = asr or ASRContextBuffer()
        # The translator truly is the local GGUF when running on the Orin;
        # tests inject the deterministic mock instead.
        self.llm_client = llm_client or MockTranslatorClient()
        self.tts = tts or TTSOutput()
        self.on_chunk = on_chunk
        # The fallback itself must satisfy the spoken-English contract.
        self.fallback_text = SLMOutput(text=fallback_text).text
        self.results: list[SpeechResult] = []

    # -- context -----------------------------------------------------------------

    def add_turn(self, speaker: Literal["partner", "user"], text: str) -> Any | None:
        """Append a dialogue turn to the rolling context (max 3 turns)."""
        return self.asr.add_turn(speaker, text)

    def partner_speech(self, text: str) -> Any | None:
        """Record what the conversation partner just said."""
        return self.asr.add_turn("partner", text)

    def commit_spoken(self, text: str) -> Any | None:
        """Record the assistant's spoken phrase back into the conversation."""
        return self.asr.add_turn("user", text)

    # -- pipeline entry points -------------------------------------------------------

    def push_observation(self, gloss: str, conf: float = 1.0, emg_grip: Any = None) -> SpeechResult | None:
        """Feed one gloss observation through the accumulator state machine."""
        committed = self.accumulator.push_observation(gloss, conf=conf, emg_grip=emg_grip)
        return self._handle_commit(committed) if committed is not None else None

    def step(self, frame: Any) -> SpeechResult | None:
        """Feed one camera frame through the wrapped spotter pipeline."""
        committed = self.accumulator.step(frame)
        return self._handle_commit(committed) if committed is not None else None

    def flush(self) -> SpeechResult | None:
        """Force-commit any pending buffered utterance."""
        committed = self.accumulator.flush(context=self.asr.turns())
        return self._handle_commit(committed) if committed is not None else None

    def transcribe(self, audio: Any, sample_rate: int = 16000) -> str | None:
        """Run pluggable VAD + ASR; store a partner turn when speech is heard."""
        text = self.asr.transcribe_audio(audio, sample_rate=sample_rate)
        if text:
            self.asr.add_turn("partner", text)
        return text

    # -- internals ----------------------------------------------------------------------

    def _handle_commit(self, committed: SLMInputPayload) -> SpeechResult:
        # Conversation memory is canonical: rebuild the payload with the
        # current rolling context (already capped at MAX_CONTEXT_TURNS).
        payload = SLMInputPayload(
            context=self.asr.turns()[-MAX_CONTEXT_TURNS:],
            gestures=committed.gestures,
        )
        raw = self.llm_client.complete(payload)
        try:
            spoken = SLMOutput(text=raw).text
        except ValidationError:
            spoken = self.fallback_text
        # The assistant's phrase becomes a "user"-perspective turn per the
        # B2 dataset convention (the SLM speaks for the signing user).
        self.asr.add_turn("user", spoken)

        chunk_count = 0
        bytes_emitted = 0
        for chunk in self.tts.synthesize_stream(spoken):
            chunk_count += 1
            bytes_emitted += len(chunk)
            if self.on_chunk is not None:
                self.on_chunk(chunk)

        result = SpeechResult(
            utterance=payload,
            spoken_text=spoken,
            chunk_count=chunk_count,
            bytes_emitted=bytes_emitted,
            context_turns=tuple(self.asr.turns()),
        )
        self.results.append(result)
        return result


__all__ = [
    "DEFAULT_FALLBACK_TEXT",
    "GGUF_ARTIFACT",
    "GLOSS_PHRASES",
    "LlamaServerClient",
    "LlamaServerConfig",
    "MockTranslatorClient",
    "SpeechOrchestrator",
    "SpeechResult",
    "build_llama_server_command",
    "gloss_default_response",
    "strip_think_blocks",
]
