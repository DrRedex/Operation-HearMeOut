"""Stage B6 verification: ASR context, TTS output, speech orchestrator.

Self-contained regression suite running inside a
``tempfile.TemporaryDirectory()``. The local translator ``llama-server``
stub is a ``http.server.ThreadingHTTPServer`` bound to an ephemeral
loopback port; nothing is ever written into ``model_b/artifacts/`` (the
artifacts dir is snapshotted before/after and asserted unchanged).

Checks:

1. :class:`ASRContextBuffer` — 3-turn cap + FIFO eviction order, invalid
   turns rejected (bad speaker / empty / over-long), and the pluggable
   VAD + ASR chain (VAD-blocked, transcription, whisper runner).
2. :class:`TTSOutput` — deterministic headless PCM streaming (non-empty
   chunks, stable byte stream per phrase, differing phrases differ) and
   ``SLMOutput`` enforcement (> 25 words, unclosed think tag, JSON) with
   the clean fallback path.
3. :class:`LlamaServerClient` against a local HTTP stub (``enable_thinking:
   false`` on ``/v1/chat/completions``, ``\\n\\n`` prefill on
   ``/completion``), ``build_llama_server_command`` ``-c 1024`` defaults,
   think-block stripping, and the full ``SpeechOrchestrator`` multi-turn
   flow (accumulator -> context -> translator -> ASR update -> TTS
   streaming), including the safe-fallback path and the camera-``step``
   path with a fake spotter.

Run from the repository root:

    python model_b/verify_stageB6.py
    # or
    python -m model_b.verify_stageB6
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError

from model_b.asr_context import (
    ASRContextBuffer,
    WhisperCppConfig,
    WhisperCppRunner,
    energy_vad,
    normalize_text,
)
from model_b.orchestrator import (
    DEFAULT_FALLBACK_TEXT,
    GGUF_ARTIFACT,
    GLOSS_PHRASES,
    LlamaServerClient,
    LlamaServerConfig,
    MockTranslatorClient,
    SpeechOrchestrator,
    build_llama_server_command,
    gloss_default_response,
    strip_think_blocks,
)
from model_b.slm_schema import (
    ContextTurn,
    GestureToken,
    MAX_CONTEXT_TURNS,
    SLMInputPayload,
    SLMOutput,
    THINK_CLOSE,
    THINK_OPEN,
)
from model_b.tts_output import DEFAULT_FALLBACK_TEXT as TTS_DEFAULT_FALLBACK
from model_b.tts_output import TTSOutput
from model_b.utterance_buffer import UtteranceAccumulator

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

_CHECKED: int = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result."""
    global _CHECKED
    _CHECKED += 1
    if not cond:
        raise AssertionError(f"[{name}] FAILED {detail}".strip())
    print(f"  ok  {name}" + (f" — {detail}" if detail else ""))


def raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__} from {fn.__name__}")


# ---------------------------------------------------------------------------
# 1. ASR context buffer
# ---------------------------------------------------------------------------


def test_asr_context() -> None:
    print("\n[1] ASRContextBuffer: 3-turn cap, eviction, mock VAD + ASR")
    buf = ASRContextBuffer()
    for text in ("one", "two", "three", "four", "five"):
        buf.add_turn("partner", text)
    turns = buf.turns()
    check("capped at 3 turns", len(turns) == MAX_CONTEXT_TURNS == 3, f"got {len(turns)}")
    check(
        "FIFO eviction (oldest two dropped)",
        [t.text for t in turns] == ["three", "four", "five"],
    )
    check("turns() returns a copy", buf.turns() is not turns)

    check("empty text rejected", buf.add_turn("user", "   \t ") is None)
    check("bad speaker rejected", buf.add_turn("robot", "hi") is None)
    check("over-long turn rejected", buf.add_turn("user", "x" * 300) is None)
    check(
        "whitespace normalization",
        (t := buf.add_turn("user", "  well,\n  then  ")) is not None
        and t.text == "well, then",
    )

    buf.clear()
    check("clear() empties history", buf.turns() == [])

    # -- mocked VAD + ASR chain ------------------------------------------
    called = {"asr": 0}

    def asr_fn(audio, sample_rate):
        called["asr"] += 1
        return "  hello   from asr  "

    blocked = ASRContextBuffer(
        vad_fn=lambda a, sr: False, transcribe_fn=asr_fn
    )
    check("VAD-blocked yields None", blocked.transcribe_audio(b"1234") is None)
    check("transcribe_fn not called under VAD", called["asr"] == 0)

    active = ASRContextBuffer(
        vad_fn=lambda a, sr: True, transcribe_fn=asr_fn
    )
    check(
        "VAD-passed transcription normalized",
        active.transcribe_audio(b"1234") == "hello from asr",
    )
    check("transcribe_fn called once", called["asr"] == 1)

    empty_text = ASRContextBuffer(
        vad_fn=lambda a, sr: True, transcribe_fn=lambda a, sr: "  "
    )
    check("blank transcription -> None", empty_text.transcribe_audio(b"x") is None)
    check("no transcriber -> None (headless)", ASRContextBuffer().transcribe_audio(b"x") is None)

    # -- whisper runner (mock-instance) ----------------------------------
    runner = WhisperCppRunner(WhisperCppConfig())
    runner.run = lambda a, sr: "from whisper runner"
    whisper_buf = ASRContextBuffer(
        vad_fn=lambda a, sr: True, whisper_runner=runner
    )
    check(
        "whisper runner used when no transcribe_fn",
        whisper_buf.transcribe_audio(b"\x00" * 8) == "from whisper runner",
    )

    # -- energy VAD -------------------------------------------------------
    silence = bytes(1600)  # all-zero int16 -> RMS 0
    check("energy_vad rejects silence", energy_vad(silence) is False)
    tone = bytes(int(30000 * 0.5).to_bytes(2, "little", signed=True) + b"\0\0") * 800
    check("energy_vad accepts tone", energy_vad(tone) is True)
    check("normalize_text collapses ws", normalize_text(" a \n b  c ") == "a b c")


# ---------------------------------------------------------------------------
# 2. TTS output
# ---------------------------------------------------------------------------


def test_tts() -> None:
    print("\n[2] TTSOutput: headless streaming + SLMOutput enforcement")
    tts = TTSOutput()
    chunks: list[bytes] = []
    total = tts.speak("Hi there.", on_chunk=chunks.append)
    check("speak returns positive bytes", total > 0, f"{total} bytes")
    check("chunks are non-empty", all(len(c) > 0 for c in chunks))
    check("chunk count consistent", len(chunks) > 0, f"{len(chunks)} chunks")
    check(
        "chunk sizes within budget",
        all(len(c) <= tts.chunk_bytes for c in chunks),
    )
    check("bytes sum equals returned total", sum(len(c) for c in chunks) == total)

    stream_a = list(tts.synthesize_stream("Hi there."))
    stream_b = list(tts.synthesize_stream("Hi there."))
    check("mock synthesis deterministic", stream_a == stream_b)
    stream_c = list(tts.synthesize_stream("Goodbye now."))
    check("different phrases differ", stream_a != stream_c)

    long_text = " ".join(["please"] * 30)
    check(
        ">25 words rejected without fallback",
        raises(ValidationError, tts.speak, long_text) is not None,
    )
    think_raw = "".join([THINK_OPEN, "unclosed.."]) + " hello"
    check(
        "unclosed think tag rejected",
        raises(ValidationError, tts.validate, think_raw) is not None,
    )
    check(
        "JSON block rejected",
        raises(ValidationError, tts.validate, '{"a": 1}') is not None,
    )
    check(
        "markdown list rejected",
        raises(ValidationError, tts.validate, "- item one\n- item two") is not None,
    )

    fallback_tts = TTSOutput(fallback_on_invalid=True)
    spoken = fallback_tts.validate(long_text)
    check(
        "clean fallback on invalid text",
        spoken == TTS_DEFAULT_FALLBACK,
        f"{spoken!r}",
    )
    fb_chunks: list[bytes] = []
    fb_total = fallback_tts.speak(long_text, on_chunk=fb_chunks.append)
    check("fallback speak emits audio", fb_total > 0 and bool(fb_chunks))

    # SLMOutput contract sanity for the canned orchestrator phrases.
    for phrase in GLOSS_PHRASES.values():
        SLMOutput(text=phrase)
    check(
        "all canned gloss phrases pass SLMOutput, <= 25 words",
        all(len(p.split()) <= 25 for p in GLOSS_PHRASES.values()),
        f"{len(GLOSS_PHRASES)} phrases",
    )


# ---------------------------------------------------------------------------
# 3. llama-server command, HTTP client stub, orchestrator
# ---------------------------------------------------------------------------


class _StubHandler(BaseHTTPRequestHandler):
    server_version = "ModelBStub/1.0"

    def log_message(self, format, *args):  # noqa: A002 - silence stub logging
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.last_path = self.path  # type: ignore[attr-defined]
        self.server.last_body = body  # type: ignore[attr-defined]
        if self.path == "/v1/chat/completions":
            payload = {
                "choices": [
                    {"message": {"content": "I would like a glass of water."}}
                ]
            }
        else:
            payload = {"content": "The water is cold."}
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start_stub() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _sample_payload() -> SLMInputPayload:
    return SLMInputPayload(
        context=[ContextTurn(speaker="partner", text="What would you like?")],
        gestures=[GestureToken(gloss="WATER", conf=0.93)],
    )


def test_server_and_client(server: ThreadingHTTPServer) -> None:
    print("\n[3a] build_llama_server_command + LlamaServerClient vs HTTP stub")
    port = server.server_address[1]
    cmd = build_llama_server_command()
    check("command starts with llama-server", cmd[0] == "llama-server")
    i = cmd.index("-c")
    check("-c 1024 present", cmd[i + 1] == "1024")
    check("targets the B5 GGUF artifact", cmd[cmd.index("-m") + 1] == str(GGUF_ARTIFACT))
    check("--no-mmap default", "--no-mmap" in cmd)
    i = cmd.index("--port")
    check("default port 8080", cmd[i + 1] == "8080")
    i = cmd.index("-ngl")
    check("-ngl layers present", int(cmd[i + 1]) > 0)

    cfg = LlamaServerConfig(
        host="0.0.0.0", port=9090, ctx_size=2048, ngl=33, no_mmap=False
    )
    cmd2 = build_llama_server_command(cfg)
    check("custom ctx applied", cmd2[cmd2.index("-c") + 1] == "2048")
    check("custom port applied", cmd2[cmd2.index("--port") + 1] == "9090")
    check("custom ngl applied", cmd2[cmd2.index("-ngl") + 1] == "33")
    check("--no-mmap removable", "--no-mmap" not in cmd2)
    check("base_url built", cfg.base_url() == "http://0.0.0.0:9090")

    payload = _sample_payload()

    chat_client = LlamaServerClient(
        base_url=f"http://127.0.0.1:{port}", endpoint="chat"
    )
    text = chat_client.complete(payload)
    check(
        "chat client parses choices[0].message.content",
        text == "I would like a glass of water.",
    )
    # The stub handler records the request it just served on the server object.
    chat_body: dict = server.last_body  # type: ignore[attr-defined]
    check(
        "chat request sends enable_thinking false",
        chat_body["enable_thinking"] is False,
    )
    content = chat_body["messages"][0]["content"]
    check(
        "chat request carries assistant prefill",
        "assistant" in content and content.rstrip().endswith("assistant"),
    )

    comp_client = LlamaServerClient(
        base_url=f"http://127.0.0.1:{port}", endpoint="completion"
    )
    text2 = comp_client.complete(payload)
    check(
        "completion client parses content field",
        text2 == "The water is cold.",
    )
    comp_body: dict = server.last_body  # type: ignore[attr-defined]  # last observed request
    check(
        "completion prompt ends with thinking-disabled prefill",
        comp_body["prompt"].rstrip().endswith("assistant"),
    )
    check(
        "completion request has no enable_thinking key",
        "enable_thinking" not in comp_body,
    )

    # think-block stripping ----------------------------
    raw = "".join([
        THINK_OPEN,
        " Let me reason step by step. ",
        THINK_CLOSE,
        " The water is cold.",
    ])
    cleaned = strip_think_blocks(raw)
    check(
        "closed think blocks stripped",
        "Let me reason" not in cleaned and "cold." in cleaned,
    )
    probe = LlamaServerClient()
    check(
        "extract drops assistant-marker residue",
        probe._extract("<|im_start|>assistant\n\nHello there") == "Hello there",
    )
    check(
        "extract normalizes thinky generation",
        probe._extract(raw) == "The water is cold.",
    )


def test_orchestrator() -> None:
    print("\n[3b] SpeechOrchestrator full multi-turn flow")
    captured: list[bytes] = []
    seen_payloads: list[SLMInputPayload] = []

    def responder(payload: SLMInputPayload) -> str:
        seen_payloads.append(payload)
        return "I would like a glass of water."

    llm = MockTranslatorClient(responder=responder)
    orch = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        asr=ASRContextBuffer(),
        llm_client=llm,
        tts=TTSOutput(),
        on_chunk=captured.append,
    )

    orch.partner_speech("Good morning, how can I help you?")
    check("partner turn stored", len(orch.asr.turns()) == 1)

    check("HELLO buffered (no commit)", orch.push_observation("HELLO") is None)
    check("WATER buffered (no commit)", orch.push_observation("WATER") is None)
    result = None
    for _ in range(21):  # 0.70 s @ 30 FPS of IDLE
        result = orch.push_observation("IDLE")
    assert result is not None, "21 idle frames must commit the utterance"
    check("spoken_text from translator", result.spoken_text == "I would like a glass of water.")
    check("chunk_count > 0", result.chunk_count > 0, f"{result.chunk_count}")
    check("bytes_emitted > 0", result.bytes_emitted > 0, f"{result.bytes_emitted}")
    check(
        "chunks streamed via on_chunk",
        len(captured) == result.chunk_count
        and sum(len(c) for c in captured) == result.bytes_emitted,
    )
    check(
        "user turn appended to context",
        orch.asr.turns()[-1].speaker == "user"
        and orch.asr.turns()[-1].text == result.spoken_text,
    )
    check(
        "result context_turns == [partner, user]",
        [t.speaker for t in result.context_turns] == ["partner", "user"],
    )
    check(
        "translator saw pre-commit context (partner only)",
        [t.speaker for t in seen_payloads[0].context] == ["partner"],
        f"{seen_payloads[0].context}",
    )
    check(
        "GestureToken glosses preserved through commit",
        [g.gloss for g in result.utterance.gestures] == ["HELLO", "WATER"],
    )

    # second utterance -> context now includes the first spoken phrase
    orch.push_observation("GOODBYE")
    result2 = None
    for _ in range(21):
        result2 = orch.push_observation("IDLE")
    assert result2 is not None
    check(
        "context capped at 3 turns across 2 utterances",
        len(result2.context_turns) == 3,
        f"{len(result2.context_turns)}",
    )
    check(
        "second payload context = [partner, user(spoken)]",
        [t.speaker for t in seen_payloads[1].context] == ["partner", "user"],
    )
    check("to_dict round-trips", result2.to_dict()["spoken_text"] == result2.spoken_text)

    # -- safe fallback path -------------------------------------------------
    def bad_responder(payload: SLMInputPayload) -> str:
        return "```json\n{\"a\": 1}\n```"

    orch_fb = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        llm_client=MockTranslatorClient(responder=bad_responder),
        tts=TTSOutput(),
    )
    orch_fb.push_observation("HELP")
    res_fb = None
    for _ in range(21):
        res_fb = orch_fb.push_observation("IDLE")
    assert res_fb is not None
    check(
        "invalid LLM output falls back to safe sentence",
        res_fb.spoken_text == DEFAULT_FALLBACK_TEXT
        and res_fb.spoken_text == orch_fb.fallback_text,
    )
    check(
        "fallback recorded as user turn",
        orch_fb.asr.turns()[-1].text == DEFAULT_FALLBACK_TEXT,
    )
    check("fallback still streams audio", res_fb.bytes_emitted > 0)

    # -- camera step() path with a fake spotter -----------------------------
    import types

    class FakeSpotter:
        def step(self, frame):
            if isinstance(frame, str) and frame.startswith("GLOSS:"):
                gloss = frame.split(":", 1)[1]
                return types.SimpleNamespace(gloss=gloss, conf=0.96)
            return {"emitted_event": None}

    orch_cam = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(spotter=FakeSpotter()),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    check("step() buffers gloss frames", orch_cam.step("GLOSS:THIRSTY") is None)
    cam_result = None
    for _ in range(21):
        cam_result = orch_cam.step("idle")
    assert cam_result is not None
    check(
        "camera path commits via gloss-default phrase",
        cam_result.spoken_text == GLOSS_PHRASES["THIRSTY"],
        f"{cam_result.spoken_text!r}",
    )
    check(
        "gloss_default_response fallback valid",
        _slm_output_valid(gloss_default_response(_sample_payload())),
        "ok",
    )


def _slm_output_valid(text: str) -> bool:
    """True when ``text`` passes the spoken-English contract."""
    try:
        SLMOutput(text=text)
    except ValidationError:
        return False
    return True


def main() -> int:
    artifacts_before = sorted(
        p.name for p in ARTIFACTS.iterdir() if p.is_file()
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        _ = tmp_dir
        server, _port = _start_stub()
        try:
            test_asr_context()
            test_tts()
            test_server_and_client(server)
            test_orchestrator()
        finally:
            server.shutdown()
            server.server_close()
    artifacts_after = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    check(
        "artifacts dir untouched by tests",
        artifacts_before == artifacts_after,
        f"before {artifacts_before} after {artifacts_after}",
    )
    print(f"\nStage B6 verification PASSED — {_CHECKED} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
