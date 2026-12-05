"""Stage 3 (Model B) verification: live ASR bridge — VAD + whisper.cpp handoff.

Self-contained acceptance checks for the live-microphone speech front-end
in ``model_b/asr_context.py``, running entirely inside a
``tempfile.TemporaryDirectory()`` with injectable VAD/chunk/segment/
transcriber hooks — no microphone, no silero-vad ONNX weights, and no
whisper.cpp binary on PATH (the CLI path is exercised through a tiny fake
``whisper-cli`` script written into the isolated temp dir).

Checks (one section per contract family):

1. **VAD chunk segmentation** — 512-sample chunks @ 16 kHz with
   ``probs_to_segments`` pre-roll + silence-hangover boundary logic
   (single/double/merged segments, blip drop), the dependency-free
   ``energy_chunk_vad`` fallback, and ``SileroVadSegmenter`` with an
   injected deterministic chunk probe (no ONNX).
2. **Streaming + transcription handoff** — ``SpeechStreamSegmenter``
   emits completed segments only after hangover and force-closes on
   ``flush()``; ``WhisperCppRunner`` honors its config (unconfigured ->
   ``None``, missing binary / binary+server conflict raise) and runs the
   CLI subprocess path against a fake binary; ``ASRContextBuffer`` glues
   segmentation -> transcription -> partner turns.
3. **Rolling 3-turn context + mock preservation** — ``add_turn`` evicts
   the oldest past the cap with normalized formatting, invalid turns are
   dropped, and every headless/mock path (no transcriber, no segmenter,
   no stream segmenter, unconfigured runner) is a clean no-op.

Run from the repository root:

    python model_b/verify_live_asr.py
    # or
    python -m model_b.verify_live_asr
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.asr_context import (
    DEFAULT_HANGOVER_MS,
    DEFAULT_PRE_ROLL_MS,
    DEFAULT_SAMPLE_RATE,
    SILERO_CHUNK_SAMPLES,
    ASRContextBuffer,
    SileroVadConfig,
    SileroVadSegmenter,
    SpeechSegment,
    SpeechStreamSegmenter,
    WhisperCppConfig,
    WhisperCppRunner,
    default_vad,
    energy_chunk_vad,
    energy_vad,
    normalize_text,
    probs_to_segments,
)

MODEL_B = Path(__file__).resolve().parent
ARTIFACTS = MODEL_B / "artifacts"
DATA_DIR = MODEL_B / "data"

#: Running assertion count — stored in a list so ``check()`` can increment
#: without rebinding an uppercase name (basedpyright treats those as
#: constants via ``reportConstantRedefinition``).
_CHECKED: list[int] = [0]


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result."""
    _CHECKED[0] += 1
    if not cond:
        raise AssertionError(f"[{name}] FAILED {detail}".strip())
    print(f"  ok  {name}" + (f" — {detail}" if detail else ""))


def raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__} from {fn.__name__}")


def _pcm16(samples: list[int]) -> bytes:
    """Little-endian int16 LE PCM bytes with values clamped to int16."""
    return b"".join(
        max(-32768, min(32767, int(s))).to_bytes(2, "little", signed=True)
        for s in samples
    )


def _speech_probe(chunk: Any, _sample_rate: int = DEFAULT_SAMPLE_RATE) -> float:
    """Deterministic silero stand-in: 0.99 when sample value 7 is present."""
    return 0.99 if 7 in list(chunk) else 0.01


def _asr_fn(audio: Any, _sample_rate: int = DEFAULT_SAMPLE_RATE) -> str:
    """Deterministic whisper.cpp stand-in: any non-empty audio transcribes."""
    return "hello from verify asr" if audio else ""


def _seg_one(
    _audio: Any, _sample_rate: int = DEFAULT_SAMPLE_RATE
) -> list[SpeechSegment]:
    """Deterministic whole-buffer segmenter returning one fixed utterance."""
    return [
        SpeechSegment(
            start_s=0.0,
            end_s=0.25,
            audio=_pcm16([7000] * (SILERO_CHUNK_SAMPLES * 8)),
        )
    ]


# ---------------------------------------------------------------------------
# 1. VAD chunk segmentation: 512 samples @ 16 kHz, pre-roll + hangover
# ---------------------------------------------------------------------------


def test_vad_segmentation() -> None:
    print("\n[1] VAD 512-sample @ 16 kHz chunk segmentation")
    cs = SILERO_CHUNK_SAMPLES
    sr = DEFAULT_SAMPLE_RATE
    check("vad chunk 512 samples @ 16 kHz", cs == 512 and sr == 16000)

    def seg_of(probs: list[float]) -> list[SpeechSegment]:
        return probs_to_segments(
            probs, sample_rate=sr, chunk_samples=cs, threshold=0.5,
            pre_roll_s=DEFAULT_PRE_ROLL_MS / 1000.0,
            hangover_s=DEFAULT_HANGOVER_MS / 1000.0,
            min_speech_s=0.25, max_segment_s=None,
        )

    one = seg_of([0.0] * 40 + [0.95] * 40 + [0.0] * 20)
    check("pre-roll+hangover: one utterance -> 1 segment", len(one) == 1)
    check("pre-roll covers onset + tail",
          one[0].start_s <= 40 * cs / sr and 80 * cs / sr <= one[0].end_s)
    two = seg_of([0.0] * 10 + [0.95] * 8 + [0.0] * 20 + [0.95] * 8 + [0.0] * 10)
    check("gap longer than hangover -> 2 segments", len(two) == 2)
    three = seg_of([0.95] * 8 + [0.0] * 5 + [0.95] * 8)
    check("brief gap merges into 1 segment", len(three) == 1)
    blip = seg_of([0.0] * 10 + [0.95] * 3 + [0.0] * 10)
    check("blip shorter than min speech dropped", len(blip) == 0)

    tone = _pcm16([12000] * cs + [0] * cs)
    eprobs = energy_chunk_vad(tone, sr, chunk_samples=cs)
    check("energy_chunk_vad: one prob per chunk", len(eprobs) == 2)
    check("energy_chunk_vad: loud chunk -> 1.0", abs(eprobs[0] - 1.0) < 1e-9)
    check("energy_chunk_vad: silence -> 0.0", eprobs[1] == 0.0)
    check("energy_chunk_vad: empty -> []", energy_chunk_vad(b"") == [])

    segr = SileroVadSegmenter(chunk_vad_fn=_speech_probe)
    check("segmenter: injected backend, always available",
          segr.backend == "injected" and segr.available)
    wav = _pcm16([0] * (cs * 20) + [7] * (cs * 40) + [0] * (cs * 25))
    segs = segr.segment(wav, sr)
    check("segmenter: one segment with PCM attached",
          len(segs) == 1 and segs[0].audio is not None and len(segs[0].audio) > 0)
    raises(ValueError, segr.segment, _pcm16([0] * cs), 48000)
    raises(ValueError, SileroVadConfig, threshold=1.5)
    check("default config pins 16 kHz / 512 chunks",
          SileroVadConfig().sample_rate == sr
          and SileroVadConfig().chunk_samples == cs)


# ---------------------------------------------------------------------------
# 2. Streaming segmentation + whisper.cpp transcription handoff
# ---------------------------------------------------------------------------


def test_stream_and_whisper(tmp: Path) -> None:
    print("\n[2] streaming segmentation + whisper transcription handoff")
    cs = SILERO_CHUNK_SAMPLES
    sr = DEFAULT_SAMPLE_RATE

    stream = SpeechStreamSegmenter(chunk_vad_fn=_speech_probe)
    out1 = stream.feed(_pcm16([7] * (cs * 20)), sr)
    out2 = stream.feed(_pcm16([7] * (cs * 20)), sr)
    check("stream: no close while speech continues", out1 == [] and out2 == [])
    out3 = stream.feed(_pcm16([0] * (cs * 30)), sr)
    check("stream: closes after silence hangover", len(out3) == 1)
    c = out3[0]
    check("stream: stream-relative start near 0", abs(c.start_s) < 0.1)
    check("stream: end in [0.9, 2.2] s", 0.9 <= c.end_s <= 2.2)
    check("stream: completed audio non-empty", len(c.audio) > 0)
    check("stream: retention bounded after emit",
          0.0 < stream.pending_duration_s < 1.5)
    check("stream: flush on empty -> []", stream.flush() == [])

    st2 = SpeechStreamSegmenter(chunk_vad_fn=_speech_probe)
    st2.feed(_pcm16([7] * (cs * 30)), sr)
    flushed = st2.flush()
    check("stream: flush force-closes open utterance", len(flushed) == 1)
    check("stream: flushed audio non-empty", len(flushed[0].audio) > 0)
    check("stream: pinned to 16 kHz", st2.sample_rate == sr)
    raises(ValueError, st2.feed, _pcm16([0] * cs), 48000)

    # -- whisper.cpp runner config validation ------------------------------
    runner0 = WhisperCppRunner(WhisperCppConfig())
    check("whisper: unconfigured run -> None",
          runner0.run(_pcm16([1000] * 320)) is None)
    raises(ValueError, WhisperCppRunner,
           WhisperCppConfig(binary="/nonexistent/whisper-cli"))
    raises(ValueError, WhisperCppRunner,
           WhisperCppConfig(binary="/x", server_url="http://127.0.0.1:1"))

    # -- real CLI subprocess path against a fake whisper-cli ----------------
    fake_bin = tmp / "fake-whisper-cli"
    fake_bin.write_text(
        """\
#!/bin/sh
out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--output-file" ]; then
    out="$a"
  fi
  prev="$a"
done
if [ -n "$out" ]; then
  printf '%s\\n' "  hello from fake whisper  " > "$out"
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    cli_runner = WhisperCppRunner(
        WhisperCppConfig(binary=str(fake_bin), model="/srv/ggml-tiny.en-q5_0.bin")
    )
    cli_text = cli_runner.run(_pcm16([7000] * (cs * 8)), sr)
    check("whisper: CLI handoff via fake binary (no whisper installed)",
          cli_text == "hello from fake whisper")

    # -- ASRContextBuffer glue: segmentation -> transcription -> turns -----
    buf = ASRContextBuffer(transcribe_fn=_asr_fn)
    turns = buf.process_speech_stream(_pcm16([1000] * 16000), sr,
                                      segment_fn=_seg_one)
    check("buffer: segment -> transcribed partner turn",
          len(turns) == 1 and turns[0].speaker == "partner"
          and turns[0].text == "hello from verify asr")

    bufw = ASRContextBuffer(whisper_runner=cli_runner)
    turns_w = bufw.process_speech_stream(_pcm16([1000] * 16000), sr,
                                         segment_fn=_seg_one)
    check("buffer: whisper-runner handoff appends partner turn",
          len(turns_w) == 1 and turns_w[0].text == "hello from fake whisper")

    buf2 = ASRContextBuffer(
        stream_segmenter=SpeechStreamSegmenter(chunk_vad_fn=_speech_probe),
        transcribe_fn=_asr_fn,
    )
    before = len(buf2.turns())
    buf2.feed_audio(_pcm16([7] * (cs * 40)), sr)
    after_open = len(buf2.turns())
    buf2.feed_audio(_pcm16([0] * (cs * 30)), sr)
    after_close = len(buf2.turns())
    desc = buf2.flush_audio()
    check("buffer: feed_audio appends only on hangover close",
          after_open == before and after_close == before + 1)
    check("buffer: flush after closed stream -> no new turns", desc == [])


# ---------------------------------------------------------------------------
# 3. Rolling 3-turn partner context + mock/CI mode preservation
# ---------------------------------------------------------------------------


def test_context_and_mock() -> None:
    print("\n[3] rolling 3-turn partner context + mock_mode preservation")

    buf = ASRContextBuffer(transcribe_fn=_asr_fn)
    turn = buf.add_turn("partner", "  Hello   world  ")
    check("partner turn stored + normalized",
          turn is not None and turn.text == "Hello world")
    check("speaker formatting is 'partner'",
          buf.turns()[0].speaker == "partner")
    buf.add_turn("user", "understood")
    buf.add_turn("partner", "third")
    check("context caps at 3 turns", len(buf.turns()) == 3)
    buf.add_turn("partner", "overflow")
    tt = buf.turns()
    check("oldest evicted on the 4th turn",
          len(tt) == 3 and tt[0].text == "understood")
    check("invalid speaker dropped",
          buf.add_turn(cast(Any, "robot"), "x") is None)
    check("blank turn dropped", buf.add_turn("partner", "   ") is None)

    headless = ASRContextBuffer()
    check("headless transcribe_audio -> None",
          headless.transcribe_audio(b"x" * 8) is None)
    check("headless process_speech_stream -> []",
          headless.process_speech_stream(_pcm16([1] * 512)) == [])
    check("headless feed_audio -> []", headless.feed_audio(_pcm16([1] * 512)) == [])
    check("headless flush_audio -> []", headless.flush_audio() == [])
    check("legacy: default_vad accepts bytes", default_vad(b"\x00\x00"))
    check("legacy: energy_vad rejects silence",
          not energy_vad(_pcm16([0] * 1600)))
    check("legacy: energy_vad accepts tone", energy_vad(_pcm16([12000] * 800)))
    check("legacy: normalize_text collapses whitespace",
          normalize_text(" a \n b  ") == "a b")


def main() -> int:
    artifacts_before = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    data_before = sorted(p.name for p in DATA_DIR.iterdir() if p.is_file())
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        test_vad_segmentation()
        test_stream_and_whisper(tmp)
        test_context_and_mock()
    artifacts_after = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    data_after = sorted(p.name for p in DATA_DIR.iterdir() if p.is_file())
    check("artifacts dir untouched by tests",
          artifacts_before == artifacts_after,
          f"before {artifacts_before} after {artifacts_after}")
    check("data dir untouched by tests",
          data_before == data_after,
          f"before {data_before} after {data_after}")
    print(f"\nverify_live_asr PASSED — {_CHECKED[0]} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
