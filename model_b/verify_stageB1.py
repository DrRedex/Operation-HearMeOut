"""Stage B1 verification: Model B schema & utterance accumulation.

Exercises the Stage B1 contract end to end inside a
``tempfile.TemporaryDirectory()`` (the repo tree is only read):

1. vocabulary — ``labels.json`` loads by reference, ``IDLE`` maps to 0,
   there are strictly 66 active glosses (40 signs + ``A``–``Z``),
   corrupted files (wrong ``IDLE``
   id, wrong class count, broken inverse map) raise ``ValueError``, and
   the embedded fallback matches the real file exactly;
2. schema — ``ContextTurn`` / ``GestureToken`` / ``SLMInputPayload``
   validation bounds, deterministic compact ``to_user_prompt()`` JSON,
   Qwen3 ChatML rendering with the empty think-block prefill that
   disables thinking, and ``SLMOutput`` acceptance/rejection cases
   (think-block stripping, JSON, code fences, markdown, word budget);
3. accumulator — frame-exact idle-commit timing (0.70 s = 21 IDLE
   frames at 30 FPS), streak resets, ``max_utterance_len`` auto-commit,
   context capping at 3 turns, ``flush()`` / ``reset()``, duck-typed
   spotter wiring, and a real ``LiveSpotter`` integration over
   ``model_a/model_a.onnx`` (read-only).

Run from the repository root:

    python model_b/verify_stageB1.py
    # or
    python -m model_b.verify_stageB1
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.slm_schema import (
    ACTIVE_GLOSSES,
    ACTIVE_GLOSS_TUPLE,
    ContextTurn,
    EXPECTED_ACTIVE_COUNT,
    EXPECTED_NUM_CLASSES,
    FIRST_ACTIVE_GLOSS,
    GestureToken,
    IDLE_GLOSS,
    LAST_ACTIVE_GLOSS,
    LETTER_GLOSSES,
    MAX_CONTEXT_TURNS,
    MAX_GESTURES,
    MAX_SPOKEN_WORDS,
    MAX_TURN_CHARS,
    SLMInputPayload,
    SLMOutput,
    SLM_SYSTEM_PROMPT,
    THINK_CLOSE,
    THINK_OPEN,
    load_vocabulary,
    validate_label_map,
)
from model_b.utterance_buffer import UtteranceAccumulator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO_LABELS = ROOT / "model_a" / "labels.json"
REPO_ONNX = ROOT / "model_a" / "model_a.onnx"

CHECKS_PASSED = 0


def check(name: str) -> None:
    """Record one passing check with progress output (fail-fast runner)."""
    global CHECKS_PASSED
    CHECKS_PASSED += 1
    print(f"  [ok] {name}")


def expect_raises(exc_type, label, fn, *args, **kwargs) -> None:
    """Assert ``fn(*args, **kwargs)`` raises ``exc_type``."""
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} for {label}")


# ---------------------------------------------------------------------------
# Duck-typed spotter fakes (never touch Model A)
# ---------------------------------------------------------------------------


class ScriptedSpotter:
    """Minimal stand-in for ``LiveSpotter``: ``.step`` replays a script."""

    def __init__(self, events) -> None:
        self._events = list(events)
        self._cursor = 0
        self.resets = 0
        self.frames_seen = 0

    def step(self, frame):
        self.frames_seen += 1
        if self._cursor < len(self._events):
            event = self._events[self._cursor]
            self._cursor += 1
            return event
        return None

    def reset(self) -> None:
        self.resets += 1
        self._cursor = 0
        self.frames_seen = 0


class DebugDictSpotter:
    """Spotter whose ``step`` returns ``{"emitted_event": ...}`` dicts."""

    def __init__(self, events) -> None:
        self._inner = ScriptedSpotter(events)

    def step(self, frame):
        return {"emitted_event": self._inner.step(frame)}

    def reset(self) -> None:
        self._inner.reset()

    @property
    def frames_seen(self) -> int:
        return self._inner.frames_seen


class NoResetSpotter:
    """Spotter with only ``step`` — ``reset(reset_spotter=True)`` must cope."""

    def __init__(self) -> None:
        self._inner = ScriptedSpotter([])

    def step(self, frame):
        return self._inner.step(frame)


# ---------------------------------------------------------------------------
# 1. Vocabulary
# ---------------------------------------------------------------------------


def write_labels(tmp: Path, name: str, mutate=None) -> Path:
    """Copy the repo labels.json into tmp, optionally corrupted."""
    data = json.loads(REPO_LABELS.read_text(encoding="utf-8"))
    if mutate is not None:
        mutate(data)
    path = tmp / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_vocabulary(tmp: Path) -> None:
    """labels.json loads by reference: IDLE==0, 66 active glosses."""
    shutil.copy(REPO_LABELS, tmp / "labels.json")
    vocab = load_vocabulary(tmp / "labels.json")
    assert vocab.source == "labels.json"
    assert vocab.gloss_to_id[IDLE_GLOSS] == 0
    assert len(vocab.gloss_to_id) == EXPECTED_NUM_CLASSES
    assert len(vocab.active_glosses) == EXPECTED_ACTIVE_COUNT
    assert vocab.active_glosses[0] == FIRST_ACTIVE_GLOSS
    assert vocab.active_glosses[-1] == LAST_ACTIVE_GLOSS
    assert sorted(vocab.gloss_to_id.values()) == list(range(EXPECTED_NUM_CLASSES))
    assert vocab.gloss_to_id["A"] == 41 and vocab.gloss_to_id["Z"] == 66
    assert len(LETTER_GLOSSES) == 26
    for gloss, idx in vocab.gloss_to_id.items():
        assert vocab.id_to_gloss[idx] == gloss
    check("vocabulary: labels.json loads, IDLE==0, 66 active glosses")


def test_vocabulary_corruption(tmp: Path) -> None:
    """Corrupted label maps fail loudly (never silently patched)."""

    def corrupt_idle(data):
        data["label_to_id"]["IDLE"] = 7

    path = write_labels(tmp, "corrupt_idle.json", corrupt_idle)
    raw = json.loads(path.read_text(encoding="utf-8"))
    expect_raises(ValueError, "IDLE id != 0", validate_label_map, raw)
    expect_raises(ValueError, "corrupt file", load_vocabulary, path)

    def drop_one(data):
        data["label_to_id"].pop("WATER")
        data["id_to_label"].pop("25")

    path = write_labels(tmp, "dropped.json", drop_one)
    raw = json.loads(path.read_text(encoding="utf-8"))
    expect_raises(ValueError, "dropped-entry vocabulary", validate_label_map, raw)

    def break_inverse(data):
        data["id_to_label"]["5"] = "NOT_SORRY"

    path = write_labels(tmp, "inverse.json", break_inverse)
    raw = json.loads(path.read_text(encoding="utf-8"))
    expect_raises(ValueError, "broken inverse map", validate_label_map, raw)
    check("vocabulary: corrupted files raise ValueError")


def test_vocabulary_fallback(tmp: Path) -> None:
    """Embedded fallback matches labels.json and kicks in when unreachable."""
    import model_b.slm_schema as schema

    real = load_vocabulary(REPO_LABELS)
    # 1. The embedded map is an exact copy of the real file (drift guard).
    assert copy.deepcopy(schema._FALLBACK_LABEL_MAP) == json.loads(
        REPO_LABELS.read_text(encoding="utf-8")
    )
    # 2. With no reachable file at all, load_vocabulary uses the fallback.
    original_loader = schema.load_labels

    def unreachable() -> dict:
        raise FileNotFoundError("labels.json unreachable (test)")

    schema.load_labels = unreachable
    try:
        fallback = load_vocabulary(tmp / "does_not_exist.json")
    finally:
        schema.load_labels = original_loader
    assert fallback.source == "fallback"
    assert fallback.active_glosses == real.active_glosses
    assert fallback.gloss_to_id == real.gloss_to_id
    assert fallback.id_to_gloss == real.id_to_gloss
    assert fallback.gloss_to_id[IDLE_GLOSS] == 0
    assert ACTIVE_GLOSS_TUPLE == real.active_glosses
    assert ACTIVE_GLOSSES == frozenset(real.active_glosses)
    assert IDLE_GLOSS not in ACTIVE_GLOSSES
    check("vocabulary: embedded fallback matches labels.json exactly")


# ---------------------------------------------------------------------------
# 2. Schema
# ---------------------------------------------------------------------------


def test_context_turn() -> None:
    turn = ContextTurn(speaker="partner", text="  Hello there!  ")
    assert turn.text == "Hello there!"
    assert turn.speaker == "partner"
    assert ContextTurn(speaker="user", text="y" * MAX_TURN_CHARS).text == "y" * MAX_TURN_CHARS
    expect_raises(ValidationError, "empty text", ContextTurn, speaker="user", text="   ")
    expect_raises(
        ValidationError,
        "too-long text",
        ContextTurn,
        speaker="user",
        text="x" * (MAX_TURN_CHARS + 1),
    )
    expect_raises(ValidationError, "bad speaker", ContextTurn, speaker="system", text="hi")
    expect_raises(ValidationError, "cased speaker", ContextTurn, speaker="USER", text="hi")
    check("schema: ContextTurn trimming, bounds, speaker literal")


def test_gesture_token() -> None:
    token = GestureToken(gloss="HELLO", conf=0.93)
    assert token.conf == 0.93 and token.emg_grip is None
    assert GestureToken(gloss="WATER", conf=0.0, emg_grip=0.0).emg_grip == 0.0
    assert GestureToken(gloss="FOOD", conf=1.0, emg_grip=1.0).emg_grip == 1.0
    for grip in ("rest", "open", "pinch", "power"):
        assert GestureToken(gloss="HELP", conf=0.5, emg_grip=grip).emg_grip == grip
    expect_raises(ValidationError, "IDLE gloss", GestureToken, gloss=IDLE_GLOSS, conf=1.0)
    expect_raises(ValidationError, "unknown gloss", GestureToken, gloss="WAVE", conf=1.0)
    expect_raises(ValidationError, "lowercase gloss", GestureToken, gloss="hello", conf=1.0)
    expect_raises(ValidationError, "conf too low", GestureToken, gloss="HELLO", conf=-0.01)
    expect_raises(ValidationError, "conf too high", GestureToken, gloss="HELLO", conf=1.01)
    expect_raises(
        ValidationError,
        "grip out of range",
        GestureToken,
        gloss="HELLO",
        conf=0.5,
        emg_grip=1.5,
    )
    expect_raises(
        ValidationError,
        "grip bad name",
        GestureToken,
        gloss="HELLO",
        conf=0.5,
        emg_grip="wave",
    )
    check("schema: GestureToken gloss whitelist, conf bounds, emg_grip union")


def test_slm_input_payload() -> None:
    def payload(context_n, gesture_n):
        return SLMInputPayload(
            context=[
                ContextTurn(speaker="user", text=f"t{i}")
                for i in range(context_n)
            ],
            gestures=[
                GestureToken(gloss="HELLO", conf=0.9) for _ in range(gesture_n)
            ],
        )

    payload(0, 1)  # empty context is fine
    payload(MAX_CONTEXT_TURNS, MAX_GESTURES)  # exactly at the caps
    expect_raises(ValidationError, "no gestures", payload, 0, 0)
    expect_raises(ValidationError, "too many gestures", payload, 0, MAX_GESTURES + 1)
    expect_raises(ValidationError, "too much context", payload, MAX_CONTEXT_TURNS + 1, 1)
    check("schema: SLMInputPayload context/gesture bounds")


def test_user_prompt_determinism() -> None:
    tokens = [
        GestureToken(gloss="HELLO", conf=0.91),
        GestureToken(gloss="THANK_YOU", conf=0.84, emg_grip="pinch"),
    ]
    turns = [ContextTurn(speaker="partner", text="Hi there!")]
    a = SLMInputPayload(context=turns, gestures=tokens).to_user_prompt()
    b = SLMInputPayload(context=list(turns), gestures=list(tokens)).to_user_prompt()
    assert a == b
    assert ", " not in a and '": ' not in a  # compact separators
    assert a.startswith('{"context":') and '"gestures":' in a  # sorted keys
    assert "emg_grip" in a
    assert SLMInputPayload(
        gestures=[GestureToken(gloss="HELLO", conf=0.9)]
    ).to_user_prompt() == '{"context":[],"gestures":[{"conf":0.9,"gloss":"HELLO"}]}'
    assert json.loads(a)["gestures"][1]["emg_grip"] == "pinch"  # round-trips
    check("schema: to_user_prompt compact + deterministic JSON")


def test_chatml() -> None:
    p = SLMInputPayload(
        context=[
            ContextTurn(speaker="partner", text="Hi!"),
            ContextTurn(speaker="user", text="Need help"),
        ],
        gestures=[GestureToken(gloss="HELP", conf=0.88)],
    )
    prompt = p.to_chatml()
    assert prompt.startswith("<|im_start|>system\n")
    assert SLM_SYSTEM_PROMPT in prompt
    assert "<|im_start|>partner\nHi!<|im_end|>" in prompt
    assert "<|im_start|>user\n" + p.to_user_prompt() + "<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n\n")  # thinking disabled
    assert THINK_OPEN not in prompt and THINK_CLOSE not in prompt
    assert prompt.count("<|im_start|>") == 3 + len(p.context)

    with_target = p.to_chatml(target_response="I will call the doctor.")
    assert with_target.endswith(
        "<|im_start|>assistant\n\nI will call the doctor.<|im_end|>"
    )
    assert THINK_OPEN not in with_target

    think_target = p.to_chatml(
        target_response="I will call the doctor.",
        disable_thinking_prefill=False,
    )
    assert think_target.endswith(
        "<|im_start|>assistant\n"
        + THINK_OPEN
        + THINK_CLOSE
        + "I will call the doctor.<|im_end|>"
    )
    check("schema: ChatML tags + thinking-disabled prefill")


def test_slm_output_accepts() -> None:
    assert SLMOutput(text="Here you go.").text == "Here you go."
    think_wrapped = (
        "I should answer kindly."
        + THINK_OPEN
        + "...deciding tone..."
        + THINK_CLOSE
        + " Here you go."
    )
    assert (
        SLMOutput(text=think_wrapped).text == "I should answer kindly. Here you go."
    )
    assert SLMOutput(text="I hear you. I will call your doctor now.")
    assert SLMOutput(text="My bus leaves at 1.5 pm - I mean, at two.")
    words_25 = " ".join(f"word{i}" for i in range(MAX_SPOKEN_WORDS))
    assert len(SLMOutput(text=words_25).text.split()) == MAX_SPOKEN_WORDS
    check(f"schema: SLMOutput accepts spoken text (<= {MAX_SPOKEN_WORDS} words)")


def test_slm_output_rejects() -> None:
    twenty_six = " ".join(f"word{i}" for i in range(MAX_SPOKEN_WORDS + 1))
    bad_cases = [
        ("unclosed think", THINK_OPEN + "draft Here you go."),
        ("stray opener", THINK_OPEN + "a" + THINK_CLOSE + "b" + THINK_OPEN),
        ("stray closer", THINK_CLOSE + " Here you go."),
        ("think-only", THINK_OPEN + "..." + THINK_CLOSE),
        ("json object", '{"speech": "Here you go"}'),
        ("json array", '["HELLO", "THANK_YOU"]'),
        ("json string", '"Here you go."'),
        ("code fence", "```\nHere you go.\n```"),
        ("markdown bullet", "- Here you go."),
        ("markdown star bullet", "* Here you go."),
        ("markdown header", "## Here you go"),
        ("ordered list", "1. Here you go."),
        ("empty", ""),
        ("whitespace", "   \n\t "),
        ("over budget", twenty_six),
    ]
    for label, raw in bad_cases:
        expect_raises(ValidationError, label, SLMOutput, text=raw)
    check("schema: SLMOutput rejects think/JSON/fences/markdown/empty/overbudget")


def test_system_prompt() -> None:
    assert str(MAX_SPOKEN_WORDS) in SLM_SYSTEM_PROMPT
    assert "JSON" in SLM_SYSTEM_PROMPT
    assert "markdown" in SLM_SYSTEM_PROMPT
    assert "think" in SLM_SYSTEM_PROMPT.lower()  # forbids visible reasoning
    assert "spoken" in SLM_SYSTEM_PROMPT.lower()
    check("schema: SLM_SYSTEM_PROMPT covers word budget & forbidden formats")


# ---------------------------------------------------------------------------
# 3. UtteranceAccumulator
# ---------------------------------------------------------------------------


def test_accumulator_config() -> None:
    acc = UtteranceAccumulator()
    assert acc.idle_commit_frames == 21
    for seconds, frames in ((0.60, 18), (0.70, 21), (0.80, 24)):
        assert (
            UtteranceAccumulator(idle_commit_seconds=seconds).idle_commit_frames
            == frames
        )
    for bad in (0.0, 0.5, 0.59, 0.81, 0.90, 1.0):
        expect_raises(
            ValueError,
            f"idle_commit_seconds={bad}",
            UtteranceAccumulator,
            idle_commit_seconds=bad,
        )
    expect_raises(ValueError, "fps=0", UtteranceAccumulator, fps=0)
    expect_raises(
        ValueError, "max_utterance_len=0", UtteranceAccumulator, max_utterance_len=0
    )
    expect_raises(TypeError, "spotter without step", UtteranceAccumulator, spotter=object())
    check("accumulator: config bounds + 0.70s -> 21 frames @ 30fps")


def test_idle_commit_timing() -> None:
    """0.70 s of silence commits exactly on the 21st IDLE frame at 30 FPS."""
    acc = UtteranceAccumulator(fps=30.0, idle_commit_seconds=0.70)
    assert acc.push_observation("HELLO", conf=0.93) is None
    assert acc.pending_count == 1
    for i in range(20):
        assert acc.push_observation(IDLE_GLOSS) is None, f"idle frame {i}"
    assert acc.idle_streak == 20
    payload = acc.push_observation(IDLE_GLOSS)  # the 21st idle frame commits
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["HELLO"]
    assert payload.gestures[0].conf == 0.93
    assert payload.context == []
    assert acc.idle_streak == 0
    assert acc.pending_count == 0
    assert acc.commits == 1
    assert acc.last_payload is payload
    for _ in range(25):  # silence without gestures must never commit
        assert acc.push_observation(IDLE_GLOSS) is None
    assert acc.commits == 1
    check("accumulator: idle commit fires exactly on the 21st IDLE frame")


def test_streak_resets_on_new_gesture() -> None:
    acc = UtteranceAccumulator()
    acc.push_observation("HELLO", conf=0.9)
    for _ in range(10):
        assert acc.push_observation(IDLE_GLOSS) is None
    assert acc.idle_streak == 10
    assert acc.push_observation("THANK_YOU", conf=0.8) is None
    assert acc.idle_streak == 0
    payload = None
    for _ in range(21):
        payload = acc.push_observation(IDLE_GLOSS)
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["HELLO", "THANK_YOU"]
    check("accumulator: new gesture resets the idle streak")


def test_max_utterance_len_autocommit() -> None:
    acc = UtteranceAccumulator(max_utterance_len=3)
    assert acc.push_observation("WATER", conf=0.9) is None
    assert acc.push_observation("FOOD", conf=0.9) is None
    assert acc.idle_streak == 0
    payload = acc.push_observation("DOCTOR", conf=0.9)  # auto-commit, no silence
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["WATER", "FOOD", "DOCTOR"]
    assert acc.frames_seen == 3
    assert acc.commits == 1
    check("accumulator: max_utterance_len auto-commit without silence")


def test_letter_coalescing_on_flush() -> None:
    """Consecutive letter glosses coalesce into one SPELL: token on commit."""
    acc = UtteranceAccumulator()
    for gloss in ("NAME", "F", "A", "I", "Z"):
        assert acc.push_observation(gloss, conf=0.8) is None
    # The raw buffer keeps emitted tokens untouched...
    assert [g.gloss for g in acc.buffer] == ["NAME", "F", "A", "I", "Z"]
    assert acc.pending_count == 5
    # ...but the committed payload coalesces the letter run.
    payload = acc.flush()
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["NAME", "SPELL:F-A-I-Z"]
    assert 0.0 <= payload.gestures[1].conf <= 1.0
    assert acc.pending_count == 0
    check("accumulator: NAME,F,A,I,Z -> NAME, SPELL:F-A-I-Z")


def test_letter_coalescing_mixed_signs() -> None:
    """Signs stay whole-word; only consecutive letter runs are folded."""
    acc = UtteranceAccumulator()
    for gloss in ("HELLO", "F", "A", "I", "Z", "THANK_YOU"):
        acc.push_observation(gloss, conf=0.85)
    payload = acc.flush()
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == [
        "HELLO", "SPELL:F-A-I-Z", "THANK_YOU",
    ]
    check("accumulator: mixed signs + spelling stay ordered")


def test_letter_coalescing_boundaries() -> None:
    """Open letter runs flush cleanly on commit paths (flush/idle/max_len)."""
    # (a) explicit flush with a trailing open run
    acc = UtteranceAccumulator()
    for gloss in ("WATER", "H", "E", "L", "L", "O"):
        acc.push_observation(gloss, conf=0.9)
    payload = acc.flush()
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["WATER", "SPELL:H-E-L-L-O"]

    # (b) idle-commit with a trailing open run
    acc = UtteranceAccumulator()
    for gloss in ("PLEASE", "J", "A", "N", "E"):
        acc.push_observation(gloss, conf=0.9)
    payload = None
    for _ in range(21):
        payload = acc.push_observation(IDLE_GLOSS)
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["PLEASE", "SPELL:J-A-N-E"]

    # (c) max_utterance_len auto-commit mid-run folds the partial run
    acc = UtteranceAccumulator(max_utterance_len=5)
    payload = None
    for i, gloss in enumerate(("S", "A", "M", "U", "E", "L")):
        res = acc.push_observation(gloss, conf=0.9)
        if i == 4:  # S,A,M,U,E -> auto-commit at the 5th gesture
            payload = res
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["SPELL:S-A-M-U-E"]

    # (d) a lone letter becomes SPELL:X (unambiguous spelled form)
    acc = UtteranceAccumulator()
    acc.push_observation("H", conf=0.9)
    payload = acc.flush()
    assert payload is not None
    assert [g.gloss for g in payload.gestures] == ["SPELL:H"]
    check("accumulator: letter runs flush on flush/idle/max_len; lone letter spelled")


def test_spell_tokens_schema() -> None:
    """SPELL: tokens validate; malformed ones are rejected."""
    tok = GestureToken(gloss="SPELL:F-A-I-Z", conf=0.82)
    assert tok.gloss == "SPELL:F-A-I-Z"
    assert GestureToken(gloss="SPELL:H", conf=0.9).gloss == "SPELL:H"
    # Letter glosses are normal active glosses now.
    assert GestureToken(gloss="A", conf=0.9).gloss == "A"
    assert GestureToken(gloss="Z", conf=0.9).gloss == "Z"
    for bad in ("SPELL:", "SPELL:F-AI-Z", "SPELL:1-A", "SPELL:FAIZ",
                "spell:F-A-I-Z", "SPELL:F-"):
        expect_raises(
            ValidationError, f"malformed spelled token {bad!r}",
            GestureToken, gloss=bad, conf=0.9,
        )
    check("schema: SPELL tokens accepted, malformed spelled tokens rejected")


def test_context_window_capping() -> None:
    acc = UtteranceAccumulator()
    for i in range(5):
        acc.append_context("partner" if i % 2 == 0 else "user", f"turn {i}")
    assert acc.push_observation("HELP", conf=0.87) is None
    payload = None
    for _ in range(21):
        payload = acc.push_observation(IDLE_GLOSS)
    assert payload is not None
    assert len(payload.context) == MAX_CONTEXT_TURNS
    assert [t.text for t in payload.context] == ["turn 2", "turn 3", "turn 4"]
    assert [t.speaker for t in payload.context] == ["partner", "user", "partner"]
    assert [g.gloss for g in payload.gestures] == ["HELP"]
    check("accumulator: payload context capped to last 3 turns")


def test_flush() -> None:
    acc = UtteranceAccumulator()
    assert acc.flush() is None  # nothing buffered
    acc.push_observation("PLEASE", conf=0.9)
    acc.push_observation("WATER", conf=0.8)
    ctx = [
        ContextTurn(speaker="user", text="I am thirsty"),
        ContextTurn(speaker="partner", text="Sure"),
        ContextTurn(speaker="user", text="Thanks"),
        ContextTurn(speaker="partner", text="Of course"),
    ]
    payload = acc.flush(context=ctx)
    assert payload is not None
    assert [t.text for t in payload.context] == ["Sure", "Thanks", "Of course"]
    assert [g.gloss for g in payload.gestures] == ["PLEASE", "WATER"]
    assert acc.flush() is None  # buffer drained
    assert acc.pending_count == 0
    check("accumulator: flush() commits immediately and trims context")


def test_reset() -> None:
    spotter = ScriptedSpotter([])
    acc = UtteranceAccumulator(spotter=spotter)
    acc.append_context("partner", "Hello there")
    acc.push_observation("HELLO", conf=0.9)
    acc.push_observation(IDLE_GLOSS)
    acc.reset(reset_spotter=True)
    assert acc.pending_count == 0
    assert acc.idle_streak == 0
    assert acc.frames_seen == 0
    assert acc.last_payload is None
    assert spotter.resets == 1
    assert len(acc.context) == 1  # dialogue memory persists across resets
    acc2 = UtteranceAccumulator(spotter=NoResetSpotter())
    acc2.push_observation("HELLO", conf=0.9)
    acc2.reset(reset_spotter=True)  # spotter without .reset() must not break
    check("accumulator: reset clears utterance state, preserves context")


def test_duck_typed_spotter_step() -> None:
    events = [SimpleNamespace(gloss="HELLO", conf=0.88)] + [None] * 30
    spotter = ScriptedSpotter(events)
    acc = UtteranceAccumulator(spotter=spotter, fps=30.0)
    committed = None
    commit_frame = None
    for i in range(31):
        result = acc.step(f"frame-{i}")
        if result is not None and commit_frame is None:
            committed = result
            commit_frame = i
    assert spotter.frames_seen == 31
    assert acc.frames_seen == 31
    assert committed is not None  # commit lands on the 21st silent frame
    assert commit_frame == 21
    assert [g.gloss for g in committed.gestures] == ["HELLO"]
    assert acc.commits == 1
    check("accumulator: duck-typed spotter.step() wiring + commit timing")


def test_debug_dict_spotter() -> None:
    events = [SimpleNamespace(gloss="THANK_YOU", conf=0.77)] + [None] * 25
    spotter = DebugDictSpotter(events)
    acc = UtteranceAccumulator(spotter=spotter)
    committed = None
    commit_frame = None
    for i in range(26):
        result = acc.step({"opaque": i})
        if result is not None and commit_frame is None:
            committed = result
            commit_frame = i
    assert committed is not None
    assert commit_frame == 21
    assert [g.gloss for g in committed.gestures] == ["THANK_YOU"]
    assert acc.commits == 1
    check("accumulator: debug dicts unwrapped via emitted_event")


def test_no_spotter_and_bad_gloss() -> None:
    acc = UtteranceAccumulator()
    expect_raises(RuntimeError, "step without spotter", acc.step, "frame")
    expect_raises(ValidationError, "unknown gloss", acc.push_observation, "WAVE")
    assert acc.push_observation(IDLE_GLOSS) is None  # idle frames are valid
    assert acc.idle_streak == 1
    check("accumulator: RuntimeError without spotter; gloss validation on push")


def test_on_utterance_callback() -> None:
    seen = []
    acc = UtteranceAccumulator(on_utterance=seen.append)
    acc.push_observation("HELP", conf=0.9)
    for _ in range(21):
        acc.push_observation(IDLE_GLOSS)
    assert len(seen) == 1
    assert isinstance(seen[0], SLMInputPayload)
    assert [g.gloss for g in seen[0].gestures] == ["HELP"]
    assert seen[0] is acc.last_payload
    check("accumulator: on_utterance callback receives committed payload")


def test_live_spotter_integration() -> None:
    """Real Model A engine (read-only) through the duck-typed wrapper.

    Zero-feature frames classify as IDLE, so 40 fed frames must produce
    no emissions and no commit; ``reset`` must pass through to Model A.
    """
    from model_a.live_spotter import LiveSpotter  # heavy import kept local

    assert REPO_ONNX.is_file(), f"missing {REPO_ONNX}"
    spotter = LiveSpotter(onnx_path=REPO_ONNX, labels_path=REPO_LABELS)
    acc = UtteranceAccumulator(spotter=spotter, fps=30.0)
    zero_frame = np.zeros(104, dtype=np.float32)
    for _ in range(40):
        assert acc.step(zero_frame) is None  # silence: no events, no commit
    assert acc.pending_count == 0
    assert acc.frames_seen == 40
    assert spotter.frames_seen == 40
    acc.reset(reset_spotter=True)  # reset passes through to Model A
    assert spotter.frames_seen == 0
    assert acc.frames_seen == 0
    check("accumulator: real LiveSpotter integration (40 idle frames, reset)")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main() -> int:
    print("=" * 72)
    print("Stage B1 verification — Model B schema & utterance accumulation")
    print("=" * 72)
    with tempfile.TemporaryDirectory(prefix="stage_b1_") as tmp_name:
        tmp = Path(tmp_name)
        print("[1/3] vocabulary (labels.json by reference + fallback)")
        test_vocabulary(tmp)
        test_vocabulary_corruption(tmp)
        test_vocabulary_fallback(tmp)
        print("[2/3] schema (payloads, ChatML, spoken-output validation)")
        test_context_turn()
        test_gesture_token()
        test_slm_input_payload()
        test_user_prompt_determinism()
        test_chatml()
        test_slm_output_accepts()
        test_slm_output_rejects()
        test_system_prompt()
        print("[3/3] utterance accumulator (timing, caps, wiring, Model A)")
        test_accumulator_config()
        test_idle_commit_timing()
        test_streak_resets_on_new_gesture()
        test_max_utterance_len_autocommit()
        test_context_window_capping()
        test_flush()
        test_reset()
        test_duck_typed_spotter_step()
        test_debug_dict_spotter()
        test_no_spotter_and_bad_gloss()
        test_on_utterance_callback()
        test_live_spotter_integration()
    print("-" * 72)
    print(f"ALL {CHECKS_PASSED} CHECKS PASSED — Stage B1 complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
