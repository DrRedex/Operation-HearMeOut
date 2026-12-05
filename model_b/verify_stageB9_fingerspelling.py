"""Stage B9 verification: A–Z fingerspelling end-to-end (Model A + Model B).

Self-contained acceptance suite for the 67-class fingerspelling build.
Everything that needs a write target (a temporary 67-class ONNX graph, a
generated synthetic dataset, ...) is created inside one
``tempfile.TemporaryDirectory()``; the repo tree itself — checkpoints,
``model_b/data/*``, GGUF/SHA-256 artifacts — is only ever **read**, and
the suite snapshots every watched directory before/after to prove it.

Sections:

1. **67-class vocabulary & model parity** — ``model_a/labels.json`` holds
   exactly 67 classes (``0`` = ``IDLE``, ``1..40`` = the original core
   signs unchanged, ``41..66`` = ``"A".."Z"`` in order);
   ``SignSpotterBiGRU`` resolves ``num_classes`` dynamically, a
   ``(2, 30, 104)`` float32 window maps to finite ``(2, 67)`` logits, and
   the parameter count stays far below the 500 K budget.

2. **Rapid fingerspelling & double-letter debouncing** — ``LiveSpotter``
   driven against a temporary 67-class ONNX selector graph: whole-word
   signs keep the 15-frame cooldown + ``rearm_on_idle`` latch, letters use
   a 7-frame (6–8) cooldown and re-emit identical consecutive letters
   (``H``,``E``,``L``,``L``,``O`` -> ``HELLO``) with **no** IDLE gap.

3. **Letter-sequence coalescing & schema validation** —
   ``UtteranceAccumulator`` folds consecutive letter glosses into one
   ``SPELL:`` token (``['MY','NAME','F','A','I','Z']`` ->
   ``['MY','NAME','SPELL:F-A-I-Z']`` at the pure-coalescing level; the
   live pipeline is exercised with real vocabulary glosses), plus mixed
   utterances, boundary flushing, and ``slm_schema`` validation / prompt
   rules (< 25 words, no think tags).

4. **Synthetic dataset & letter-noise integrity** — ``generate_dataset``
   + ``NoiseInjector`` produce valid ``SPELL:`` examples and the three
   letter corruptions (middle-letter drop, duplicated letter, confusable
   handshape swap ``M``/``N`` and ``A``/``S``), all inside the temp dir.

Run from the repository root:

    python model_b/verify_stageB9_fingerspelling.py
    # or
    python -m model_b.verify_stageB9_fingerspelling
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
REPO_LABELS = ROOT / "model_a" / "labels.json"
ONNX_CANDIDATES = ROOT / "model_a" / "model_a.onnx"  # read-only, legacy 41-class

from model_a.model import (
    PARAM_BUDGET,
    SignSpotterBiGRU,
    build_model_a,
    count_parameters,
    default_num_classes,
)
from model_b.slm_schema import (
    ACTIVE_GLOSSES,
    EXPECTED_ACTIVE_COUNT,
    EXPECTED_NUM_CLASSES,
    GestureToken,
    IDLE_GLOSS,
    LETTER_GLOSSES,
    MAX_SPOKEN_WORDS,
    SLMInputPayload,
    SLMOutput,
    SLM_SYSTEM_PROMPT,
    SPELL_TOKEN_PREFIX,
    THINK_CLOSE,
    THINK_OPEN,
    THINKING_DISABLED_PREFILL,
    is_letter_gloss,
    load_vocabulary,
    make_spelled_token,
    validate_label_map,
)
from model_b.utterance_buffer import UtteranceAccumulator, _coalesce_gesture_list

_CHECKED: int = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result (fail-fast, mirrors verify_stageB8)."""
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
# Watchdog: prove the repo is never written during the suite
# ---------------------------------------------------------------------------
WATCH_REPO_DIRS: tuple[tuple[Path, str], ...] = (
    (ROOT / "model_a" / "checkpoints", "model_a/checkpoints"),
    (ROOT / "model_b" / "checkpoints", "model_b/checkpoints"),
    (ROOT / "model_b" / "data", "model_b/data"),
    (ROOT / "model_b" / "artifacts", "model_b/artifacts"),
)
WATCH_REPO_FILES: tuple[Path, ...] = (
    ROOT / "model_a" / "labels.json",
    ROOT / "model_a" / "model_a.onnx",
    ROOT / "model_a" / "model_a_calibrated.onnx",
)


def _snapshot() -> dict[str, list[tuple[str, int, int]]]:
    snap: dict[str, list[tuple[str, int, int]]] = {}
    for path, label in WATCH_REPO_DIRS:
        entries: list[tuple[str, int, int]] = []
        if path.is_dir():
            for f in sorted(path.rglob("*")):
                if f.is_file():
                    entries.append((f.relative_to(path).as_posix(), f.stat().st_size, f.stat().st_mtime_ns))
        snap[label] = entries
    file_entries: list[tuple[str, int, int]] = []
    for f in WATCH_REPO_FILES:
        if f.is_file():
            file_entries.append((f.name, f.stat().st_size, f.stat().st_mtime_ns))
    snap["model_a/@files"] = file_entries
    return snap


def _assert_snapshot(snap_before: dict[str, list[tuple[str, int, int]]]) -> None:
    snap_after = _snapshot()
    for label, before in snap_before.items():
        check(f"repo untouched: {label}", snap_after.get(label) == before,
              f"{len(before)} files, sizes+mtimes identical")


# ---------------------------------------------------------------------------
# 1. 67-class vocabulary & model parity
# ---------------------------------------------------------------------------

# The original 40 core signs (ids 1..40) frozen from the pre-A..Z vocabulary.
CORE_SIGNS_1_40: tuple[str, ...] = (
    "HELLO", "GOODBYE", "PLEASE", "THANK_YOU", "SORRY",
    "YES", "NO", "HELP", "STOP", "WAIT",
    "MORE", "FINISHED", "WANT", "NEED", "LIKE",
    "DONT_LIKE", "GOOD", "BAD", "HAPPY", "SAD",
    "PAIN", "TIRED", "HUNGRY", "THIRSTY", "WATER",
    "FOOD", "BATHROOM", "HOME", "WORK", "SCHOOL",
    "DOCTOR", "EMERGENCY", "CALL", "NAME", "WHAT",
    "WHERE", "WHEN", "WHO", "HOW", "UNDERSTAND",
)


def test_vocabulary_and_model_parity() -> None:
    print("\n[1] 67-class vocabulary & model parity")

    raw = json.loads(REPO_LABELS.read_text(encoding="utf-8"))
    label_to_id = raw["label_to_id"]
    id_to_label = raw["id_to_label"]
    check("labels.json has exactly 67 classes", len(label_to_id) == 67,
          f"len={len(label_to_id)}")
    check("id_to_label mirrors label_to_id, ids 0..66",
          len(id_to_label) == 67
          and set(int(k) for k in id_to_label) == set(range(67))
          and all(id_to_label[str(v)] == k for k, v in label_to_id.items()))
    check("IDLE -> 0", label_to_id.get("IDLE") == 0)
    # ids 1..40: original core signs, unchanged order
    ids_1_40 = [label_to_id[s] for s in CORE_SIGNS_1_40]
    check("signs 1..40 unchanged (exact set+order)",
          ids_1_40 == list(range(1, 41)))
    # ids 41..66: A..Z in alphabetical order
    letters_at_41_66 = [label_to_id[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    check("A..Z at ids 41..66 in order",
          letters_at_41_66 == list(range(41, 67)),
          f"{dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', letters_at_41_66))}")
    check("vocabulary contiguous 0..66",
          sorted(label_to_id.values()) == list(range(67)))

    # slm_schema's label-map validator accepts the file (contract parity).
    validate_label_map(raw)
    check("validate_label_map accepts labels.json", True)
    check("schema constants", EXPECTED_NUM_CLASSES == 67 and EXPECTED_ACTIVE_COUNT == 66)
    vocab = load_vocabulary(preferred_path=REPO_LABELS)
    check("load_vocabulary: 66 active glosses (40 signs + A..Z)",
          len(vocab.active_glosses) == 66
          and set(LETTER_GLOSSES) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
          and all(is_letter_gloss(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    check("ACTIVE_GLOSSES excludes IDLE, includes Z", "Z" in ACTIVE_GLOSSES and IDLE_GLOSS not in ACTIVE_GLOSSES)

    # Model A parity: dynamic num_classes from labels.json.
    check("default_num_classes() == 67 (read from labels.json)",
          default_num_classes() == 67)
    model = SignSpotterBiGRU()  # resolves num_classes dynamically
    check("SignSpotterBiGRU() num_classes == 67", model.num_classes == 67)
    n_params = count_parameters(model)
    check("parameter count < 500,000",
          n_params["total"] < PARAM_BUDGET and n_params["trainable"] < PARAM_BUDGET,
          f"total={n_params['total']:,} trainable={n_params['trainable']:,}")
    check("trainable param count printed for the record",
          n_params["trainable"] == 375_923, f"{n_params['trainable']:,}")
    build_model_a(67)  # raises if the 500 K budget guard trips
    check("build_model_a(67) passes the parameter-budget guard", True)

    x = np.random.default_rng(0).standard_normal((2, 30, 104)).astype(np.float32)
    import torch
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
    check("forward (2, 30, 104) float32 -> (2, 67)", tuple(logits.shape) == (2, 67))
    check("forward logits finite", bool(torch.isfinite(logits).all()))
    check("forward dtype float32", logits.dtype == torch.float32)


# ---------------------------------------------------------------------------
# 2. Rapid fingerspelling & double-letter debouncing (LiveSpotter)
# ---------------------------------------------------------------------------

SPOTTER_M: float = 6.0  # logit magnitude -> softmax conf ~0.86 for a selected class
SPOTTER_LOW_SCALE: float = 0.15  # -> conf ~0.04 (< 0.75 threshold)


def _selector_frame(class_id: int, scale: float = 1.0) -> np.ndarray:
    """One (104,) float32 frame steering the selector ONNX (per-frame).

    Feature channel ``class_id`` (0..66, 0 == IDLE) is set to ``scale``:
    the last-frame selector reads that channel and emits
    ``logits[class_id] = SPOTTER_M * scale`` so argmax/confidence are
    controlled frame-by-frame, independent of window history.
    """
    frame = np.zeros((104,), dtype=np.float32)
    if class_id != 0:
        frame[class_id] = scale
    return frame


def _selector_onnx(path: Path) -> None:
    """Export a minimal 67-class ``(1, 30, 104) -> (1, 67)`` ONNX graph.

    ``logits = W @ x[:, -1, :]`` with ``W[c, c] = SPOTTER_M`` — the graph
    classifies by the *last frame's* control channel. It exercises the
    real ``LiveSpotter`` path (ring buffer, chronological window,
    ``session.run``, softmax, 4-stage debounce) with a crisp per-frame
    ground-truth, without requiring a trained 67-class checkpoint.
    """
    import torch
    from torch import nn

    class _LastFrameSelector(nn.Module):
        def __init__(self, num_classes: int, in_features: int, m: float) -> None:
            super().__init__()
            self.linear = nn.Linear(in_features, num_classes, bias=False)
            with torch.no_grad():
                self.linear.weight.zero_()
                for c in range(num_classes):
                    self.linear.weight[c, c] = m

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x[:, -1, :])  # (B, C)

    net = _LastFrameSelector(67, 104, SPOTTER_M).eval()
    dummy = torch.zeros((1, 30, 104), dtype=torch.float32)
    torch.onnx.export(
        net, dummy, str(path),
        input_names=["input"], output_names=["output"],
        opset_version=17,
    )


def _run_script(spotter, script: list[tuple[int, int, float]]) -> list:
    """Feed a script of ``(class_id, n_frames, scale)`` runs; return events."""
    from model_a.live_spotter import LiveSpotter
    assert isinstance(spotter, LiveSpotter)
    for class_id, n, scale in script:
        frame = _selector_frame(class_id, scale)
        for _ in range(n):
            spotter.process_frame(frame)
    return spotter.events


def test_debounce_fingerspelling(tmp: Path) -> None:
    print("\n[2] rapid fingerspelling & double-letter debouncing (LiveSpotter)")

    from model_a.live_spotter import LiveSpotter, SpotterConfig
    onnx_path = tmp / "selector.onnx"
    _selector_onnx(onnx_path)
    cfg = SpotterConfig()
    check("word cooldown == 15 frames, letter cooldown == 7 (in 6..8)",
          cfg.cooldown_frames == 15 and 6 <= cfg.letter_cooldown_frames <= 8
          and cfg.letter_cooldown_frames == 7)
    check("conf_threshold == 0.75, min_streak == 4, rearm_on_idle True",
          cfg.conf_threshold == 0.75 and cfg.min_streak == 4 and cfg.rearm_on_idle)

    spotter = LiveSpotter(onnx_path=onnx_path, labels_path=REPO_LABELS, config=cfg)
    check("letter ids resolved dynamically = 41..66",
          spotter._letter_label_ids == frozenset(range(41, 67)),
          f"{sorted(spotter._letter_label_ids)}")
    check("letter glosses = A..Z",
          spotter._letter_glosses == frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    spotter.reset()

    # -- HELLO: H,E,L,L,O with no IDLE between letters --------------------
    # Each letter run is 8 frames: >= min_streak (4) so it fires exactly
    # once, and < 11 so the 7-frame letter cooldown does not elapse inside
    # a single run (which would re-fire the same letter). The two adjacent
    # L runs merge into one streak and re-fire exactly 7 frames later,
    # proving double-letter re-emission with no IDLE gap.
    events = _run_script(spotter, [
        (0, 30, 1.0),   # priming IDLE
        (48, 8, 1.0),   # H
        (45, 8, 1.0),   # E
        (52, 8, 1.0),   # L (first)
        (52, 8, 1.0),   # L (second, contiguous run)
        (55, 8, 1.0),   # O
    ])
    glosses = [e.gloss for e in events]
    check("HELLO emitted as [H, E, L, L, O] with no IDLE gaps",
          glosses == ["H", "E", "L", "L", "O"], f"{glosses}")
    gaps = [b.frame_idx - a.frame_idx for a, b in zip(events, events[1:])]
    check("all inter-letter gaps >= letter cooldown (7)",
          all(g >= 7 for g in gaps), f"gaps={gaps}")
    check("double-L re-emits at exactly letter cooldown (7 frames)",
          gaps[2] == 7, f"L->L gap={gaps[2]}")
    check("no IDLE event ever emitted", all(e.gloss != "IDLE" for e in events))
    check("all letter events are single-letter glosses",
          all(is_letter_gloss(e.gloss) for e in events))
    print(f"  HELLO event frames: {[(e.gloss, e.frame_idx) for e in events]}")

    # -- low-confidence rejection (< 0.75) ---------------------------------
    spotter.reset()
    events = _run_script(spotter, [
        (0, 30, 1.0),
        (48, 12, SPOTTER_LOW_SCALE),  # H, conf ~0.04 < 0.75
    ])
    check("low-confidence letter run (< 0.75) emits nothing",
          events == [], f"{[e.gloss for e in events]}")

    # -- short-streak rejection (< min_streak) -----------------------------
    spotter.reset()
    events = _run_script(spotter, [
        (0, 30, 1.0),
        (48, 3, 1.0),   # H x3: streak 3 < min_streak 4
        (45, 8, 1.0),   # E x8: resets the H streak
    ])
    check("short letter streak (< 4) rejected, no H emitted",
          [e.gloss for e in events] == ["E"], f"{[e.gloss for e in events]}")

    # -- whole-word 15-frame cooldown + rearm_on_idle latch ------------------
    # class id 1 == HELLO (labels.json), used here as the "whole-word" probe
    # gloss; the debounce path is gloss-agnostic for any non-letter sign.
    spotter.reset()
    events = _run_script(spotter, [
        (0, 30, 1.0),   # priming IDLE
        (1, 24, 1.0),   # HELLO held > 0.5 s (fires once, then latch blocks)
        (0, 21, 1.0),   # IDLE gap clears the latch
        (1, 24, 1.0),   # HELLO again
    ])
    check("whole-word HELLO fires once per hold (rearm latch)",
          [e.gloss for e in events] == ["HELLO", "HELLO"],
          f"{[e.gloss for e in events]}")
    w1, w2 = events[0], events[1]
    check("second HELLO requires an IDLE reset (rearm_on_idle)",
          w2.frame_idx - w1.frame_idx > 21, f"gap={w2.frame_idx - w1.frame_idx}")

    # -- letter path ignores the whole-word latch ---------------------------
    spotter.reset()
    events = _run_script(spotter, [
        (0, 30, 1.0),
        (1, 24, 1.0),   # HELLO fires @streak 4, latched_gloss=HELLO
        (48, 8, 1.0),   # H immediately after, NO idle: must still fire
    ])
    check("letter fires while a whole-word sign is latched (no IDLE needed)",
          [e.gloss for e in events] == ["HELLO", "H"],
          f"{[e.gloss for e in events]}")


# ---------------------------------------------------------------------------
# 3. Letter-sequence coalescing & schema validation
# ---------------------------------------------------------------------------

_IDLE_FRAMES = 21  # default idle_commit_seconds 0.70 s @ 30 fps


def test_coalescing_and_schema(tmp: Path) -> None:
    print("\n[3] letter-sequence coalescing & schema validation")

    # -- pure coalescing contract (brief example, incl. a non-vocab 'MY') ---
    # 'MY' is intentionally not part of the 67-gloss vocabulary (GestureToken
    # rejects it), so we exercise the coalescing *function* with unvalidated
    # tokens to prove the exact ['MY','NAME',...] -> ['MY','NAME','SPELL:...']
    # folding rule the brief specifies; end-to-end runs below use real glosses.
    duck = [GestureToken.model_construct(gloss=g, conf=0.9)
            for g in ("MY", "NAME", "F", "A", "I", "Z")]
    coalesced = _coalesce_gesture_list(duck)
    check("coalesce ['MY','NAME','F','A','I','Z'] -> ['MY','NAME','SPELL:F-A-I-Z']",
          [t.gloss for t in coalesced] == ["MY", "NAME", "SPELL:F-A-I-Z"],
          f"{[t.gloss for t in coalesced]}")
    check("spelled token folds letter confidences to a mean",
          abs(coalesced[-1].conf - 0.9) < 1e-9)

    # -- live pipeline with real vocabulary ---------------------------------
    acc = UtteranceAccumulator()
    for g in ("HELLO", "NAME", "F", "A", "I", "Z"):
        acc.push_observation(g, conf=0.92)
    payload = acc.flush()
    assert payload is not None
    check("live coalesce HELLO NAME F A I Z -> [HELLO, NAME, SPELL:F-A-I-Z]",
          [t.gloss for t in payload.gestures] == ["HELLO", "NAME", "SPELL:F-A-I-Z"],
          f"{[t.gloss for t in payload.gestures]}")

    # -- mixed sign + spelling utterance ------------------------------------
    acc2 = UtteranceAccumulator()
    for g in ("WANT", "FOOD", "L", "A", "T", "T", "E"):
        acc2.push_observation(g, conf=0.9)
    p2 = acc2.flush()
    assert p2 is not None
    check("mixed sign+spelling: [WANT, FOOD, SPELL:L-A-T-T-E]",
          [t.gloss for t in p2.gestures] == ["WANT", "FOOD", "SPELL:L-A-T-T-E"],
          f"{[t.gloss for t in p2.gestures]}")

    # -- boundary flushing & IDLE commit ------------------------------------
    acc3 = UtteranceAccumulator()
    acc3.push_observation("F", conf=0.9)
    acc3.push_observation("A", conf=0.9)
    p3 = acc3.flush()
    assert p3 is not None
    check("boundary flush of a short letter run -> SPELL:F-A",
          [t.gloss for t in p3.gestures] == ["SPELL:F-A"])
    check("flush on empty buffer returns None", UtteranceAccumulator().flush() is None)

    acc4 = UtteranceAccumulator()
    for g in ("N", "O", "A", "H"):
        acc4.push_observation(g, conf=0.9)
    p4 = None
    for _ in range(_IDLE_FRAMES + 1):
        p4 = acc4.push_observation("IDLE")
        if p4 is not None:
            break  # committed on the 21st idle frame; stop before a
                   # trailing None from the next idle overwrites p4
    check("21-frame IDLE commit coalesces letters", p4 is not None)
    assert p4 is not None
    check("IDLE-committed spelled token == SPELL:N-O-A-H",
          [t.gloss for t in p4.gestures] == ["SPELL:N-O-A-H"])

    # -- max_utterance_len auto-commit + reset semantics --------------------
    acc6 = UtteranceAccumulator(max_utterance_len=5)
    for g, conf in (("F", 0.9), ("A", 0.9), ("I", 0.9), ("Z", 0.9), ("GOODBYE", 0.9)):
        acc6.push_observation(g, conf=conf)
    p6 = acc6.last_payload
    check("max_utterance_len auto-commit coalesces head letters",
          p6 is not None and [t.gloss for t in p6.gestures] == ["SPELL:F-A-I-Z", "GOODBYE"],
          f"{None if p6 is None else [t.gloss for t in p6.gestures]}")

    acc7 = UtteranceAccumulator()
    acc7.push_observation("F", conf=0.9)
    acc7.push_observation("A", conf=0.9)
    acc7.reset()
    check("reset clears the pending letter run", acc7.pending_count == 0 and acc7.flush() is None)

    # -- schema: SPELL token validation ------------------------------------
    tok = GestureToken(gloss="SPELL:F-A-I-Z", conf=0.9)
    check("GestureToken accepts SPELL:F-A-I-Z", tok.gloss == "SPELL:F-A-I-Z")
    raises(ValueError, GestureToken, gloss="SPELL:", conf=0.9)
    raises(ValueError, GestureToken, gloss="SPELL:F-AI-Z", conf=0.9)
    raises(ValueError, GestureToken, gloss="SPELL:1-A", conf=0.9)
    raises(ValueError, GestureToken, gloss="spell:f-a-i-z", conf=0.9)
    raises(ValueError, GestureToken, gloss="SPELL:F-", conf=0.9)
    raises(ValueError, GestureToken, gloss="IDLE", conf=0.9)
    check("make_spelled_token('FAIZ') == 'SPELL:F-A-I-Z'",
          make_spelled_token("FAIZ") == "SPELL:F-A-I-Z")

    # -- schema: spoken-output & prompt rules --------------------------------
    spoken = SLMOutput(text="Hello, my name is Faiz.")
    check("SLMOutput accepts <25-word spoken text", spoken.text == "Hello, my name is Faiz.")
    check("MAX_SPOKEN_WORDS == 25", MAX_SPOKEN_WORDS == 25)
    raises(ValueError, SLMOutput, text=" ".join(["word"] * 26))
    raises(ValueError, SLMOutput, text=f"{THINK_OPEN}unclosed block")
    stripped = SLMOutput(text=f"{THINK_OPEN}think{THINK_CLOSE} My name is Faiz.")
    check("closed think block stripped", stripped.text == "My name is Faiz.")
    check("system prompt grounds SPELL: fingerspelling handling",
          "SPELL:" in SLM_SYSTEM_PROMPT and str(MAX_SPOKEN_WORDS) in SLM_SYSTEM_PROMPT)
    check("system prompt forbids think tags", "thinking" in SLM_SYSTEM_PROMPT.lower()
          or "explanation" in SLM_SYSTEM_PROMPT.lower())
    chatml = SLMInputPayload(
        context=[],
        gestures=[GestureToken(gloss="SPELL:F-A-I-Z", conf=0.9)],
    ).to_chatml(target_response="My name is Faiz.", disable_thinking_prefill=True)
    check("ChatML with spelled token uses thinking-disabled prefill",
          THINKING_DISABLED_PREFILL in chatml and THINK_OPEN not in chatml and THINK_CLOSE not in chatml)


# ---------------------------------------------------------------------------
# 4. Synthetic dataset & letter-noise integrity
# ---------------------------------------------------------------------------

def test_dataset_and_letter_noise(tmp: Path) -> None:
    print("\n[4] synthetic dataset & letter-noise integrity (temp dir only)")

    from model_b.generate_dataset import DEFAULT_SEED, generate_dataset
    from model_b.noise_injector import (
        CONFUSABLES,
        NoiseInjector,
        SWAP_CONF_MAX,
        SWAP_CONF_MIN,
    )

    out = tmp / "ds"
    rep = generate_dataset(out_dir=out, seed=DEFAULT_SEED)
    check("generate_dataset: train=3000 val=200",
          rep["train_size"] == 3000 and rep["val_size"] == 200)
    check("noise window [0.25, 0.30] respected",
          0.25 <= rep["train_corrupted_fraction"] <= 0.30,
          f"{rep['train_corrupted_fraction']}")

    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    spell_rows = [r for r in rows
                  if any(g.startswith("SPELL:") for g in r["clean_gestures"])]
    check("train contains coalesced SPELL: examples", len(spell_rows) > 0,
          f"{len(spell_rows)} rows")
    val_rows = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    check("val stays sign-only (train-only spelling)",
          not any(g.startswith("SPELL:") for r in val_rows for g in r["clean_gestures"]))

    all_ok = True
    max_words = 0
    for r in rows:
        payload = SLMInputPayload.model_validate(r["payload"])  # round-trip
        words = len(r["target_response"].split())
        max_words = max(max_words, words)
        cond = (words <= MAX_SPOKEN_WORDS
                and THINK_OPEN not in r["target_response"]
                and THINK_CLOSE not in r["target_response"]
                and not re.search(r"\b[A-Z]{3,}\b", r["target_response"]))
        if not cond:
            all_ok = False
    check("every row round-trips; targets <25 words, no think/ALL-CAPS",
          all_ok, f"max words {max_words}")
    ops_seen = {op for r in rows if r["is_noisy"] for op in r["noise_ops"]}
    check("all six noise ops present",
          ops_seen == set(NoiseInjector.OPS), f"{sorted(ops_seen)}")

    # -- letter-level corruptions (direct, forced) -------------------------
    def _letters(gloss: str) -> list[str]:
        assert gloss.startswith("SPELL:")
        return gloss[len("SPELL:"):].split("-")

    # middle-letter drop: SPELL:F-A-I-Z -> SPELL:F-A-Z (drop interior idx 2)
    seen_drop: set[str] = set()
    for seed in range(120):
        inj = NoiseInjector(seed=seed, target_rate=0.99)
        out_tok = inj._letter_drop([GestureToken(gloss="SPELL:F-A-I-Z", conf=0.9)])
        seen_drop.add(out_tok[0].gloss)
    check("letter_drop: interior drop reachable (F-A-I-Z -> F-A-Z)",
          "SPELL:F-A-Z" in seen_drop, f"seen {sorted(seen_drop)}")

    # duplicated letter: SPELL:N-O-A-H -> SPELL:N-O-O-A-H
    seen_dup: set[str] = set()
    for seed in range(120):
        inj = NoiseInjector(seed=seed, target_rate=0.99)
        out_tok = inj._letter_duplicate([GestureToken(gloss="SPELL:N-O-A-H", conf=0.9)])
        seen_dup.add(out_tok[0].gloss)
    check("letter_duplicate: N-O-A-H -> N-O-O-A-H reachable",
          "SPELL:N-O-O-A-H" in seen_dup, f"seen {sorted(seen_dup)}")

    # confusable handshape swaps: M<->N and A<->S, stamped low-confidence
    check("confusable letter pairs M/N and A/S",
          "N" in CONFUSABLES["M"] and "M" in CONFUSABLES["N"]
          and "S" in CONFUSABLES["A"] and "A" in CONFUSABLES["S"])
    swap_ok = True
    for seed in range(120):
        inj = NoiseInjector(seed=seed, target_rate=0.99)
        tok = inj._letter_swap([GestureToken(gloss="SPELL:M-O-N-A", conf=0.9)])[0]
        ls = _letters(tok.gloss)
        if not (len(ls) == 4 and ls != list("MONA")
                and SWAP_CONF_MIN <= tok.conf <= SWAP_CONF_MAX):
            swap_ok = False
    check("letter_swap: substitutes a confusable letter in [0.35, 0.55] band",
          swap_ok)

    # every corrupted gloss (drop/dup/swap) is schema-valid
    valid = True
    for seed in range(30):
        inj = NoiseInjector(seed=seed, target_rate=0.99)
        for op in ("_letter_drop", "_letter_duplicate", "_letter_swap"):
            scr = [GestureToken(gloss="SPELL:E-L-E-N-A", conf=0.9)]
            tok = getattr(inj, op)(scr)[0]
            try:
                GestureToken(gloss=tok.gloss, conf=tok.conf)
            except ValueError:
                valid = False
    check("all letter-corrupted glosses pass GestureToken validation", valid)

    # clean teardown: temp dir is removed by the caller's TemporaryDirectory
    check("temporary dataset lives only under tmp", "ds" in str(out) and str(tmp) in str(out))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 72)
    print("Stage B9 verification — A–Z fingerspelling end-to-end")
    print("=" * 72)
    snap_before = _snapshot()
    with tempfile.TemporaryDirectory(prefix="stage_b9_") as tmp_name:
        tmp = Path(tmp_name)
        test_vocabulary_and_model_parity()
        test_debounce_fingerspelling(tmp)
        test_coalescing_and_schema(tmp)
        test_dataset_and_letter_noise(tmp)
    # temp dir was torn down by TemporaryDirectory.__exit__ at this point
    check("temporary directory torn down cleanly", not tmp.exists(),
          str(tmp))
    _assert_snapshot(snap_before)
    print("-" * 72)
    print(f"Stage B9 verification PASSED — {_CHECKED} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
