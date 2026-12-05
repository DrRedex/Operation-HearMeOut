"""Stage B2 verification: Model B synthetic dataset & noise injection.

Self-contained regression suite running inside a
``tempfile.TemporaryDirectory()`` (the repo tree is only read and the
stage-B1 modules are only imported — never modified):

1. determinism — identical seeds produce byte-identical ``train.jsonl``,
   ``val.jsonl`` and ``dataset_report.json``, and a seeded
   :class:`NoiseInjector` reproduces identical corruption stats;
2. counts & split hygiene — ``train.jsonl`` within ``[2000, 4000]`` and
   ``val.jsonl`` exactly 200, with zero exact
   ``(context, clean_gestures, target_response)`` overlap between the
   splits;
3. schema & vocabulary compliance — every record's ``payload``
   round-trips through ``SLMInputPayload.model_validate`` with 100%
   ``ACTIVE_GLOSSES`` tokens (zero ``IDLE`` / unknown), context capped at
   3 turns, ``conf`` in ``[0.0, 1.0]``, and ``target_response`` accepted
   by ``SLMOutput`` (``<= 25`` words, no think tags, no JSON/markdown,
   no ALL-CAPS gloss leakage);
4. noise behavior — corrupted share within ``[0.25, 0.30]``, all six
   corruption ops present (whole-token drop/duplicate/confusable-swap plus
   letter-level drop/duplicate/swap inside ``SPELL:`` tokens),
   confusable swaps confined to the low-confidence band
   ``[0.35, 0.55]`` while clean tokens stay high, op/length bookkeeping
   (drop/duplicate/swap change gesture count exactly as expected), and
   context-dependent disambiguation pairs present in train;
5. ChatML rendering — every record's ``chatml`` carries the Qwen3
   disabled-thinking prefill (``<|im_start|>assistant\\n\\n``), ends with
   ``<|im_end|>``, and contains no think tags at all.

Run from the repository root:

    python model_b/verify_stageB2.py
    # or
    python -m model_b.verify_stageB2
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.generate_dataset import (
    DEFAULT_SEED,
    DEFAULT_TRAIN_SIZE,
    DEFAULT_VAL_SIZE,
    DISAMBIGUATION_PAIRS,
    generate_dataset,
    MAX_NOISE_RATE,
    MIN_NOISE_RATE,
)
from model_b.noise_injector import NoiseInjector, SWAP_CONF_MAX, SWAP_CONF_MIN
from model_b.slm_schema import (
    ACTIVE_GLOSSES,
    GestureToken,
    IDLE_GLOSS,
    IM_END,
    IM_START,
    is_letter_gloss,
    MAX_CONTEXT_TURNS,
    MAX_SPOKEN_WORDS,
    SLMInputPayload,
    SLMOutput,
    SPELL_TOKEN_PREFIX,
    THINK_CLOSE,
    THINK_OPEN,
    THINKING_DISABLED_PREFILL,
)

#: Corruption op names live on :class:`NoiseInjector` as class attributes.
OP_DROP = NoiseInjector.OP_DROP
OP_DUPLICATE = NoiseInjector.OP_DUPLICATE
OP_CONFUSABLE_SWAP = NoiseInjector.OP_CONFUSABLE_SWAP
OP_LETTER_DROP = NoiseInjector.OP_LETTER_DROP
OP_LETTER_DUPLICATE = NoiseInjector.OP_LETTER_DUPLICATE
OP_LETTER_SWAP = NoiseInjector.OP_LETTER_SWAP
#: Every corruption op the injector may emit (whole-token + letter-level).
ALL_NOISE_OPS = frozenset(NoiseInjector.OPS)

#: Bounds mirrored from the Stage B2 contract.
TRAIN_SIZE_MIN, TRAIN_SIZE_MAX = 2000, 4000
#: Clean tokens must keep high confidence after a confusable swap.
SWAP_CLEAN_CONF_FLOOR: float = 0.70
#: ALL-CAPS tokens (raw gloss leakage) are never allowed in spoken output.
_ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")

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


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _row_key(row: dict) -> tuple:
    ctx = tuple((t["speaker"], t["text"]) for t in row["payload"]["context"])
    return (ctx, tuple(row["clean_gestures"]), row["target_response"])


def _is_valid_gloss(gloss: str) -> bool:
    """Accept any active gloss or a well-formed coalesced ``SPELL:`` token.

    Mirrors :meth:`GestureToken._gloss_must_be_active` so vocabulary
    checks stay in lockstep with the schema's own validation for both
    clean metadata and corrupted payloads.
    """
    if gloss in ACTIVE_GLOSSES:
        return True
    if gloss.startswith(SPELL_TOKEN_PREFIX):
        spelled = gloss[len(SPELL_TOKEN_PREFIX):]
        parts = spelled.split("-")
        return bool(parts) and all(is_letter_gloss(p) for p in parts)
    return False


def _gesture_count(row: dict) -> int:
    return len(row["payload"]["gestures"])


# ---------------------------------------------------------------------------
# 1/4 determinism
# ---------------------------------------------------------------------------


def test_determinism(tmp: Path) -> None:
    d1 = tmp / "run1"
    d2 = tmp / "run2"
    r1 = generate_dataset(out_dir=d1, seed=DEFAULT_SEED)
    r2 = generate_dataset(out_dir=d2, seed=DEFAULT_SEED)
    assert r1 == r2, "generate_dataset() reports differ for the same seed"
    for name in ("train.jsonl", "val.jsonl", "dataset_report.json"):
        assert (d1 / name).read_bytes() == (d2 / name).read_bytes(), (
            f"{name} not byte-identical across identical seeds"
        )
    check("determinism: same seed -> byte-identical train/val/report")

    # Standalone NoiseInjector determinism on a fixed gesture sequence.
    seq = [GestureToken(gloss=g, conf=0.9) for g in ("HELP", "WATER", "PAIN")]
    inj_a = NoiseInjector(seed=42, target_rate=0.275)
    inj_b = NoiseInjector(seed=42, target_rate=0.275)
    for _ in range(60):
        inj_a.maybe_corrupt([], seq, "I need help.")
        inj_b.maybe_corrupt([], seq, "I need help.")
    assert inj_a.corrupted == inj_b.corrupted
    assert dict(inj_a.op_counts) == dict(inj_b.op_counts)
    assert inj_a.corrupted_fraction == inj_b.corrupted_fraction
    check("determinism: seeded NoiseInjector replicates corruption stats")


# ---------------------------------------------------------------------------
# 2/4 counts & split disjointness
# ---------------------------------------------------------------------------


def test_counts(tmp: Path) -> None:
    out = tmp / "main"
    generate_dataset(out_dir=out, seed=DEFAULT_SEED)
    train = _load(out / "train.jsonl")
    val = _load(out / "val.jsonl")
    assert TRAIN_SIZE_MIN <= len(train) <= TRAIN_SIZE_MAX, (
        f"train count {len(train)} outside [{TRAIN_SIZE_MIN}, {TRAIN_SIZE_MAX}]"
    )
    assert len(train) == DEFAULT_TRAIN_SIZE == 3000
    assert len(val) == DEFAULT_VAL_SIZE == 200
    check(f"counts: train={len(train)} (in [2000, 4000]), val={len(val)} (locked 200)")

    train_ids = {r["example_id"] for r in train}
    val_ids = {r["example_id"] for r in val}
    assert len(train_ids) == len(train) and len(val_ids) == len(val)
    assert train_ids.isdisjoint(val_ids)
    check("counts: example_ids unique within split and disjoint across splits")

    # split disjointness on exact (context, clean_gestures, target) keys
    train_keys = {_row_key(r) for r in train}
    val_keys = {_row_key(r) for r in val}
    assert train_keys.isdisjoint(val_keys), (
        f"{len(train_keys & val_keys)} exact (context, clean_gestures, "
        "target_response) keys overlap between train and val"
    )
    check("disjointness: zero exact (context, clean_gestures, target) overlap")

    expect_raises(
        ValueError, "train_size below bound", generate_dataset,
        out_dir=tmp / "bad", seed=DEFAULT_SEED, train_size=1500,
    )
    expect_raises(
        ValueError, "val_size != 200", generate_dataset,
        out_dir=tmp / "bad", seed=DEFAULT_SEED, val_size=123,
    )
    expect_raises(
        ValueError, "noise_rate outside window", generate_dataset,
        out_dir=tmp / "bad", seed=DEFAULT_SEED, noise_rate=0.45,
    )
    check("config guards: train size, locked val size, noise-rate window")


# ---------------------------------------------------------------------------
# 3/4 schema, vocabulary, spoken-output compliance
# ---------------------------------------------------------------------------


def test_schema_compliance(tmp: Path) -> None:
    out = tmp / "main"
    generate_dataset(out_dir=out, seed=DEFAULT_SEED)
    train = _load(out / "train.jsonl")
    val = _load(out / "val.jsonl")

    grip_count = 0
    no_grip_count = 0
    max_words = 0
    for split, rows in (("train", train), ("val", val)):
        for row in rows:
            # payload round-trips cleanly and is canonically serialized
            payload = SLMInputPayload.model_validate(row["payload"])
            assert row["payload"] == payload.model_dump(
                mode="json", exclude_none=True
            ), f"{row['example_id']}: payload not canonical after round-trip"

            assert len(payload.context) <= MAX_CONTEXT_TURNS, (
                f"{row['example_id']}: context exceeds {MAX_CONTEXT_TURNS} turns"
            )
            assert 1 <= len(payload.gestures) <= 10, (
                f"{row['example_id']}: bad gesture-list size"
            )
            for token in payload.gestures:
                assert token.gloss != IDLE_GLOSS, (
                    f"{row['example_id']}: IDLE buffered as a gesture"
                )
                assert _is_valid_gloss(token.gloss), (
                    f"{row['example_id']}: unknown gloss {token.gloss!r}"
                )
                assert 0.0 <= token.conf <= 1.0, (
                    f"{row['example_id']}: conf {token.conf} out of [0, 1]"
                )
                if token.emg_grip is None:
                    no_grip_count += 1
                else:
                    grip_count += 1

            # clean metadata mirrors the validated payload keys
            assert all(
                _is_valid_gloss(g) and g != IDLE_GLOSS
                for g in row["clean_gestures"]
            ), f"{row['example_id']}: clean_gestures violates vocabulary"
            assert row["is_noisy"] == bool(row["noise_ops"]), (
                f"{row['example_id']}: is_noisy inconsistent with noise_ops"
            )
            assert set(row["noise_ops"]) <= ALL_NOISE_OPS, (
                f"{row['example_id']}: unknown noise op {row['noise_ops']}"
            )

            # target_response passes SLMOutput (plain English, <= 25 words)
            spoken = SLMOutput(text=row["target_response"])
            assert spoken.text == row["target_response"], (
                f"{row['example_id']}: target not canonical after SLMOutput"
            )
            word_count = len(spoken.text.split())
            max_words = max(max_words, word_count)
            assert word_count <= MAX_SPOKEN_WORDS, (
                f"{row['example_id']}: {word_count} words > {MAX_SPOKEN_WORDS}"
            )
            assert THINK_OPEN not in row["target_response"], (
                f"{row['example_id']}: think tag leaked into target"
            )
            assert not _ALL_CAPS_WORD_RE.search(row["target_response"]), (
                f"{row['example_id']}: ALL-CAPS gloss leak in "
                f"{row['target_response']!r}"
            )
    assert grip_count > 0 and no_grip_count > 0, (
        "emg_grip must appear on a strict subset of tokens "
        f"(grip={grip_count}, no-grip={no_grip_count})"
    )
    check(
        "compliance: payload round-trip, active/SPELL vocab only, conf in [0,1], "
        f"context<=3, SLMOutput targets (max {max_words} words), emg grip subset"
    )


# ---------------------------------------------------------------------------
# 4/4 noise behavior & chatml
# ---------------------------------------------------------------------------


def test_noise_behavior(tmp: Path) -> None:
    out = tmp / "main"
    generate_dataset(out_dir=out, seed=DEFAULT_SEED)
    train = _load(out / "train.jsonl")

    noisy = [r for r in train if r["is_noisy"]]
    share = len(noisy) / len(train)
    assert MIN_NOISE_RATE <= share <= MAX_NOISE_RATE, (
        f"corrupted share {share:.4f} outside [{MIN_NOISE_RATE}, {MAX_NOISE_RATE}]"
    )
    check(f"noise rate: corrupted share {share:.4f} in [{MIN_NOISE_RATE}, {MAX_NOISE_RATE}]")

    ops_seen = {op for r in noisy for op in r["noise_ops"]}
    assert ops_seen == set(ALL_NOISE_OPS), (
        f"expected all {len(ALL_NOISE_OPS)} ops present, got {sorted(ops_seen)}"
    )
    counts = {op: sum(1 for r in noisy if r["noise_ops"] == [op]) for op in ops_seen}
    summary = " ".join(f"{op}={counts[op]}" for op in sorted(ops_seen))
    check(
        "noise ops all present "
        f"({len(ops_seen)}/{len(ALL_NOISE_OPS)}): {summary}"
    )

    swap_rows = [r for r in noisy if r["noise_ops"] == [OP_CONFUSABLE_SWAP]]
    assert swap_rows, "expected at least one confusable_swap example"
    for row in swap_rows:
        confs = [t["conf"] for t in row["payload"]["gestures"]]
        low = [c for c in confs if SWAP_CONF_MIN <= c <= SWAP_CONF_MAX]
        others = [c for c in confs if not (SWAP_CONF_MIN <= c <= SWAP_CONF_MAX)]
        assert len(low) == 1, (
            f"{row['example_id']}: expected exactly 1 low-confidence swap token"
        )
        assert all(c >= SWAP_CLEAN_CONF_FLOOR for c in others), (
            f"{row['example_id']}: clean tokens must stay high-confidence, "
            f"got {confs}"
        )
        assert len(confs) == len(row["clean_gestures"]), (
            f"{row['example_id']}: swap must not change gesture count"
        )
    check(
        f"swap band: exactly one token in [{SWAP_CONF_MIN}, {SWAP_CONF_MAX}], "
        f"clean tokens >= {SWAP_CLEAN_CONF_FLOOR}"
    )

    # op/length bookkeeping: drop -1, duplicate +1, swap 0 vs clean length
    assert all(
        _gesture_count(r) == len(r["clean_gestures"]) - 1
        for r in noisy if r["noise_ops"] == [OP_DROP]
    )
    assert all(
        _gesture_count(r) == len(r["clean_gestures"]) + 1
        for r in noisy if r["noise_ops"] == [OP_DUPLICATE]
    )
    check("bookkeeping: drop removes 1 sign, duplicate adds 1, swap preserves length")

    # context-dependent disambiguation: every pair appears with >= 2 readings
    for pair in DISAMBIGUATION_PAIRS:
        matches = [r for r in train if tuple(r["clean_gestures"]) == pair.gestures]
        readings = {
            (_row_key(r)[0], r["target_response"]) for r in matches
        }
        targets = {r["target_response"] for r in matches}
        assert len(readings) >= 2, (
            f"pair {pair.name!r}: need >= 2 distinct (context, target) readings, "
            f"got {readings}"
        )
        assert {pair.target_a, pair.target_b} <= targets
    check(
        "disambiguation: all same-gloss pairs present with >= 2 context-dependent "
        "readings"
    )


def test_chatml(tmp: Path) -> None:
    out = tmp / "main"
    generate_dataset(out_dir=out, seed=DEFAULT_SEED)
    for split, rows in (
        ("train", _load(out / "train.jsonl")),
        ("val", _load(out / "val.jsonl")),
    ):
        for row in rows:
            chatml = row["chatml"]
            assert chatml.startswith(f"{IM_START}system\n"), (
                f"{row['example_id']}: chatml must open with the system block"
            )
            assert f"{IM_START}user\n" in chatml
            assert f"{IM_START}assistant{THINKING_DISABLED_PREFILL}" in chatml, (
                f"{row['example_id']}: missing disabled-thinking prefill"
            )
            assert chatml.endswith(f"{row['target_response']}{IM_END}"), (
                f"{row['example_id']}: chatml must close with target + {IM_END}"
            )
            assert chatml.endswith(IM_END)
            assert THINK_OPEN not in chatml and THINK_CLOSE not in chatml, (
                f"{row['example_id']}: think tags must be absent when thinking "
                "is disabled"
            )
            assert row["target_response"] in chatml
    check(
        "chatml for train & val: disabled-thinking prefill present, no think "
        "tags, closes with <|im_end|>"
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main() -> int:
    print("=" * 72)
    print("Stage B2 verification — Model B dataset generation & noise injection")
    print("=" * 72)
    with tempfile.TemporaryDirectory(prefix="stage_b2_") as tmp_name:
        tmp = Path(tmp_name)
        print("[1/4] determinism (seed -> byte-identical artifacts)")
        test_determinism(tmp)
        print("[2/4] counts, ids & train/val disjointness")
        test_counts(tmp)
        print("[3/4] schema, vocabulary & spoken-output compliance")
        test_schema_compliance(tmp)
        print("[4/4] noise behavior & ChatML rendering")
        test_noise_behavior(tmp)
        test_chatml(tmp)
    print("-" * 72)
    print(f"ALL {CHECKS_PASSED} CHECKS PASSED — Stage B2 complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
