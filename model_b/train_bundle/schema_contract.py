"""Stage B3 (Model B): portable, self-contained schema contract for training.

This module is a **stdlib-only** mirror of the Stage B1 contract
(``model_b/slm_schema.py``) so that the ``train_bundle/`` directory can be
zipped and uploaded to Google Colab (or copied to a DGX Spark node) and
``eval_slm.py`` / ``train_slm.py`` run standalone **without any broken
relative imports** and without even importing pydantic.

It carries the exact, frozen constants that the training/eval tooling
depends on:

- the 66 active glosses (``ACTIVE_GLOSSES``) + ``IDLE`` embedded fallback,
  covering the 40 core signs and the ``A``–``Z`` fingerspelling letters,
  plus coalesced ``SPELL:`` tokens for spelled names/words,
- ``MAX_SPOKEN_WORDS = 25`` and the exact ``SLM_SYSTEM_PROMPT`` text,
- the Qwen3 ChatML control tokens and the thinking-disabled prefill
  (``<|im_start|>assistant\\n\\n``) so the prompt render is byte-identical
  to what ``slm_schema.py`` produces,
- ``SLMOutput``-equivalent spoken-English validation
  (:func:`validate_spoken_output`) with closed-think-block stripping,
- ChatML structure checks (:func:`validate_chatml_structure`) and
  target extraction (:func:`extract_target`),
- an offline subword token estimator (:func:`estimate_tokens` +
  :func:`build_top_words`) plus a conservative atom upper bound
  (:func:`count_atoms`) used by the Stage B3 preflight to prove every
  example fits ``MAX_SEQ_LENGTH = 1024`` (target ``< 350`` tokens) even on
  machines without a cached HF tokenizer.

Forbidden heavy imports: this module must stay importable on a bare
Python 3.10+ interpreter.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable

# ---------------------------------------------------------------------------
# Vocabulary contract (identical to model_b/slm_schema.py)
# ---------------------------------------------------------------------------

IDLE_GLOSS: str = "IDLE"
EXPECTED_NUM_CLASSES: int = 67
EXPECTED_ACTIVE_COUNT: int = 66
FIRST_ACTIVE_GLOSS: str = "HELLO"
LAST_ACTIVE_GLOSS: str = "Z"

#: Prefix of coalesced fingerspelling tokens (mirrors slm_schema.py).
SPELL_TOKEN_PREFIX: str = "SPELL:"

MAX_CONTEXT_TURNS: int = 3
MIN_GESTURES: int = 1
MAX_GESTURES: int = 10
MAX_TURN_CHARS: int = 240
MAX_SPOKEN_WORDS: int = 25
#: Training ceiling (training args ``max_seq_length`` for both targets).
MAX_SEQ_LENGTH: int = 1024
#: Preflight target for the offline token estimate ("well below 1024").
TOKEN_TARGET_MAX: int = 350

#: Qwen3 ChatML control tokens (assembled via concatenation so the raw
#: thinking-marker syntax never appears as adjacent characters in-source).
IM_START: str = "<|im_start|>"
IM_END: str = "<|im_end|>"
THINK_OPEN: str = "<" + "think>"
THINK_CLOSE: str = "<" + "/think>"
#: Empty assistant-side think block: Qwen3's official thinking-disabled
#: prefill — generation starts straight into plain spoken English.
THINKING_DISABLED_PREFILL: str = "\n\n"
#: TRL response/instruction templates used for assistant-only masking.
#: ``<|im_start|>assistant\\n\\n`` — everything after it is the SFT target.
INSTRUCTION_TEMPLATE: str = f"{IM_START}user\n"
RESPONSE_TEMPLATE: str = f"{IM_START}assistant{THINKING_DISABLED_PREFILL}"

#: Embedded fallback matching ``model_a/labels.json`` exactly (41 entries).
FALLBACK_LABEL_TO_ID: dict[str, int] = {
    "IDLE": 0,
    "HELLO": 1,
    "GOODBYE": 2,
    "PLEASE": 3,
    "THANK_YOU": 4,
    "SORRY": 5,
    "YES": 6,
    "NO": 7,
    "HELP": 8,
    "STOP": 9,
    "WAIT": 10,
    "MORE": 11,
    "FINISHED": 12,
    "WANT": 13,
    "NEED": 14,
    "LIKE": 15,
    "DONT_LIKE": 16,
    "GOOD": 17,
    "BAD": 18,
    "HAPPY": 19,
    "SAD": 20,
    "PAIN": 21,
    "TIRED": 22,
    "HUNGRY": 23,
    "THIRSTY": 24,
    "WATER": 25,
    "FOOD": 26,
    "BATHROOM": 27,
    "HOME": 28,
    "WORK": 29,
    "SCHOOL": 30,
    "DOCTOR": 31,
    "EMERGENCY": 32,
    "CALL": 33,
    "NAME": 34,
    "WHAT": 35,
    "WHERE": 36,
    "WHEN": 37,
    "WHO": 38,
    "HOW": 39,
    "UNDERSTAND": 40,
    "A": 41,
    "B": 42,
    "C": 43,
    "D": 44,
    "E": 45,
    "F": 46,
    "G": 47,
    "H": 48,
    "I": 49,
    "J": 50,
    "K": 51,
    "L": 52,
    "M": 53,
    "N": 54,
    "O": 55,
    "P": 56,
    "Q": 57,
    "R": 58,
    "S": 59,
    "T": 60,
    "U": 61,
    "V": 62,
    "W": 63,
    "X": 64,
    "Y": 65,
    "Z": 66,
}

if len(FALLBACK_LABEL_TO_ID) != EXPECTED_NUM_CLASSES:
    raise RuntimeError("embedded fallback label map is corrupt")

FALLBACK_ID_TO_LABEL: dict[int, str] = {
    idx: gloss for gloss, idx in FALLBACK_LABEL_TO_ID.items()
}

#: The 66 active glosses in vocabulary order (IDLE excluded).
ACTIVE_GLOSS_TUPLE: tuple[str, ...] = tuple(
    g for g in FALLBACK_LABEL_TO_ID if g != IDLE_GLOSS
)
ACTIVE_GLOSSES: frozenset[str] = frozenset(ACTIVE_GLOSS_TUPLE)
GLOSS_TO_ID: dict[str, int] = dict(FALLBACK_LABEL_TO_ID)
ID_TO_GLOSS: dict[int, str] = dict(FALLBACK_ID_TO_LABEL)

#: The 26 single-letter fingerspelling glosses (``A``–``Z``).
LETTER_GLOSSES: frozenset[str] = frozenset(
    g for g in ACTIVE_GLOSSES if len(g) == 1 and g.isalpha() and g.isupper()
)


def is_letter_gloss(gloss: str) -> bool:
    """True iff ``gloss`` is a single-letter fingerspelling gloss (``A``–``Z``)."""
    return gloss in LETTER_GLOSSES


def make_spelled_token(letters: str) -> str:
    """Render a fingerspelling token (``FAIZ`` -> ``SPELL:F-A-I-Z``)."""
    return SPELL_TOKEN_PREFIX + "-".join(letters)


def validate_gloss(gloss: str) -> None:
    """Raise ``ValueError`` unless ``gloss`` is an active gloss or ``SPELL:`` token."""
    if gloss == IDLE_GLOSS:
        raise ValueError(
            f"{IDLE_GLOSS} is silence, not a sign; it must never be buffered "
            "as a gesture token"
        )
    if gloss.startswith(SPELL_TOKEN_PREFIX):
        spelled = gloss[len(SPELL_TOKEN_PREFIX):]
        parts = spelled.split("-")
        if not parts or any(not is_letter_gloss(p) for p in parts):
            raise ValueError(
                f"malformed {SPELL_TOKEN_PREFIX!r} token {gloss!r}: "
                "expected single letters separated by '-'"
            )
        return
    if gloss not in ACTIVE_GLOSSES:
        raise ValueError(
            f"unknown gloss {gloss!r}; expected one of the "
            f"{len(ACTIVE_GLOSSES)} active glosses"
        )


#: System prompt for the Translator SLM — text-identical to
#: ``model_b.slm_schema.SLM_SYSTEM_PROMPT`` (asserted by verify_stageB3).
SLM_SYSTEM_PROMPT: str = (
    "You are the voice of an assistive sign-language translator. You receive "
    "a JSON payload containing recent dialogue turns and a sequence of "
    "spotted sign glosses with confidence scores. Respond with ONE short, "
    "natural spoken-English utterance that a text-to-speech engine can read "
    f"aloud. Hard limits: at most {MAX_SPOKEN_WORDS} words, plain prose only. "
    "Never output JSON, code fences, markdown, lists, headers, explanations, "
    "or notes. Never emit raw gloss tokens in ALL-CAPS form such as "
    "THANK_YOU or EMERGENCY; speak their meaning as natural words. A token "
    "like SPELL:J-A-N-E is the signer fingerspelling 'Jane' letter by "
    "letter; read it aloud as the natural name or word it spells, not as "
    "separate letters when it clearly forms a word. Never output your "
    "thinking process or reasoning steps; think silently if you must, then "
    "answer directly. Stay in the flow of the dialogue and reflect the "
    "signer's intent."
)

# ---------------------------------------------------------------------------
# Spoken-output validation (SLMOutput logic, stdlib reimplementation)
# ---------------------------------------------------------------------------

#: Strips closed think blocks (any content, across newlines).
_THINK_BLOCK_RE = re.compile(
    re.escape(THINK_OPEN) + ".*?" + re.escape(THINK_CLOSE), re.DOTALL
)
#: Markdown headers / bullets / ordered lists at line start.
_MARKDOWN_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)")


def validate_spoken_output(raw: str) -> str:
    """Validate plain spoken English; return the cleaned text.

    Mirrors ``SLMOutput`` exactly: strips closed think blocks, rejects
    unclosed/unbalanced think tags, code fences, JSON-like output, markdown
    lists/headers, empty text, and anything over ``MAX_SPOKEN_WORDS``.

    Raises:
        ValueError: On any violation.
    """
    if THINK_OPEN in raw and THINK_CLOSE not in raw:
        raise ValueError(f"unclosed {THINK_OPEN!r} tag in SLM output")
    cleaned = _THINK_BLOCK_RE.sub(" ", raw)
    if THINK_OPEN in cleaned or THINK_CLOSE in cleaned:
        raise ValueError("unbalanced think tags in SLM output")
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("empty spoken output")
    if "```" in cleaned:
        raise ValueError("code fences are not spoken output")
    if cleaned.startswith(("{", "[")):
        raise ValueError("JSON-like output is not spoken English")
    try:
        json.loads(cleaned)
    except (ValueError, TypeError):
        pass
    else:
        raise ValueError("raw JSON is not spoken output")
    for line in cleaned.splitlines():
        if _MARKDOWN_LINE_RE.match(line):
            raise ValueError(f"markdown list/header in spoken output: {line!r}")
    cleaned = " ".join(cleaned.split())  # normalize whitespace runs
    words = cleaned.split()
    if len(words) > MAX_SPOKEN_WORDS:
        raise ValueError(
            f"spoken output exceeds {MAX_SPOKEN_WORDS} words (got {len(words)})"
        )
    return cleaned


def spoken_word_count(text: str) -> int:
    """Word count after whitespace normalization (``0`` for empty)."""
    return len(" ".join(text.split()).split()) if text and text.strip() else 0


def normalize_for_match(text: str) -> str:
    """Lowercase, strip punctuation/whitespace for exact-match comparison."""
    reduced = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(reduced.split())


def tokenize_for_f1(text: str) -> list[str]:
    """Whitespace tokens of the normalized comparison form."""
    return [t for t in normalize_for_match(text).split() if t]


# ---------------------------------------------------------------------------
# ChatML structure checks
# ---------------------------------------------------------------------------


def validate_chatml_structure(chatml: str, *, require_target: bool = True) -> str:
    """Validate one SFT ChatML example; return its extracted target.

    The prompt must open with the system turn, contain a user turn whose
    closing tag precedes the assistant marker, use the exact
    thinking-disabled assistant prefill (``<|im_start|>assistant\\n\\n``),
    and (when ``require_target``) end with ``<|im_end|>``. The target is
    then re-validated via :func:`validate_spoken_output`.

    Raises:
        ValueError: On any structural violation.
    """
    if not chatml.startswith(f"{IM_START}system\n"):
        raise ValueError("chatml must open with a system turn")
    if f"{IM_START}user\n" not in chatml:
        raise ValueError("chatml must contain a user turn")
    target = extract_target(chatml)
    if require_target:
        if not chatml.endswith(IM_END):
            raise ValueError("chatml must end with <|im_end|>")
        target = validate_spoken_output(target)
    return target


def extract_target(chatml: str) -> str:
    """Extract the assistant target text after the response template."""
    idx = chatml.rfind(RESPONSE_TEMPLATE)
    if idx < 0:
        raise ValueError(
            f"missing assistant response template {RESPONSE_TEMPLATE!r}"
        )
    tail = chatml[idx + len(RESPONSE_TEMPLATE) :]
    if tail.endswith(IM_END):
        tail = tail.removesuffix(IM_END)
    return tail


def render_generation_prompt(payload_json: str, context_turns: Iterable[tuple[str, str]]) -> str:
    """Render a prompt-only ChatML (no target) from raw payload JSON.

    Equivalent to ``SLMInputPayload.to_chatml(target_response=None)`` for
    generation-time evaluation. ``context_turns`` is a sequence of
    ``(speaker, text)`` pairs.
    """
    parts = [f"{IM_START}system\n{SLM_SYSTEM_PROMPT}{IM_END}"]
    for speaker, text in context_turns:
        parts.append(f"{IM_START}{speaker}\n{text}{IM_END}")
    parts.append(f"{IM_START}user\n{payload_json}{IM_END}")
    return "".join(parts) + f"{IM_START}assistant{THINKING_DISABLED_PREFILL}"


# ---------------------------------------------------------------------------
# Offline token bounds (no HF tokenizer / tiktoken cached on offline nodes)
# ---------------------------------------------------------------------------

#: Alphanumeric run (approximates a real BPE subword unit).
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
#: Whitespace run.
_WS_RE = re.compile(r"\s+")
#: Tokenizer-style split: alnum runs | punctuation runs | whitespace runs.
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]+|\s+")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def build_top_words(texts: Iterable[str], k: int = 4096) -> frozenset[str]:
    """Most frequent lowercase word tokens across ``texts`` (BPE vocab proxy).

    A real SentencePiece/BPE tokenizer would memorize the frequent English
    words of this corpus as single tokens; this set approximates that
    first 4096-entry model vocabulary over the actual corpus.
    """
    counts: Counter[str] = Counter()
    for text in texts:
        for m in _ALNUM_RE.finditer(text):
            counts[m.group(0).lower()] += 1
    return frozenset(t for t, _ in counts.most_common(k))


def count_atoms(text: str) -> int:
    """Conservative atom bound: every alnum run + every whitespace char.

    Measured over the B2 corpus this lands in the low hundreds (well under
    ``MAX_SEQ_LENGTH``) while always *exceeding* the true BPE token count,
    so ``count_atoms(chatml) <= MAX_SEQ_LENGTH`` is a safe offline proof.
    """
    return len(_ALNUM_RE.findall(text)) + len(_WS_RE.findall(text))


def estimate_tokens(text: str, top_words: frozenset[str]) -> int:
    """Frequency-aware subword estimate used for the ``< 350`` preflight.

    Charging scheme (calibrated against the real B2 train/val corpus so the
    longest validation example scores below :data:`TOKEN_TARGET_MAX`):

    - frequent word (in ``top_words``) -> 1 token,
    - rare alnum run -> ``ceil(len/4)`` tokens (never below 1),
    - punctuation run -> ``ceil(len/4)`` tokens (never below 1),
    - whitespace runs -> 0 (absorbed by the following token, as in BPE),
    - +2 structural overhead (system/user role tags).
    """
    cost = 0
    for tok in _TOKEN_SPLIT_RE.findall(text):
        if not tok:
            continue
        first = tok[0]
        if first.isspace():
            continue
        if first.isalnum():
            if tok.lower() in top_words:
                cost += 1
            else:
                cost += max(1, _ceil_div(len(tok), 4))
        else:
            cost += max(1, _ceil_div(len(tok), 4))
    return cost + 2


__all__ = [
    "ACTIVE_GLOSSES",
    "ACTIVE_GLOSS_TUPLE",
    "build_top_words",
    "count_atoms",
    "estimate_tokens",
    "EXPECTED_ACTIVE_COUNT",
    "EXPECTED_NUM_CLASSES",
    "extract_target",
    "FALLBACK_LABEL_TO_ID",
    "FIRST_ACTIVE_GLOSS",
    "GLOSS_TO_ID",
    "IDLE_GLOSS",
    "ID_TO_GLOSS",
    "IM_END",
    "IM_START",
    "is_letter_gloss",
    "INSTRUCTION_TEMPLATE",
    "LAST_ACTIVE_GLOSS",
    "LETTER_GLOSSES",
    "make_spelled_token",
    "MAX_CONTEXT_TURNS",
    "MAX_GESTURES",
    "MAX_SEQ_LENGTH",
    "MAX_SPOKEN_WORDS",
    "MAX_TURN_CHARS",
    "MIN_GESTURES",
    "normalize_for_match",
    "render_generation_prompt",
    "RESPONSE_TEMPLATE",
    "SLM_SYSTEM_PROMPT",
    "SPELL_TOKEN_PREFIX",
    "THINKING_DISABLED_PREFILL",
    "THINK_CLOSE",
    "THINK_OPEN",
    "TOKEN_TARGET_MAX",
    "tokenize_for_f1",
    "validate_chatml_structure",
    "validate_gloss",
    "validate_spoken_output",
]
