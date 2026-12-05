"""Stage B1 (Model B): typed schema between Model A's spotter and the SLM.

This module is the contract layer for the Translator SLM (fine-tuned
``Qwen/Qwen3-1.7B``, thinking mode explicitly disabled, English spoken
output, later quantized to ``Q4_K_M`` GGUF for the Jetson Orin Nano):

- loads and validates the shared multi-class vocabulary (67 classes:
  ``IDLE`` + 40 core signs + the ``A``–``Z`` fingerspelling alphabet)
  **by reference** from ``model_a/labels.json`` (never a copy), with an
  embedded fallback map so imports stay clean even when the file is not
  reachable,
- defines the Pydantic v2 payload models (:class:`ContextTurn`,
  :class:`GestureToken`, :class:`SLMInputPayload`) that flow into the SLM,
  including coalesced fingerspelling tokens (``SPELL:F-A-I-Z``) built by
  :class:`model_b.utterance_buffer.UtteranceAccumulator`,
- renders Qwen3 ChatML prompts where thinking is disabled via the empty
  think-block assistant prefill (Qwen3's official disable-thinking form),
- validates the SLM's spoken-English output (:class:`SLMOutput`), stripping
  closed think blocks and rejecting unclosed think tags, JSON, code
  fences, markdown, empty text, and anything over :data:`MAX_SPOKEN_WORDS`.
  Note: only output that *is* JSON in its entirety (the whole string parses)
  is rejected; prose that merely embeds a JSON fragment (e.g. ``Here it is:
  {"a": 1}``) is accepted as spoken text — a documented limitation, since
  rejecting any balanced-brace prose would wrongly drop legitimate speech.

Stage B1 contract (frozen for later stages):

- ``IDLE`` maps to ``0`` and there are strictly 66 active (non-``IDLE``)
  glosses: the 40 core signs ``HELLO`` (id 1) through ``UNDERSTAND``
  (id 40), plus the fingerspelling letters ``A`` (id 41) through
  ``Z`` (id 66).
- Thinking is suppressed at the prompt level (empty prefill) *and* at the
  output level (think blocks must be closed to be stripped; an unclosed
  think tag is a hard validation error.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from model_b import load_labels

# ---------------------------------------------------------------------------
# Vocabulary contract (single source of truth: model_a/labels.json)
# ---------------------------------------------------------------------------

#: The silence class emitted by Model A; never a buffered gesture.
IDLE_GLOSS: str = "IDLE"
#: Total classes in the shared vocabulary (1 IDLE + 40 signs + 26 letters).
EXPECTED_NUM_CLASSES: int = 67
#: Non-IDLE glosses required by the Stage B1 contract (40 signs + 26 letters).
EXPECTED_ACTIVE_COUNT: int = 66
#: Sentinel endpoints of the active gloss range.
FIRST_ACTIVE_GLOSS: str = "HELLO"
LAST_ACTIVE_GLOSS: str = "Z"

#: Prefix of coalesced fingerspelling tokens built by
#: :class:`model_b.utterance_buffer.UtteranceAccumulator` from consecutive
#: single-letter glosses, e.g. ``SPELL:F-A-I-Z``. Validated here so synthetic
#: spelled tokens obey the same strict contract as emitted glosses.
SPELL_TOKEN_PREFIX: str = "SPELL:"

#: Dialogue context window fed to the SLM (most recent N turns).
MAX_CONTEXT_TURNS: int = 3
#: Gesture list bounds inside one SLM input payload.
MIN_GESTURES: int = 1
MAX_GESTURES: int = 10
#: Dialogue-turn text bound (after trimming).
MAX_TURN_CHARS: int = 240
#: Hard cap on spoken SLM output (words).
MAX_SPOKEN_WORDS: int = 25

#: Qwen3 ChatML control tokens and thinking tags.
IM_START: str = "<|im_start|>"
IM_END: str = "<|im_end|>"
#: Qwen3 thinking tags. Assembled via concatenation so the raw tag text
#: never appears as adjacent characters in this source file (the tag
#: doubles as the LLM transport's thinking-marker syntax).
THINK_OPEN: str = "<" + "think>"
THINK_CLOSE: str = "<" + "/think>"
#: Empty assistant-side think block: Qwen3's official thinking-disabled
#: prefill — generation starts straight into plain spoken English.
THINKING_DISABLED_PREFILL: str = "\n\n"

#: Embedded fallback matching ``model_a/labels.json`` exactly (67 entries).
#: Used only when the labels file cannot be read, so that importing this
#: module never depends on the current working directory.
_FALLBACK_LABEL_MAP: dict[str, dict[str, Any]] = {
    "label_to_id": {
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
    },
    "id_to_label": {
        "0": "IDLE",
        "1": "HELLO",
        "2": "GOODBYE",
        "3": "PLEASE",
        "4": "THANK_YOU",
        "5": "SORRY",
        "6": "YES",
        "7": "NO",
        "8": "HELP",
        "9": "STOP",
        "10": "WAIT",
        "11": "MORE",
        "12": "FINISHED",
        "13": "WANT",
        "14": "NEED",
        "15": "LIKE",
        "16": "DONT_LIKE",
        "17": "GOOD",
        "18": "BAD",
        "19": "HAPPY",
        "20": "SAD",
        "21": "PAIN",
        "22": "TIRED",
        "23": "HUNGRY",
        "24": "THIRSTY",
        "25": "WATER",
        "26": "FOOD",
        "27": "BATHROOM",
        "28": "HOME",
        "29": "WORK",
        "30": "SCHOOL",
        "31": "DOCTOR",
        "32": "EMERGENCY",
        "33": "CALL",
        "34": "NAME",
        "35": "WHAT",
        "36": "WHERE",
        "37": "WHEN",
        "38": "WHO",
        "39": "HOW",
        "40": "UNDERSTAND",
        "41": "A",
        "42": "B",
        "43": "C",
        "44": "D",
        "45": "E",
        "46": "F",
        "47": "G",
        "48": "H",
        "49": "I",
        "50": "J",
        "51": "K",
        "52": "L",
        "53": "M",
        "54": "N",
        "55": "O",
        "56": "P",
        "57": "Q",
        "58": "R",
        "59": "S",
        "60": "T",
        "61": "U",
        "62": "V",
        "63": "W",
        "64": "X",
        "65": "Y",
        "66": "Z",
    },
}


def validate_label_map(raw: Any) -> None:
    """Validate a raw ``labels.json``-style object against the B1 contract.

    Raises:
        ValueError: On any structural violation — wrong container types,
            wrong class count, ``IDLE`` not mapping to integer ``0``,
            non-contiguous ids, an inconsistent ``id_to_label`` inverse,
            or misplaced ``HELLO`` … ``UNDERSTAND`` sign and ``A`` … ``Z``
            letter sentinels.
    """
    if not isinstance(raw, dict):
        raise ValueError(
            f"labels payload must be a JSON object, got {type(raw).__name__}"
        )
    label_to_id = raw.get("label_to_id")
    id_to_label = raw.get("id_to_label")
    if not isinstance(label_to_id, dict) or not isinstance(id_to_label, dict):
        raise ValueError(
            "labels payload must contain 'label_to_id' and 'id_to_label' objects"
        )
    if (
        len(label_to_id) != EXPECTED_NUM_CLASSES
        or len(id_to_label) != EXPECTED_NUM_CLASSES
    ):
        raise ValueError(
            f"vocabulary must hold exactly {EXPECTED_NUM_CLASSES} classes "
            f"(1 {IDLE_GLOSS} + {EXPECTED_ACTIVE_COUNT} active); got "
            f"{len(label_to_id)} label_to_id / {len(id_to_label)} id_to_label"
        )
    idle_id = label_to_id.get(IDLE_GLOSS)
    if isinstance(idle_id, bool) or not isinstance(idle_id, int) or idle_id != 0:
        raise ValueError(f"{IDLE_GLOSS} must map to integer 0, got {idle_id!r}")
    ids = sorted(label_to_id.values())
    if ids != list(range(EXPECTED_NUM_CLASSES)):
        raise ValueError(
            f"gloss ids must be exactly 0..{EXPECTED_NUM_CLASSES - 1}, got {ids}"
        )
    for gloss, idx in label_to_id.items():
        if id_to_label.get(str(idx)) != gloss:
            raise ValueError(
                f"id_to_label inconsistent with label_to_id at id {idx}: "
                f"{id_to_label.get(str(idx))!r} != {gloss!r}"
            )
    active = [g for g in label_to_id if g != IDLE_GLOSS]
    if len(active) != EXPECTED_ACTIVE_COUNT:
        raise ValueError(
            f"expected exactly {EXPECTED_ACTIVE_COUNT} non-{IDLE_GLOSS} "
            f"glosses, got {len(active)}"
        )
    if label_to_id.get(FIRST_ACTIVE_GLOSS) != 1:
        raise ValueError(
            f"{FIRST_ACTIVE_GLOSS} must map to id 1, got "
            f"{label_to_id.get(FIRST_ACTIVE_GLOSS)!r}"
        )
    if label_to_id.get(LAST_ACTIVE_GLOSS) != EXPECTED_ACTIVE_COUNT:
        raise ValueError(
            f"{LAST_ACTIVE_GLOSS} must map to id {EXPECTED_ACTIVE_COUNT}, got "
            f"{label_to_id.get(LAST_ACTIVE_GLOSS)!r}"
        )


@dataclass(frozen=True)
class Vocabulary:
    """A validated multi-class gloss vocabulary plus its provenance."""

    gloss_to_id: dict[str, int]
    id_to_gloss: dict[int, str]
    active_glosses: tuple[str, ...]
    source: str  # "labels.json" | "fallback"


def load_vocabulary(preferred_path: str | Path | None = None) -> Vocabulary:
    """Load and validate the shared multi-class vocabulary.

    Resolution order:

    1. ``preferred_path`` when given and the file exists — a present file
       that fails to parse or validate raises loudly (corruption must
       never be silently patched by the fallback),
    2. the repo's ``model_a/labels.json`` via :func:`model_b.load_labels`
       (resolved relative to the package, independent of the CWD),
    3. the embedded fallback map (only when no file is reachable).

    Returns:
        Vocabulary: Validated maps, the ordered active-gloss tuple, and
        the ``source`` actually used (``"labels.json"`` or
        ``"fallback"``).
    """
    raw: Any | None = None
    source = "labels.json"
    if preferred_path is not None:
        path = Path(preferred_path)
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
        # A missing preferred file falls through to the shared location.
    if raw is None:
        try:
            raw = load_labels()
        except (OSError, ValueError):
            raw = None
    if raw is None:
        source = "fallback"
        raw = copy.deepcopy(_FALLBACK_LABEL_MAP)
    validate_label_map(raw)
    gloss_to_id = {str(g): int(i) for g, i in raw["label_to_id"].items()}
    id_to_gloss = {int(k): str(v) for k, v in raw["id_to_label"].items()}
    active_glosses = tuple(g for g in gloss_to_id if g != IDLE_GLOSS)
    return Vocabulary(
        gloss_to_id=gloss_to_id,
        id_to_gloss=id_to_gloss,
        active_glosses=active_glosses,
        source=source,
    )


#: Vocabulary resolved once at import time (file first, fallback second).
VOCABULARY: Vocabulary = load_vocabulary()

#: gloss -> id for all 67 classes (includes ``IDLE``).
GLOSS_TO_ID: dict[str, int] = VOCABULARY.gloss_to_id
#: id -> gloss for all 67 classes.
ID_TO_GLOSS: dict[int, str] = VOCABULARY.id_to_gloss
#: The 66 active glosses (``IDLE`` excluded), in vocabulary order.
ACTIVE_GLOSS_TUPLE: tuple[str, ...] = VOCABULARY.active_glosses
#: Membership set for fast gloss validation.
ACTIVE_GLOSSES: frozenset[str] = frozenset(ACTIVE_GLOSS_TUPLE)

#: The 26 single-letter fingerspelling glosses (``A``–``Z``), derived
#: dynamically from the active vocabulary so a 41-class label map yields
#: an empty set and no spelled tokens can slip through.
LETTER_GLOSSES: frozenset[str] = frozenset(
    g for g in ACTIVE_GLOSSES if len(g) == 1 and g.isalpha() and g.isupper()
)


def is_letter_gloss(gloss: str) -> bool:
    """True iff ``gloss`` is a single-letter fingerspelling gloss (``A``–``Z``)."""
    return gloss in LETTER_GLOSSES


def make_spelled_token(letters: str) -> str:
    """Render a fingerspelling token from consecutive letter glosses.

    ``"FAIZ"`` becomes ``"SPELL:F-A-I-Z"``; a single letter ``"F"`` becomes
    ``"SPELL:F"``. The hyphenated form keeps every letter visually distinct
    for the SLM (``SPELL:FAIZ`` could be misread as a single uppercase word).
    """
    return SPELL_TOKEN_PREFIX + "-".join(letters)

#: System prompt for the Translator SLM. Thinking is disabled via the empty
#: assistant prefill (see :meth:`SLMInputPayload.to_chatml`); this prompt
#: reinforces the plain-spoken-English contract.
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
# Pydantic v2 payload models
# ---------------------------------------------------------------------------


class _StrictModel(BaseModel):
    """Base for B1 payloads: unknown fields are errors, instances frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ContextTurn(_StrictModel):
    """One dialogue turn shown to the SLM as conversational context."""

    speaker: Literal["partner", "user"]
    text: str

    @field_validator("text", mode="after")
    @classmethod
    def _text_trimmed_nonempty_bounded(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must be non-empty after trimming")
        if len(value) > MAX_TURN_CHARS:
            raise ValueError(
                f"text must be at most {MAX_TURN_CHARS} chars after trimming, "
                f"got {len(value)}"
            )
        return value


#: EMG grip state: either a named grip gesture or a continuous strength.
GripName = Literal["rest", "open", "pinch", "power"]
EMGGrip = GripName | Annotated[float, Field(ge=0.0, le=1.0)]


class GestureToken(_StrictModel):
    """One debounced, emitted sign gloss (never ``IDLE``) with confidence.

    Accepts any active gloss — core signs and ``A``–``Z`` letter glosses —
    plus coalesced :data:`SPELL_TOKEN_PREFIX`-prefixed fingerspelling
    tokens (``SPELL:F-A-I-Z``) emitted by ``UtteranceAccumulator``.
    """

    gloss: str
    conf: float = Field(ge=0.0, le=1.0)
    emg_grip: EMGGrip | None = None

    @field_validator("gloss", mode="after")
    @classmethod
    def _gloss_must_be_active(cls, value: str) -> str:
        if value == IDLE_GLOSS:
            raise ValueError(
                f"{IDLE_GLOSS} is silence, not a sign; it must never be "
                "buffered as a gesture token"
            )
        if value.startswith(SPELL_TOKEN_PREFIX):
            spelled = value[len(SPELL_TOKEN_PREFIX):]
            parts = spelled.split("-")
            if not parts or any(not is_letter_gloss(p) for p in parts):
                raise ValueError(
                    f"malformed {SPELL_TOKEN_PREFIX!r} token {value!r}: "
                    "expected single letters separated by '-'"
                )
            return value
        if value not in ACTIVE_GLOSSES:
            raise ValueError(
                f"unknown gloss {value!r}; expected one of the "
                f"{len(ACTIVE_GLOSSES)} active glosses"
            )
        return value


class SLMInputPayload(_StrictModel):
    """Everything the SLM sees for one utterance: dialogue + spotted signs."""

    context: list[ContextTurn] = Field(
        default_factory=list,
        max_length=MAX_CONTEXT_TURNS,
    )
    gestures: list[GestureToken] = Field(
        min_length=MIN_GESTURES,
        max_length=MAX_GESTURES,
    )

    def to_user_prompt(self) -> str:
        """Compact, deterministic JSON rendering used as the user turn.

        Sorted keys, no whitespace padding, ``None`` fields omitted, so the
        same payload always tokenizes to the exact same prompt string.
        """
        return json.dumps(
            self.model_dump(exclude_none=True),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def to_chatml(
        self,
        target_response: str | None = None,
        disable_thinking_prefill: bool = True,
    ) -> str:
        """Render the full Qwen3 ChatML prompt (plus optional SFT target).

        With ``disable_thinking_prefill=True`` (default) the assistant turn
        opens with an *empty* think block — Qwen3's documented way to
        disable thinking — so generation starts straight into plain spoken
        English and no think tag can ever reach the output stream.

        With ``disable_thinking_prefill=False`` and a ``target_response``
        the target is wrapped in an empty think block (think-mode SFT
        formatting, kept only for dataset-building experiments).
        """
        parts = [f"{IM_START}system\n{SLM_SYSTEM_PROMPT}{IM_END}"]
        for turn in self.context:
            parts.append(f"{IM_START}{turn.speaker}\n{turn.text}{IM_END}")
        parts.append(f"{IM_START}user\n{self.to_user_prompt()}{IM_END}")
        prefix = "".join(parts)
        head = f"{IM_START}assistant"
        if target_response is None:
            if disable_thinking_prefill:
                return prefix + head + THINKING_DISABLED_PREFILL
            return prefix + head
        if disable_thinking_prefill:
            return (
                f"{prefix}{head}{THINKING_DISABLED_PREFILL}"
                f"{target_response}{IM_END}"
            )
        return (
            f"{prefix}{head}\n{THINK_OPEN}{THINK_CLOSE}"
            f"{target_response}{IM_END}"
        )


# ---------------------------------------------------------------------------
# SLM output validation (plain spoken English only)
# ---------------------------------------------------------------------------

#: Strips closed think blocks (any content, across newlines).
_THINK_BLOCK_RE = re.compile(
    re.escape(THINK_OPEN) + ".*?" + re.escape(THINK_CLOSE),
    re.DOTALL,
)
#: Markdown headers / bullets / ordered lists at line start.
_MARKDOWN_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)")


class SLMOutput(_StrictModel):
    """Validated spoken-English utterance produced by the SLM.

    Construct directly from the raw generated text: the validator strips
    closed think blocks and rejects anything that is not plain spoken
    English within the :data:`MAX_SPOKEN_WORDS` budget.
    """

    text: str

    @field_validator("text", mode="after")
    @classmethod
    def _plain_spoken_english(cls, value: str) -> str:
        if THINK_OPEN in value and THINK_CLOSE not in value:
            raise ValueError(f"unclosed {THINK_OPEN!r} tag in SLM output")
        cleaned = _THINK_BLOCK_RE.sub(" ", value)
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
                raise ValueError(
                    f"markdown list/header in spoken output: {line!r}"
                )
        cleaned = " ".join(cleaned.split())  # normalize whitespace runs
        words = cleaned.split()
        if len(words) > MAX_SPOKEN_WORDS:
            raise ValueError(
                f"spoken output exceeds {MAX_SPOKEN_WORDS} words "
                f"(got {len(words)})"
            )
        return cleaned

    @classmethod
    def from_raw(cls, raw: str) -> SLMOutput:
        """Validate and clean raw SLM generation into a spoken utterance."""
        return cls(text=raw)


__all__ = [
    "ACTIVE_GLOSSES",
    "ACTIVE_GLOSS_TUPLE",
    "ContextTurn",
    "EMGGrip",
    "EXPECTED_ACTIVE_COUNT",
    "EXPECTED_NUM_CLASSES",
    "FIRST_ACTIVE_GLOSS",
    "GestureToken",
    "GLOSS_TO_ID",
    "ID_TO_GLOSS",
    "IDLE_GLOSS",
    "IM_END",
    "IM_START",
    "is_letter_gloss",
    "LAST_ACTIVE_GLOSS",
    "LETTER_GLOSSES",
    "load_vocabulary",
    "make_spelled_token",
    "MAX_CONTEXT_TURNS",
    "MAX_GESTURES",
    "MAX_SPOKEN_WORDS",
    "MAX_TURN_CHARS",
    "MIN_GESTURES",
    "SLMInputPayload",
    "SLMOutput",
    "SLM_SYSTEM_PROMPT",
    "SPELL_TOKEN_PREFIX",
    "THINK_CLOSE",
    "THINK_OPEN",
    "THINKING_DISABLED_PREFILL",
    "validate_label_map",
    "ValidationError",
    "Vocabulary",
]