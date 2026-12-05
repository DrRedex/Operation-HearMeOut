"""Stage B2 (Model B): deterministic sensor-noise injection for SLM training.

The Translator SLM must keep producing the right spoken utterance even
when Model A's streaming pipeline misbehaves, so the synthetic dataset
corrupts a controlled 25-30% of examples with *realistic sensor errors*:

- ``drop`` — a debounced emission never fires, so a secondary gloss
  disappears from a multi-sign utterance (never below one gesture),
- ``duplicate`` — the debouncer re-fires, repeating one gloss token with
  a plausible confidence,
- ``confusable_swap`` — the spotter confuses a sign for a phonetically,
  visually, or semantically similar *valid* gloss from
  ``ACTIVE_GLOSSES`` and scores it in the low-confidence band
  ``[0.35, 0.55]`` while the remaining clean tokens stay high.

Fingerspelling corruptions (only ever applied *inside* a coalesced
``SPELL:`` token — whole-word sign behavior is untouched):

- ``letter_drop`` — a single letter emission never fires, so an interior
  letter vanishes (``SPELL:F-A-I-Z`` -> ``SPELL:F-A-Z``),
- ``letter_duplicate`` — the debouncer re-fires one letter
  (``SPELL:N-O-A-H`` -> ``SPELL:N-O-O-A-H``),
- ``letter_swap`` — a letter is confused for a handshape-similar letter
  (``M``/``N``, ``A``/``S``, ...) and the whole spelled token is scored in
  the low-confidence band ``[0.35, 0.55]``.

Ground-truth ``target_response`` and ``context`` turns are preserved in
every case: the model must use the 3-turn conversation context to
disambiguate noisy, low-confidence glosses. Every output gloss goes
through :class:`GestureToken` validation, so only the active signs
and ``SPELL:``-prefixed spelled tokens are ever produced and ``IDLE``
is never a gesture.

:class:`NoiseInjector` is fully deterministic given its ``seed``.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from model_b.slm_schema import (
    ACTIVE_GLOSSES,
    GestureToken,
    IDLE_GLOSS,
    SPELL_TOKEN_PREFIX,
    is_letter_gloss,
    make_spelled_token,
)

#: Low-confidence band stamped onto confusable-swap tokens.
SWAP_CONF_MIN: float = 0.35
SWAP_CONF_MAX: float = 0.55
#: Confidence band for clean, un-corrupted tokens.
CLEAN_CONF_MIN: float = 0.76
CLEAN_CONF_MAX: float = 0.98

#: Named EMG grip values allowed by the schema (plus continuous floats).
NAMED_GRIPS: tuple[str, ...] = ("rest", "open", "pinch", "power")

#: Phonetically / visually / semantically confusable sign groups. Every
#: sign gloss appears in at least one group (asserted at import time)
#: so a swap can always pick a valid, realistic substitute.
_CONFUSABLE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("HELLO", "GOODBYE"),                              # greeting waves
    ("PLEASE", "THANK_YOU", "SORRY"),                  # polite, chest-adjacent
    ("YES", "NO"),                                     # head-nod opposition
    ("STOP", "WAIT"),                                  # flat-hand halts
    ("HELP", "CALL"),                                  # requests for assistance
    ("WANT", "NEED"),                                  # semantically close
    ("LIKE", "DONT_LIKE"),                             # thumbs in/out
    ("GOOD", "BAD"),                                   # thumb up/down
    ("HAPPY", "SAD"),                                  # affect + handshape
    ("PAIN", "TIRED"),                                 # malaise states
    ("HUNGRY", "THIRSTY"),                             # needs near the mouth
    ("WATER", "FOOD"),                                 # consumables
    ("MORE", "FINISHED"),                              # quantity/state motion
    ("HOME", "WORK", "SCHOOL", "BATHROOM"),            # destination signs
    ("DOCTOR", "EMERGENCY", "PAIN"),                   # medical / urgent
    ("WHAT", "WHERE", "WHEN", "WHO", "HOW"),           # question handshapes
    ("NAME", "WHAT"),                                  # "what is your name?"
    ("UNDERSTAND", "HELP", "WHAT"),                    # comprehension signs
)

#: Confusable fingerspelling handshapes for the 26 letter glosses. Letters
#: share small handshape families (fist, open-palm, index-pointing, pinky,
#: split-finger, ...) so a swap can substitute one letter for another
#: realistic one. Every letter appears in at least one group (asserted at
#: import time together with :data:`_CONFUSABLE_GROUPS`).
_LETTER_CONFUSABLE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("A", "S", "T"),      # fist family: thumb across / under / out
    ("B", "D", "F"),      # open-palm family: flat / one finger / thumb pinch
    ("C", "O"),           # curved-hand family
    ("E", "S"),           # compact closed digits
    ("G", "H", "Q"),      # index-pointing family (Q points down)
    ("I", "J", "Y"),      # pinky-extended family
    ("K", "P", "V"),      # split-finger family (index+middle raised)
    ("L", "U"),           # raised index vs index+middle
    ("M", "N"),           # folded-finger family
    ("R", "X"),           # crossed / twisted index fingers
    ("W", "K"),           # multi-finger raised family
    ("Z", "Q"),           # tracing / downward index
)

#: gloss -> confusable partners (all valid active glosses), built from the
#: groups above (signs + letters); the intermediate sets are
#: frozenset-ized at the end.
_partner_sets: dict[str, set[str]] = {}
for _group in (*_CONFUSABLE_GROUPS, *_LETTER_CONFUSABLE_GROUPS):
    _members = set(_group)
    for _g in _group:
        _partner_sets.setdefault(_g, set()).update(_members - {_g})
CONFUSABLES: dict[str, frozenset[str]] = {
    _g: frozenset(v) for _g, v in sorted(_partner_sets.items())
}

#: Import-time invariant: every active gloss has >= 1 confusable partner,
#: so :meth:`NoiseInjector` can always perform a valid swap.
_GLOSSES_WITHOUT_PARTNER = [
    g for g in ACTIVE_GLOSSES if not CONFUSABLES.get(g)
]
assert not _GLOSSES_WITHOUT_PARTNER, (
    f"confusable map misses: {_GLOSSES_WITHOUT_PARTNER}"
)
assert IDLE_GLOSS not in CONFUSABLES, "IDLE must never be a swap target"


def _spell_letters(gloss: str) -> list[str] | None:
    """Letter spans of a ``SPELL:`` token (``["F", "A", "I", "Z"]``) or ``None``.

    Returns ``None`` for any non-spelled gloss (whole-word signs, single
    letter glosses) or a malformed ``SPELL:`` token.
    """
    if not gloss.startswith(SPELL_TOKEN_PREFIX):
        return None
    parts = gloss[len(SPELL_TOKEN_PREFIX):].split("-")
    if not parts or any(not is_letter_gloss(p) for p in parts):
        return None
    return parts


class NoiseInjector:
    """Deterministic, seed-controlled corruption of gesture sequences.

    Args:
        seed: Seed for the internal :class:`random.Random` stream.
        target_rate: Probability that an example is corrupted; the actual
            corrupted share over a large batch lands near this value
            (the Stage B2 verify enforces ``[0.25, 0.30]`` at 0.275).
        rng: Optional caller-owned ``random.Random``; overrides ``seed``.
    """

    #: Operation names written to each corrupted record's ``noise_ops``.
    OP_DROP = "drop"
    OP_DUPLICATE = "duplicate"
    OP_CONFUSABLE_SWAP = "confusable_swap"
    OP_LETTER_DROP = "letter_drop"
    OP_LETTER_DUPLICATE = "letter_duplicate"
    OP_LETTER_SWAP = "letter_swap"
    #: Whole-token ops first (backwards compatible), letter ops last.
    OPS: tuple[str, ...] = (
        OP_DROP,
        OP_DUPLICATE,
        OP_CONFUSABLE_SWAP,
        OP_LETTER_DROP,
        OP_LETTER_DUPLICATE,
        OP_LETTER_SWAP,
    )

    def __init__(
        self,
        seed: int = 0,
        target_rate: float = 0.275,
        rng: random.Random | None = None,
    ) -> None:
        if not 0.0 < target_rate < 1.0:
            raise ValueError(
                f"target_rate must be in (0, 1), got {target_rate}"
            )
        self.seed = int(seed)
        self.target_rate = float(target_rate)
        self.rng = rng if rng is not None else random.Random(self.seed)
        self.checked = 0
        self.corrupted = 0
        self.op_counts: Counter[str] = Counter()

    # -- statistics -------------------------------------------------------

    @property
    def corrupted_fraction(self) -> float:
        """Share of examples corrupted since construction (0.0 if none fed)."""
        return self.corrupted / self.checked if self.checked else 0.0

    # -- public API -------------------------------------------------------

    def maybe_corrupt(
        self,
        context: list[Any],
        gestures: list[GestureToken],
        target_response: str,
    ) -> tuple[list[Any], list[GestureToken], list[str]]:
        """Return ``(context, gestures, noise_ops)`` for one example.

        ``context`` and ``target_response`` pass through untouched; only
        ``gestures`` may be corrupted. The returned ``noise_ops`` list is
        empty for clean examples and holds exactly one operation name for
        corrupted ones.
        """
        self.checked += 1
        if self.rng.random() >= self.target_rate:
            return context, list(gestures), []
        feasible = [op for op in self.OPS if self._feasible(op, gestures)]
        op = self.rng.choice(feasible)
        self.corrupted += 1
        self.op_counts[op] += 1
        return context, self._apply(op, gestures), [op]

    def attach_emg_grips(
        self,
        gestures: list[GestureToken],
        p_attach: float = 0.35,
    ) -> list[GestureToken]:
        """Attach optional ``emg_grip`` to a subset of tokens.

        Uses the same deterministic stream; grip values are schema-valid
        named grips or continuous floats in ``[0.0, 1.0]``. Tokens that
        already carry a grip are left untouched.
        """
        out: list[GestureToken] = []
        for token in gestures:
            if token.emg_grip is None and self.rng.random() < p_attach:
                if self.rng.random() < 0.4:
                    grip: Any = self.rng.choice(NAMED_GRIPS)
                else:
                    grip = round(self.rng.uniform(0.0, 1.0), 2)
                token = token.model_copy(update={"emg_grip": grip})
            out.append(token)
        return out

    # -- internals ---------------------------------------------------------

    def _feasible(self, op: str, gestures: list[GestureToken]) -> bool:
        if op == self.OP_DROP:
            # Dropping a secondary (non-first) gloss keeps >= 1 gesture
            # and requires a multi-sign sequence to remove something.
            return len(gestures) >= 2
        if op == self.OP_LETTER_DROP:
            # Needs an interior letter to remove (>= 3 letters) so the
            # spelled token always keeps >= 2 letters.
            return any(
                len(parts) >= 3
                for t in gestures
                if (parts := _spell_letters(t.gloss))
            )
        if op == self.OP_LETTER_DUPLICATE:
            return any(
                len(parts) >= 2
                for t in gestures
                if (parts := _spell_letters(t.gloss))
            )
        if op == self.OP_LETTER_SWAP:
            return any(_spell_letters(t.gloss) for t in gestures)
        return True  # duplicate and swap are always feasible

    def _apply(
        self, op: str, gestures: list[GestureToken]
    ) -> list[GestureToken]:
        if op == self.OP_DROP:
            return self._drop(gestures)
        if op == self.OP_DUPLICATE:
            return self._duplicate(gestures)
        if op == self.OP_CONFUSABLE_SWAP:
            return self._swap(gestures)
        if op == self.OP_LETTER_DROP:
            return self._letter_drop(gestures)
        if op == self.OP_LETTER_DUPLICATE:
            return self._letter_duplicate(gestures)
        if op == self.OP_LETTER_SWAP:
            return self._letter_swap(gestures)
        raise ValueError(f"unknown noise op {op!r}")

    def _drop(self, gestures: list[GestureToken]) -> list[GestureToken]:
        idx = self.rng.randrange(1, len(gestures))  # never drop the first
        return list(gestures[:idx]) + list(gestures[idx + 1:])

    def _duplicate(self, gestures: list[GestureToken]) -> list[GestureToken]:
        idx = self.rng.randrange(len(gestures))
        token = gestures[idx]
        # Debouncer re-fire: same gloss, plausible confidence in-band.
        dup_conf = round(
            min(token.conf, self.rng.uniform(0.70, 0.92)), 2
        )
        dup = token.model_copy(update={"conf": dup_conf})
        return list(gestures[: idx + 1]) + [dup] + list(gestures[idx + 1:])

    def _swap(self, gestures: list[GestureToken]) -> list[GestureToken]:
        # Only tokens whose gloss has a confusable partner can be swapped;
        # composite tokens (e.g. ``SPELL:F-A-I-Z``) never have one, so
        # fall back to duplicating instead of crashing mid-pipeline.
        candidates = [
            idx
            for idx, token in enumerate(gestures)
            if CONFUSABLES.get(token.gloss)
        ]
        if not candidates:
            return self._duplicate(gestures)
        idx = self.rng.choice(candidates)
        original = gestures[idx].gloss
        partner = self.rng.choice(sorted(CONFUSABLES[original]))
        swapped = GestureToken(
            gloss=partner,
            conf=round(self.rng.uniform(SWAP_CONF_MIN, SWAP_CONF_MAX), 2),
        )
        return list(gestures[:idx]) + [swapped] + list(gestures[idx + 1:])

    # -- fingerspelling (letter-level) corruptions -------------------------

    def _letter_drop(self, gestures: list[GestureToken]) -> list[GestureToken]:
        # A debounced letter emission never fires: remove one *interior*
        # letter so the spelled token keeps its first/last letters.
        spell_idx = [
            i for i, t in enumerate(gestures)
            if len(_spell_letters(t.gloss) or ()) >= 3
        ]
        idx = self.rng.choice(spell_idx)
        token = gestures[idx]
        letters = _spell_letters(token.gloss)
        assert letters is not None and len(letters) >= 3  # membership above
        drop_at = self.rng.randrange(1, len(letters) - 1)
        kept = letters[:drop_at] + letters[drop_at + 1:]
        return list(gestures[:idx]) + [
            token.model_copy(update={"gloss": make_spelled_token("".join(kept))})
        ] + list(gestures[idx + 1:])

    def _letter_duplicate(self, gestures: list[GestureToken]) -> list[GestureToken]:
        # The debouncer re-fires one letter inside the spelled token;
        # confidence drops like a whole-token re-fire.
        spell_idx = [
            i for i, t in enumerate(gestures)
            if len(_spell_letters(t.gloss) or ()) >= 2
        ]
        idx = self.rng.choice(spell_idx)
        token = gestures[idx]
        letters = _spell_letters(token.gloss)
        assert letters is not None and len(letters) >= 2  # membership above
        dup_at = self.rng.randrange(len(letters))
        doubled = letters[:dup_at] + [letters[dup_at]] + letters[dup_at:]
        dup_conf = round(
            min(token.conf, self.rng.uniform(0.70, 0.92)), 2
        )
        return list(gestures[:idx]) + [
            token.model_copy(update={
                "gloss": make_spelled_token("".join(doubled)),
                "conf": dup_conf,
            })
        ] + list(gestures[idx + 1:])

    def _letter_swap(self, gestures: list[GestureToken]) -> list[GestureToken]:
        # One letter is misread as a handshape-confusable letter (M/N,
        # A/S, ...); the whole spelled token is scored low-confidence so
        # the SLM must lean on dialogue context to recover the word.
        spell_idx = [
            i for i, t in enumerate(gestures)
            if _spell_letters(t.gloss) is not None
        ]
        idx = self.rng.choice(spell_idx)
        token = gestures[idx]
        letters = _spell_letters(token.gloss)
        assert letters is not None  # membership above
        swap_at = self.rng.randrange(len(letters))
        partner = self.rng.choice(sorted(CONFUSABLES[letters[swap_at]]))
        swapped = letters[:swap_at] + [partner] + letters[swap_at + 1:]
        conf = round(self.rng.uniform(SWAP_CONF_MIN, SWAP_CONF_MAX), 2)
        return list(gestures[:idx]) + [
            token.model_copy(update={
                "gloss": make_spelled_token("".join(swapped)),
                "conf": conf,
            })
        ] + list(gestures[idx + 1:])
