"""Stage B1 (Model B): accumulate Model A emissions into SLM utterances.

:class:`UtteranceAccumulator` sits between the frozen Model A streaming
engine (:class:`model_a.live_spotter.LiveSpotter`) and the Model B SLM:

- it wraps any spotter exposing a duck-typed ``step(frame)`` (or
  ``process_frame(frame)``) and never touches Model A's ring buffer or
  4-stage debouncer — it only observes the emitted ``SpotEvent``-like
  results (event objects, or debug dicts carrying ``"emitted_event"``),
- it buffers non-``IDLE`` glosses, tracks an IDLE streak, and commits a
  validated :class:`SLMInputPayload` once the user has been silent for
  ``idle_commit_seconds`` (default 0.70 s = 21 frames at 30 FPS) or once
  ``max_utterance_len`` gestures are buffered,
- before a payload is built, consecutive single-letter glosses
  (``"A"``–``"Z"``) are coalesced into one fingerspelling token —
  ``['MY','NAME','F','A','I','Z']`` becomes
  ``['MY','NAME','SPELL:F-A-I-Z']`` — so Model B sees spelled content as
  one clean token while whole-word signs stay untouched,
- :meth:`UtteranceAccumulator.push_observation` feeds the same pipeline
  directly (unit tests, replay tools) without any spotter attached.

A frame counts as *idle* iff the wrapped spotter emits no event for it;
emitted events are always non-``IDLE`` signs by Model A's contract.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from model_b.slm_schema import (
    ContextTurn,
    GestureToken,
    IDLE_GLOSS,
    MAX_CONTEXT_TURNS,
    SLMInputPayload,
    is_letter_gloss,
    make_spelled_token,
)

#: Default camera/inference rate used to convert seconds -> frames.
DEFAULT_FPS: float = 30.0
#: Silence window that ends an utterance (tight bound for conversational feel).
DEFAULT_IDLE_COMMIT_SECONDS: float = 0.70
IDLE_COMMIT_SECONDS_MIN: float = 0.60
IDLE_COMMIT_SECONDS_MAX: float = 0.80
#: Safety cap on gestures per committed utterance.
DEFAULT_MAX_UTTERANCE_LEN: int = 8


def _spelled_token(run: list[GestureToken]) -> GestureToken:
    """Coalesce a letter run into one ``SPELL:`` token (mean confidence)."""
    letters = "".join(t.gloss for t in run)
    conf = sum(t.conf for t in run) / len(run)
    return GestureToken(gloss=make_spelled_token(letters), conf=conf)


def _coalesce_gesture_list(tokens: list[GestureToken]) -> list[GestureToken]:
    """Fold runs of consecutive letter glosses into single ``SPELL:`` tokens.

    Whole-word signs pass through untouched. A run of two or more
    consecutive single-letter glosses becomes one ``SPELL:A-B-C`` token;
    a lone letter becomes ``SPELL:X`` so the SLM always sees finger-spelled
    content in its unambiguous spelled form. The raw buffer is never
    mutated — coalescing happens only when a payload is built.
    """
    out: list[GestureToken] = []
    run: list[GestureToken] = []
    for tok in tokens:
        if is_letter_gloss(tok.gloss):
            run.append(tok)
            continue
        if run:
            out.append(_spelled_token(run))
            run = []
        out.append(tok)
    if run:
        out.append(_spelled_token(run))
    return out


class UtteranceAccumulator:
    """Buffers spotted glosses and commits them as SLM input payloads.

    Args:
        spotter: Live spotter exposing ``step(frame)`` (or
            ``process_frame(frame)``), e.g.
            :class:`model_a.live_spotter.LiveSpotter`. May be ``None``
            when observations are fed via :meth:`push_observation`.
        fps: Nominal stream rate; converts ``idle_commit_seconds`` into
            a frame count (0.70 s @ 30 FPS -> 21 frames).
        idle_commit_seconds: Silence length that ends an utterance; must
            lie within ``[0.60, 0.80]``.
        max_utterance_len: Auto-commit threshold — commit as soon as
            this many gestures are buffered, even without silence.
        on_utterance: Optional callback invoked with every committed
            :class:`SLMInputPayload`.

    Fingerspelling: consecutive single-letter glosses (``"A"``–``"Z"``)
    are coalesced into one ``SPELL:`` token at commit time (see
    :func:`_coalesce_gesture_list`); the raw ``buffer`` itself always
    holds the emitted gesture tokens unchanged.

    State:
        buffer: Gestures accumulated for the pending utterance.
        idle_streak: Consecutive idle observations since the last gesture.
        context: Rolling dialogue memory (never cleared by
            :meth:`reset`); each committed payload carries its last
            ``MAX_CONTEXT_TURNS`` entries.
        frames_seen: Observations fed since the last reset.
        commits: Utterances committed over this accumulator's lifetime.
        last_payload: Most recent committed payload (debug convenience).
    """

    def __init__(
        self,
        spotter: Any | None = None,
        *,
        fps: float = DEFAULT_FPS,
        idle_commit_seconds: float = DEFAULT_IDLE_COMMIT_SECONDS,
        max_utterance_len: int = DEFAULT_MAX_UTTERANCE_LEN,
        on_utterance: Callable[[SLMInputPayload], None] | None = None,
    ) -> None:
        if not (
            IDLE_COMMIT_SECONDS_MIN
            <= idle_commit_seconds
            <= IDLE_COMMIT_SECONDS_MAX
        ):
            raise ValueError(
                "idle_commit_seconds must be within "
                f"[{IDLE_COMMIT_SECONDS_MIN}, {IDLE_COMMIT_SECONDS_MAX}], "
                f"got {idle_commit_seconds}"
            )
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if max_utterance_len < 1:
            raise ValueError(
                f"max_utterance_len must be >= 1, got {max_utterance_len}"
            )
        self.spotter = spotter
        self.fps = float(fps)
        self.idle_commit_seconds = float(idle_commit_seconds)
        self.idle_commit_frames = max(
            1, round(self.idle_commit_seconds * self.fps)
        )
        self.max_utterance_len = int(max_utterance_len)
        self.on_utterance = on_utterance
        self.context: list[ContextTurn] = []
        if spotter is not None:
            step_fn = getattr(spotter, "step", None) or getattr(
                spotter, "process_frame", None
            )
            if step_fn is None:
                raise TypeError(
                    "spotter must expose step(frame) or "
                    f"process_frame(frame); got {type(spotter).__name__}"
                )
        else:
            step_fn = None
        self._step_fn = step_fn
        self.buffer: list[GestureToken] = []
        self.idle_streak = 0
        self.frames_seen = 0
        self.commits = 0
        self.last_payload: SLMInputPayload | None = None

    # -- feeding ---------------------------------------------------------

    def step(self, frame: Any) -> SLMInputPayload | None:
        """Feed one frame through the wrapped spotter and accumulate.

        Returns the committed :class:`SLMInputPayload` when this frame
        completes an utterance, else ``None``. A debug dict returned by
        the spotter is unwrapped via its ``"emitted_event"`` key.
        """
        if self._step_fn is None:
            raise RuntimeError(
                "no spotter attached; feed observations via "
                "push_observation() instead"
            )
        self.frames_seen += 1
        result = self._step_fn(frame)
        if isinstance(result, dict):
            event = result.get("emitted_event")
        else:
            event = result
        if event is None:
            return self._on_idle()
        gloss = getattr(event, "gloss", None)
        if gloss is None:
            raise TypeError(
                f"spotter event {event!r} exposes no 'gloss' attribute"
            )
        conf = float(getattr(event, "conf", 1.0))
        emg = getattr(event, "emg_grip", None)
        return self._on_gloss(gloss, conf, emg)

    def push_observation(
        self,
        gloss: str,
        conf: float = 1.0,
        emg_grip: Any = None,
    ) -> SLMInputPayload | None:
        """Feed one observation directly (unit tests, replay tools).

        ``gloss="IDLE"`` counts as an idle frame; any other gloss is
        validated and buffered exactly like an emitted spotter event.
        """
        self.frames_seen += 1
        return self._on_gloss(gloss, float(conf), emg_grip)

    # -- utterance state machine -----------------------------------------

    def _on_gloss(
        self,
        gloss: str,
        conf: float,
        emg_grip: Any = None,
    ) -> SLMInputPayload | None:
        if gloss == IDLE_GLOSS:
            return self._on_idle()
        token = GestureToken(gloss=gloss, conf=conf, emg_grip=emg_grip)
        self.buffer.append(token)
        self.idle_streak = 0
        if len(self.buffer) >= self.max_utterance_len:
            return self._commit()
        return None

    def _on_idle(self) -> SLMInputPayload | None:
        self.idle_streak += 1
        if self.idle_streak >= self.idle_commit_frames and self.buffer:
            return self._commit()
        return None

    def _commit(
        self,
        context: list[ContextTurn] | None = None,
    ) -> SLMInputPayload:
        window = self.context if context is None else list(context)
        payload = SLMInputPayload(
            context=window[-MAX_CONTEXT_TURNS:],
            gestures=_coalesce_gesture_list(self.buffer),
        )
        self.buffer.clear()
        self.idle_streak = 0
        self.commits += 1
        self.last_payload = payload
        if self.on_utterance is not None:
            self.on_utterance(payload)
        return payload

    # -- public controls ---------------------------------------------------

    def append_context(self, speaker: Literal["partner", "user"], text: str) -> ContextTurn:
        """Append a dialogue turn to the rolling context memory."""
        turn = ContextTurn(speaker=speaker, text=text)
        self.context.append(turn)
        return turn

    def flush(
        self,
        context: list[ContextTurn] | None = None,
    ) -> SLMInputPayload | None:
        """Commit the pending utterance now (``None`` if nothing buffered)."""
        if not self.buffer:
            return None
        return self._commit(context=context)

    def reset(self, reset_spotter: bool = True) -> None:
        """Clear per-utterance state (buffer, streak, frame counter).

        Dialogue ``context`` is intentionally preserved across resets —
        it is the conversation memory, not utterance state. With
        ``reset_spotter=True`` and a spotter exposing ``reset()``, the
        wrapped spotter is reset too (Model A stays the sole owner of
        its own ring-buffer/debounce state).
        """
        self.buffer.clear()
        self.idle_streak = 0
        self.frames_seen = 0
        self.last_payload = None
        if reset_spotter and self.spotter is not None:
            spotter_reset = getattr(self.spotter, "reset", None)
            if callable(spotter_reset):
                spotter_reset()

    @property
    def pending_count(self) -> int:
        """Number of gestures buffered for the pending utterance."""
        return len(self.buffer)
