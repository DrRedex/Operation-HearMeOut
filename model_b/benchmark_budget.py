"""Stage B7 (Model B): latency & memory budget profiler.

Profiles the edge pipeline against **two separated latency budgets**:

- per-frame / per-step sensor budget — :data:`BUDGET_MS` (33.0 ms) for
  30 FPS operation on the Jetson Orin Nano, applied to the frame-level
  stages in :data:`FRAME_STAGE_NAMES` (``utterance_buffer``,
  ``context_lookup``),
- utterance-level LLM+TTS round-trip budget —
  :data:`UTTERANCE_BUDGET_MS` (2.5 s) for one full sign input -> spoken
  audio turn, applied to the :data:`UTTERANCE_STAGE_NAMES` stages
  (``slm_translate``, ``tts_chunk``, ``turn_end_to_end``).

Each stage reports ``p50`` / ``p95`` / ``max`` milliseconds plus
``within_budget`` flags against its own class budget (per-stage
``budget_ms`` in the report). A structured, JSON-serializable report
(:func:`run_benchmark`) includes the report-level per-frame gate
(``budget_ms``) + Hz (``budget_hz``), the utterance gate
(``utterance_budget_ms``), per-class aggregate flags, and an optional
memory snapshot. Everything runs on **mock/stubbed components by
default** (deterministic, no GPU, no GGUF, no external services), while
callers can inject live components — the same callables the orchestrator
uses — for real hardware profiling.

Percentiles use linear interpolation between closest ranks (NumPy-style),
so results are deterministic and independently verifiable.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from model_b.asr_context import ASRContextBuffer
from model_b.jetson_runner import system_ram_available_bytes, system_ram_bytes
from model_b.orchestrator import MockTranslatorClient, SpeechOrchestrator
from model_b.slm_schema import ContextTurn, GestureToken, SLMInputPayload, SLMOutput
from model_b.tts_output import TTSOutput
from model_b.utterance_buffer import UtteranceAccumulator

#: Hard per-frame / per-step latency budget (ms) for 30 FPS operation.
BUDGET_MS: float = 33.0

#: Utterance-level LLM+TTS round-trip budget (ms): one full sign input ->
#: spoken audio turn. SLM inference + TTS synthesis span many frames, so
#: this is gated separately from the per-frame sensor budget.
UTTERANCE_BUDGET_MS: float = 2500.0

#: Canonical pipeline stage order.
STAGE_NAMES: tuple[str, ...] = (
    "utterance_buffer",
    "context_lookup",
    "slm_translate",
    "tts_chunk",
    "turn_end_to_end",
)

#: Stages that run once per sensor frame (30 Hz); gated by BUDGET_MS.
FRAME_STAGE_NAMES: frozenset[str] = frozenset(
    ("utterance_buffer", "context_lookup")
)

#: Stages that run once per utterance (LLM + TTS round trip); gated by
#: UTTERANCE_BUDGET_MS.
UTTERANCE_STAGE_NAMES: frozenset[str] = frozenset(
    ("slm_translate", "tts_chunk", "turn_end_to_end")
)


# ---------------------------------------------------------------------------
# Percentiles & statistics
# ---------------------------------------------------------------------------


def percentile(values: Iterable[float], p: float) -> float:
    """Linear-interpolated percentile (NumPy-style closest-rank method).

    Deterministic and dependency-free: sorts the samples and interpolates
    between the two ranks bracketing the ``p``-th percentile.
    """
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    if len(data) == 1:
        return data[0]
    rank = (len(data) - 1) * (float(p) / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return data[lo]
    frac = rank - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def compute_stats(
    samples_ms: Iterable[float],
    budget_ms: float = BUDGET_MS,
) -> dict[str, Any]:
    """Compute p50/p95/max latency stats plus budget-compliance flags."""
    data = sorted(float(v) for v in samples_ms)
    n = len(data)
    if n == 0:
        return {
            "n": 0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "budget_ms": float(budget_ms),
            "within_budget": True,
            "hard_within_budget": True,
        }
    return {
        "n": n,
        "min_ms": round(data[0], 4),
        "max_ms": round(data[-1], 4),
        "mean_ms": round(sum(data) / n, 4),
        "p50_ms": round(percentile(data, 50.0), 4),
        "p95_ms": round(percentile(data, 95.0), 4),
        "p99_ms": round(percentile(data, 99.0), 4),
        "budget_ms": float(budget_ms),
        #: p95 under budget (primary SLO gate).
        "within_budget": percentile(data, 95.0) <= float(budget_ms),
        #: every single sample under budget (hard gate).
        "hard_within_budget": data[-1] <= float(budget_ms),
    }


def time_stage(
    fn: Callable[[], Any],
    n_samples: int = 50,
    budget_ms: float = BUDGET_MS,
    warmup: int = 1,
) -> dict[str, Any]:
    """Time ``fn`` ``n_samples`` times and return stats + raw samples."""
    for _ in range(max(0, warmup)):
        fn()
    samples: list[float] = []
    for _ in range(max(1, n_samples)):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    stats = compute_stats(samples, budget_ms=budget_ms)
    return {"stage": getattr(fn, "__name__", "stage"), "samples_ms": samples, **stats}


# ---------------------------------------------------------------------------
# Default stubbed stage workloads
# ---------------------------------------------------------------------------


def _sample_payload() -> SLMInputPayload:
    return SLMInputPayload(
        context=[ContextTurn(speaker="partner", text="What would you like?")],
        gestures=[GestureToken(gloss="WATER", conf=0.93)],
    )


def default_stage_fns() -> dict[str, Callable[[], Any]]:
    """Deterministic mock stage workloads (no GPU, GGUF, or services)."""
    asr = ASRContextBuffer()
    tts = TTSOutput()

    def utterance_buffer() -> None:
        acc = UtteranceAccumulator()
        for gloss in ("HELLO", "WATER", "IDLE", "IDLE", "IDLE"):
            acc.push_observation(gloss, conf=0.95)

    def context_lookup() -> None:
        asr.add_turn("partner", "What would you like?")
        asr.turns()[-3:]

    def slm_translate() -> None:
        MockTranslatorClient().complete(_sample_payload())

    def tts_chunk() -> None:
        for chunk in tts.synthesize_stream("I would like a glass of water."):
            if len(chunk) > 0:
                break

    def turn_end_to_end() -> None:
        payload = _sample_payload()
        raw = MockTranslatorClient().complete(payload)
        spoken = SLMOutput(text=raw).text
        next(iter(tts.synthesize_stream(spoken)), None)

    return {
        "utterance_buffer": utterance_buffer,
        "context_lookup": context_lookup,
        "slm_translate": slm_translate,
        "tts_chunk": tts_chunk,
        "turn_end_to_end": turn_end_to_end,
    }


# ---------------------------------------------------------------------------
# Memory snapshot
# ---------------------------------------------------------------------------


def memory_snapshot() -> dict[str, int]:
    """Process RSS + system RAM totals (best-effort, cross-platform)."""
    rss = 0
    try:
        import resource

        # ru_maxrss is KiB on Linux, bytes on macOS; scale modest KiB values.
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if rss < 2**40:  # KiB-range value -> convert to bytes
            rss *= 1024
    except (ImportError, AttributeError, OSError):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                        break
        except OSError:
            rss = 0
    return {
        "process_rss_bytes": int(rss),
        "system_total_bytes": int(system_ram_bytes()),
        "system_available_bytes": int(system_ram_available_bytes()),
    }


# ---------------------------------------------------------------------------
# Full report & orchestrator integration
# ---------------------------------------------------------------------------


def run_benchmark(
    stage_fns: Mapping[str, Callable[[], Any]] | None = None,
    *,
    n_samples: int = 50,
    budget_ms: float = BUDGET_MS,
    utterance_budget_ms: float = UTTERANCE_BUDGET_MS,
    memory_snapshot_enabled: bool = True,
) -> dict[str, Any]:
    """Profile every stage and emit a JSON-serializable budget report.

    ``budget_ms`` gates the per-frame stages (:data:`FRAME_STAGE_NAMES`);
    ``utterance_budget_ms`` gates the utterance-level LLM+TTS stages
    (:data:`UTTERANCE_STAGE_NAMES`). Report-level ``budget_ms`` stays the
    nominal per-frame gate so ``budget_hz`` reflects the 30 FPS sensor
    rate, and each stage carries its own measured-against ``budget_ms``.
    """
    fns = dict(stage_fns) if stage_fns is not None else default_stage_fns()
    stages: dict[str, Any] = {}
    overall = True
    for name in STAGE_NAMES:
        if name not in fns:
            continue
        stage_budget = budget_ms if name in FRAME_STAGE_NAMES else utterance_budget_ms
        timed = time_stage(fns[name], n_samples=n_samples, budget_ms=stage_budget)
        timed.pop("samples_ms", None)  # keep the report compact
        stages[name] = timed
        overall = overall and bool(timed["within_budget"])
    frame_overall = (
        all(
            bool(s["within_budget"])
            for n, s in stages.items()
            if n in FRAME_STAGE_NAMES
        )
        if any(n in FRAME_STAGE_NAMES for n in stages)
        else None
    )
    utterance_overall = (
        all(
            bool(s["within_budget"])
            for n, s in stages.items()
            if n in UTTERANCE_STAGE_NAMES
        )
        if any(n in UTTERANCE_STAGE_NAMES for n in stages)
        else None
    )
    report: dict[str, Any] = {
        "budget_ms": float(budget_ms),
        "budget_hz": round(1000.0 / float(budget_ms), 1) if budget_ms > 0 else None,
        "utterance_budget_ms": float(utterance_budget_ms),
        "n_samples": int(n_samples),
        "stages": stages,
        "overall_within_budget": overall,
        "overall_hard_within_budget": all(
            s.get("hard_within_budget", False) for s in stages.values()
        )
        if stages
        else False,
        #: Per-class p95 aggregates (None when no stage of that class ran).
        "frame_stages_within_budget": frame_overall,
        "utterance_stages_within_budget": utterance_overall,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if memory_snapshot_enabled:
        report["memory_snapshot"] = memory_snapshot()
    return report


def benchmark_speech_orchestrator(
    orchestrator: SpeechOrchestrator | None = None,
    *,
    n_turns: int = 10,
    budget_ms: float = UTTERANCE_BUDGET_MS,
) -> dict[str, Any]:
    """Measure full orchestrator turns (sign input -> spoken audio).

    Each turn feeds two glosses plus enough IDLE frames to force a
    ``0.70 s`` commit (21 frames @ 30 FPS), driving the accumulator,
    context lookup, mock/local translator, ASR context update and TTS
    streaming exactly like the live edge loop. Gated against the
    utterance-level round-trip budget (:data:`UTTERANCE_BUDGET_MS`) by
    default; pass ``budget_ms`` explicitly to gate against another value.
    """
    orch = orchestrator or SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    samples: list[float] = []
    last: Any = None
    for _ in range(max(1, n_turns)):
        start = time.perf_counter()
        orch.push_observation("HELLO", conf=0.96)
        orch.push_observation("WATER", conf=0.93)
        result = None
        for _ in range(21):
            result = orch.push_observation("IDLE")
        samples.append((time.perf_counter() - start) * 1000.0)
        if result is not None:
            last = result
    stats = compute_stats(samples, budget_ms=budget_ms)
    return {
        "stage": "turn_end_to_end",
        "n_turns": int(n_turns),
        "last_spoken_text": getattr(last, "spoken_text", None),
        "last_chunk_count": int(getattr(last, "chunk_count", 0)),
        "last_bytes_emitted": int(getattr(last, "bytes_emitted", 0)),
        **stats,
    }


__all__ = [
    "BUDGET_MS",
    "FRAME_STAGE_NAMES",
    "STAGE_NAMES",
    "UTTERANCE_BUDGET_MS",
    "UTTERANCE_STAGE_NAMES",
    "benchmark_speech_orchestrator",
    "compute_stats",
    "default_stage_fns",
    "memory_snapshot",
    "percentile",
    "run_benchmark",
    "time_stage",
]
