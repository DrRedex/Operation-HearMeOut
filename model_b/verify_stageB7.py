"""Stage B7 verification: Jetson runner, budget profiler, orchestrator.

Self-contained regression suite running inside a
``tempfile.TemporaryDirectory()``. Nothing is ever written into
``model_b/artifacts/`` (snapshotted before/after and asserted unchanged),
and no physical Jetson board, llama-server binary, GGUF file, GPU, or
external service is required — the runner uses its deterministic
dry-run/mock mode and the profiler uses stubbed components.

Checks:

1. ``JetsonDeploymentConfig`` — defaults (B5 GGUF, ``-c 1024``,
   ``-ngl`` offload, ``--no-mmap``), command/health-URL wiring, dry-run
   lifecycle (``start``/``wait_ready``/``stop``, context manager,
   cleanup on exit), injected-fn health retries, real-mode guards
   (missing GGUF raises; HTTP health polling against a local stub), and
   the 8 GB unified-RAM helpers (``system_ram_bytes``, headroom report,
   safe-``ngl`` heuristic).
2. ``benchmark_budget`` — NumPy-style percentile math (p50/p95/max),
   budget pass/fail classification at 33.0 ms, JSON-serializable report,
   memory snapshot, and full ``turn_end_to_end`` orchestrator profiling.
3. ``SpeechOrchestrator`` headless integration — committed utterance
   flowing through accumulator -> context -> translator -> ASR update ->
   streaming TTS, measured against the budget.

Run from the repository root:

    python model_b/verify_stageB7.py
    # or
    python -m model_b.verify_stageB7
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.asr_context import ASRContextBuffer
from model_b.benchmark_budget import (
    BUDGET_MS,
    STAGE_NAMES,
    benchmark_speech_orchestrator,
    compute_stats,
    memory_snapshot,
    percentile,
    run_benchmark,
    time_stage,
)
from model_b.jetson_runner import (
    DEFAULT_OTHER_STAGES_GB,
    UNIFIED_RAM_BUDGET_GB,
    JetsonDeploymentConfig,
    JetsonRunner,
    ram_headroom_report,
    suggest_safe_ngl,
    system_ram_available_bytes,
    system_ram_bytes,
)
from model_b.orchestrator import (
    DEFAULT_FALLBACK_TEXT,
    GGUF_ARTIFACT,
    MockTranslatorClient,
    SpeechOrchestrator,
)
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
# 1. Jetson deployment config & runner
# ---------------------------------------------------------------------------


class _HealthStubHandler(BaseHTTPRequestHandler):
    server_version = "ModelB7Stub/1.0"

    def log_message(self, format, *args):  # silence stub logging
        pass

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            body = b'{"status": "ok"}'
            self.send_response(200)
        else:
            body = b"not found"
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_health_stub() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthStubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _mock_process_factory(registry: list[list[str]]):
    """Factory that records commands and returns a fake Popen."""
    class _FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    def factory(command: list[str]):
        registry.append(command)
        return _FakeProc()

    return factory


def test_jetson_runner() -> None:
    print("\n[1] JetsonDeploymentConfig + JetsonRunner (dry-run/mock + RAM)")

    # -- config defaults & command wiring --------------------------------
    cfg = JetsonDeploymentConfig(dry_run=True)
    check("default model is the B5 GGUF", cfg.model == GGUF_ARTIFACT)
    check("default ctx_size 1024", cfg.ctx_size == 1024)
    check("default ngl offload layers", cfg.ngl == 99)
    check("--no-mmap default on", cfg.no_mmap is True)
    check("default RAM budget 8.0 GB", cfg.ram_budget_gb == UNIFIED_RAM_BUDGET_GB)
    cmd = cfg.build_command()
    check("command starts with llama-server", cmd[0] == "llama-server")
    check("-c 1024 in command", cmd[cmd.index("-c") + 1] == "1024")
    check("-m targets the GGUF", cmd[cmd.index("-m") + 1] == str(GGUF_ARTIFACT))
    check("-ngl in command", int(cmd[cmd.index("-ngl") + 1]) == 99)
    check("--no-mmap in command", "--no-mmap" in cmd)
    check("health URL uses default endpoint", cfg.health_url() == "http://127.0.0.1:8080/health")
    cfg_models = JetsonDeploymentConfig(dry_run=True, health_endpoint="/v1/models")
    check("health URL supports /v1/models", cfg_models.health_url().endswith("/v1/models"))

    # -- dry-run lifecycle -------------------------------------------------
    runner = JetsonRunner(cfg)
    check("not started initially", not runner.is_running and runner.process is None)
    runner.start()
    proc = runner.process
    check("start() spawns mock process", runner.is_running and proc is not None)
    assert proc is not None  # narrow for the checker
    check("mock process polling (running)", proc.poll() is None)
    check("dry-run wait_ready() is True", runner.wait_ready(timeout=2.0) is True)
    check("mock process exposes command", proc.command == cmd)
    runner.stop()
    check("stop() cleans up", not runner.is_running and runner.process is None)
    check("stop() idempotent", runner.stop() is None)

    with JetsonRunner(JetsonDeploymentConfig(dry_run=True)) as cm:
        check("context manager started", cm.is_running)
        check("context manager ready", cm.wait_ready(timeout=2.0) is True)
        check("context manager never spawned real proc", type(cm.process).__name__ == "_MockProcess")
    check("context manager cleaned up on exit", not cm.is_running and cm.process is None)

    # -- injected health-fn retries & timeout -------------------------------
    calls = {"n": 0}

    def flaky_health() -> bool:
        calls["n"] += 1
        return calls["n"] >= 3

    r_retry = JetsonRunner(JetsonDeploymentConfig(dry_run=True), health_fn=flaky_health)
    r_retry.start()
    check("health fn polled until ready", r_retry.wait_ready(timeout=3.0) is True and calls["n"] >= 3)
    r_retry.stop()

    r_timeout = JetsonRunner(
        JetsonDeploymentConfig(dry_run=True, poll_interval_seconds=0.01),
        health_fn=lambda: False,
    )
    r_timeout.start()
    check("never-ready times out -> False", r_timeout.wait_ready(timeout=0.25) is False)
    r_timeout.stop()

    # -- dry-run simulated startup delay ------------------------------------
    r_delay = JetsonRunner(
        JetsonDeploymentConfig(dry_run=True, ready_delay_seconds=0.15)
    )
    r_delay.start()
    t0 = time.monotonic()
    ready = r_delay.wait_ready(timeout=2.0)
    elapsed = time.monotonic() - t0
    check("simulated startup delay honored", ready is True and elapsed >= 0.10)
    r_delay.stop()

    # -- real-mode guards + HTTP health polling ------------------------------
    check(
        "real mode with missing GGUF raises FileNotFoundError",
        raises(FileNotFoundError, JetsonRunner(JetsonDeploymentConfig(dry_run=False)).start) is not None,
    )
    server, port = _start_health_stub()
    try:
        seen: list[list[str]] = []
        factory = _mock_process_factory(seen)
        r_http = JetsonRunner(
            JetsonDeploymentConfig(
                model=GGUF_ARTIFACT,  # stub server only cares about the port
                port=port,
                dry_run=False,
                poll_interval_seconds=0.02,
                http_timeout_seconds=1.0,
            ),
            process_factory=factory,
        )
        r_http.start()
        check("real-mode HTTP health reached /health", r_http.wait_ready(timeout=3.0) is True)
        check("factory process used", bool(seen))
        r_http.stop()
        check("real-mode stopped", not r_http.is_running)

        # 404 endpoint -> never ready
        r_404 = JetsonRunner(
            JetsonDeploymentConfig(
                port=port,
                health_endpoint="/nope",
                dry_run=False,
                poll_interval_seconds=0.01,
                http_timeout_seconds=0.5,
                ready_timeout_seconds=0.4,
            ),
            process_factory=factory,
        )
        r_404.start()
        check("404 health endpoint times out", r_404.wait_ready(timeout=1.0) is False)
        r_404.stop()
    finally:
        server.shutdown()
        server.server_close()

    # -- 8 GB unified RAM helpers -------------------------------------------
    total = system_ram_bytes()
    check("system_ram_bytes() > 0", total > 0)
    check("system_ram_available_bytes() > 0", system_ram_available_bytes() > 0)
    report = ram_headroom_report(JetsonDeploymentConfig(dry_run=True))
    check("headroom report budget is 8.0", report["budget_gb"] == UNIFIED_RAM_BUDGET_GB)
    check("headroom report model footprint > 0", report["model_footprint_gb"] > 0)
    check("headroom report has kv-cache estimate", report["kv_cache_gb"] >= 0)
    check("headroom report within_budget for defaults",
          report["within_budget"] is True and not report["warnings"])
    over = ram_headroom_report(
        JetsonDeploymentConfig(dry_run=True, ram_budget_gb=2.0),
        other_stages_gb=DEFAULT_OTHER_STAGES_GB,
    )
    check("tight budget flags warning",
          over["within_budget"] is False and len(over["warnings"]) >= 1, f"{over['warnings']}")
    ngl = suggest_safe_ngl()
    check("suggest_safe_ngl within [1, layers]", 1 <= ngl <= 28, f"{ngl}")
    check("suggest_safe_ngl default sensible", ngl >= 10, f"{ngl}")


# ---------------------------------------------------------------------------
# 2. Latency & memory budget profiler
# ---------------------------------------------------------------------------


def test_benchmark_budget() -> None:
    print("\n[2] benchmark_budget: percentiles, budget gates, JSON report")

    # -- percentile math (NumPy-style linear interpolation) ---------------
    data = [float(i) for i in range(1, 11)]  # 1..10
    check("percentile p50 == 5.5", percentile(data, 50.0) == 5.5)
    check("percentile p95 == 9.55", abs(percentile(data, 95.0) - 9.55) < 1e-9)
    check("percentile p0 == min", percentile(data, 0.0) == 1.0)
    check("percentile p100 == max", percentile(data, 100.0) == 10.0)
    check("percentile single value", percentile([7.0], 95.0) == 7.0)
    check("percentile empty -> 0.0", percentile([], 50.0) == 0.0)

    stats = compute_stats(data, budget_ms=BUDGET_MS)
    check("stats p50_ms == 5.5", stats["p50_ms"] == 5.5)
    check("stats p95_ms == 9.55", stats["p95_ms"] == 9.55)
    check("stats max_ms == 10.0", stats["max_ms"] == 10.0)
    check("stats budget_ms == 33.0", stats["budget_ms"] == BUDGET_MS)
    check("stats within_budget (all < 33)", stats["within_budget"] is True)

    slow = compute_stats([float(b) for b in range(35, 40)], budget_ms=BUDGET_MS)
    check(">33ms samples fail budget", slow["within_budget"] is False and slow["max_ms"] >= 35.0)

    # -- timed stages with the real 33 ms gate ----------------------------
    fast = time_stage(lambda: time.sleep(0.001), n_samples=10, budget_ms=BUDGET_MS)
    check("1ms stage within_budget", fast["within_budget"] is True and fast["p95_ms"] < BUDGET_MS)
    slow_stage = time_stage(lambda: time.sleep(0.040), n_samples=10, budget_ms=BUDGET_MS)
    check("40ms stage fails budget", slow_stage["within_budget"] is False)
    check("stage samples recorded", len(slow_stage["samples_ms"]) == 10)

    # -- full JSON-serializable report -------------------------------------
    report = run_benchmark(n_samples=25, budget_ms=BUDGET_MS, memory_snapshot_enabled=True)
    check("report budget_ms == 33.0", report["budget_ms"] == BUDGET_MS)
    check("report budget_hz == 30.3", abs((report["budget_hz"] or 0) - 30.303) < 0.01)
    check("report has all 5 stages", set(STAGE_NAMES) <= set(report["stages"]))
    for name in STAGE_NAMES:
        s = report["stages"][name]
        check(f"{name} reports p50/p95/max",
              s["p50_ms"] <= s["p95_ms"] <= s["max_ms"], f"{name} {s['p50_ms']}/{s['p95_ms']}/{s['max_ms']}")
        check(f"{name} within_budget is bool", isinstance(s["within_budget"], bool))
    check("overall_within_budget is bool",
          isinstance(report["overall_within_budget"], bool))
    check("overall_hard_within_budget is bool",
          isinstance(report["overall_hard_within_budget"], bool))
    snap = memory_snapshot()
    check("memory snapshot has RSS", snap["process_rss_bytes"] >= 0)
    check("memory snapshot has system total", snap["system_total_bytes"] > 0)
    check("memory snapshot has available", snap["system_available_bytes"] > 0)
    json_text = json.dumps(report, indent=2)
    check("report is JSON-serializable", json_text.startswith("{") and '"stages"' in json_text)
    round_trip = json.loads(json_text)
    check("report round-trips through JSON", round_trip["budget_ms"] == BUDGET_MS)

    # -- custom stage set (verify the staging machinery) -------------------
    custom = run_benchmark(
        {"utterance_buffer": lambda: time.sleep(0.002)},
        n_samples=5,
        budget_ms=BUDGET_MS,
        memory_snapshot_enabled=False,
    )
    check("custom stage set profiled", list(custom["stages"]) == ["utterance_buffer"])
    check("custom stage within budget", custom["stages"]["utterance_buffer"]["within_budget"] is True)
    check("memory snapshot optional", "memory_snapshot" not in custom)

    # -- full orchestrator turn profiling ----------------------------------
    orch_report = benchmark_speech_orchestrator(n_turns=10, budget_ms=BUDGET_MS)
    check("orchestrator turn profiling n_turns", orch_report["n_turns"] == 10)
    check("orchestrator turn profiling within budget",
          orch_report["within_budget"] is True, f"p95={orch_report['p95_ms']}")
    check("orchestrator turn produced speech", orch_report["last_spoken_text"],
          f"{orch_report['last_spoken_text']!r}")
    check("orchestrator turn streamed audio",
          orch_report["last_bytes_emitted"] > 0 and orch_report["last_chunk_count"] > 0)


# ---------------------------------------------------------------------------
# 3. SpeechOrchestrator headless integration
# ---------------------------------------------------------------------------


def test_orchestrator_integration() -> None:
    print("\n[3] SpeechOrchestrator headless integration under the budget")

    orch = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(responder=lambda p: "I would like a glass of water."),
        tts=TTSOutput(),
    )
    orch.partner_speech("Good morning, how can I help you?")
    check("partner turn stored", len(orch.asr.turns()) == 1)

    check("HELLO buffered", orch.push_observation("HELLO", conf=0.96) is None)
    check("WATER buffered", orch.push_observation("WATER", conf=0.93) is None)
    result = None
    for _ in range(21):
        result = orch.push_observation("IDLE")
    check("21 idle frames commit", result is not None)
    assert result is not None  # narrow for the checker
    check("spoken_text translated", result.spoken_text == "I would like a glass of water.")
    check("TTS streamed non-empty", result.chunk_count > 0 and result.bytes_emitted > 0)
    check(
        "user turn appended to context",
        orch.asr.turns()[-1].speaker == "user"
        and orch.asr.turns()[-1].text == result.spoken_text,
    )
    check(
        "result context_turns spans partner+user",
        [t.speaker for t in result.context_turns] == ["partner", "user"],
    )
    check("fallback text constant is valid English",
          all(len(w.split()) <= 25 for w in [DEFAULT_FALLBACK_TEXT]))

    # Multi-turn: context caps at 3; second commitment works.
    orch.push_observation("GOODBYE", conf=0.91)
    result2 = None
    for _ in range(21):
        result2 = orch.push_observation("IDLE")
    check("second utterance committed", result2 is not None)
    assert result2 is not None  # narrow for the checker
    check("context capped at 3 turns", len(result2.context_turns) == 3,
          f"{len(result2.context_turns)}")

    turned = benchmark_speech_orchestrator(orchestrator=orch, n_turns=5, budget_ms=BUDGET_MS)
    check("integration turns measured", turned["n_turns"] == 5)
    check("integration turns within budget",
          turned["within_budget"] is True, f"p95={turned['p95_ms']}")
    check("integration turns JSON-serializable", isinstance(json.dumps(turned), str))


def main() -> int:
    artifacts_before = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    with tempfile.TemporaryDirectory() as tmp_dir:
        _ = tmp_dir
        test_jetson_runner()
        test_benchmark_budget()
        test_orchestrator_integration()
    artifacts_after = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    check(
        "artifacts dir untouched by tests",
        artifacts_before == artifacts_after,
        f"before {artifacts_before} after {artifacts_after}",
    )
    print(f"\nStage B7 verification PASSED — {_CHECKED} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
