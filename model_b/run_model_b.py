"""Stage B8 (Model B): end-to-end acceptance runner & CLI for Model B.

The final integration surface for the Translator SLM pipeline
(``Qwen/Qwen3-1.7B`` ``Q4_K_M`` GGUF, English spoken output):

- ``--mode mock`` (default): deterministic offline/CI run — mock
  translator + mock ASR/TTS + dry-run :class:`JetsonRunner`, plus a
  latency-budget summary. No external binaries, GPU, GGUF file, or
  network required.
- ``--mode dry-run``: validates the Jetson deployment lifecycle, the
  ``-c 1024`` ``llama-server`` command construction, the 8 GB unified-RAM
  headroom report, and the benchmark profiler — again without needing the
  1.1 GB GGUF on disk.
- ``--mode sensors``: end-to-end 30 Hz live sensor loop — vision pose
  ``[0:84]`` fused with loopback UDP wrist IMU/sEMG ``[84:104]`` through
  the spotter -> accumulator (``SPELL`` coalescing) -> orchestrator ->
  TTS chain, plus a webcam-only fallback pass. Fully simulated (scripted
  vision/spotter + real localhost UDP + mock translator/TTS), so it runs
  in CI with no camera, weights, GGUF, or hardware.
- ``--mode live``: talks to a running ``llama-server`` endpoint via
  :class:`LlamaServerClient` (optional artifact SHA-256 integrity check
  with ``--verify-sha256``), runs sample/interactive turns, and prints a
  structured JSON summary.

Importing this module has **zero side effects**: the ``sys.path``
self-bootstrap runs only when executed directly (``__name__ == "__main__"``
and no package context), so ``import model_b.run_model_b`` is safe from
anywhere. All work happens through :func:`run_acceptance` (programmatic)
or :func:`main` (CLI), both returning/emitting JSON-serializable reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
UTC = timezone.utc
from pathlib import Path
from typing import Any

# Direct-script bootstrap: ``python model_b/run_model_b.py`` runs with
# ``sys.path[0] == model_b/``; put the repo root on the path so the
# package-absolute imports below resolve. Skipped when imported as a
# package module (``__package__`` set) or via ``-m`` (cwd already on path).
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.asr_context import ASRContextBuffer
from model_b.benchmark_budget import BUDGET_MS, run_benchmark
from model_b.jetson_runner import (
    JetsonDeploymentConfig,
    JetsonRunner,
    ram_headroom_report,
)
from model_b.orchestrator import (
    LlamaServerClient,
    MockTranslatorClient,
    SpeechOrchestrator,
)
from model_b.tts_output import TTSOutput
from model_b.utterance_buffer import UtteranceAccumulator

#: Artifacts directory holding the B5 GGUF + manifest (read-only here).
ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"
#: Canonical GGUF file name recorded in ``gguf_manifest.json``.
GGUF_FILE_NAME: str = "model_b_qwen3_1.7b_q4_k_m.gguf"
#: Default live llama-server origin.
DEFAULT_LIVE_URL: str = "http://127.0.0.1:8080"
#: Default sample gloss sequence driven through the orchestrator.
DEFAULT_SAMPLE_GLOSSES: tuple[str, ...] = ("HELLO", "WATER")
#: IDLE frames needed to commit at the default 0.70 s window @ 30 FPS.
IDLE_COMMIT_FRAMES: int = 21

#: Standard modes accepted by --mode / run_acceptance(mode=...).
MODES: tuple[str, ...] = ("mock", "dry-run", "live", "sensors")


# ---------------------------------------------------------------------------
# Artifact integrity (SHA-256 manifest cross-check)
# ---------------------------------------------------------------------------


def sha256_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of ``path`` in fixed-size chunks (constant memory).

    Re-implements the checkpoint-hash logic from ``export_gguf.py`` as a
    public helper so the acceptance runner and Stage B8 regression suite
    share a single implementation.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _sha256_file_token(path: str | Path) -> str | None:
    """First whitespace token of a ``*.sha256`` sidecar (hex digest)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    parts = text.split()
    return parts[0].strip().lower() if parts else None


def verify_artifact_integrity(
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Cross-check ``gguf_manifest.json`` <-> ``.sha256`` sidecar <-> file.

    Never raises: every missing/irregular piece is reported as a warning
    so the runner degrades gracefully on machines without the artifact.
    ``verified`` requires the GGUF file present and its streaming hash
    equal to the manifest/sidecar digest.
    """
    directory = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else ARTIFACTS_DIR
    )
    manifest_path = directory / "gguf_manifest.json"
    report: dict[str, Any] = {
        "artifacts_dir": str(directory),
        "manifest_exists": manifest_path.is_file(),
        "gguf_file": GGUF_FILE_NAME,
        "gguf_exists": False,
        "sha256_file_exists": False,
        "manifest_sha256": None,
        "sha256_file_sha256": None,
        "actual_sha256": None,
        "sha_files_consistent": None,
        "verified": False,
        "warnings": [],
    }
    if not report["manifest_exists"]:
        report["warnings"].append("gguf_manifest.json missing")
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report["warnings"].append(f"gguf_manifest.json unreadable: {exc}")
        return report
    reported_name = str(manifest.get("gguf_file") or "") or GGUF_FILE_NAME
    report["gguf_file"] = reported_name
    report["manifest_sha256"] = str(manifest.get("sha256") or "").strip().lower() or None

    gguf_path = directory / reported_name
    report["gguf_exists"] = gguf_path.is_file()
    sha_path = directory / (reported_name + ".sha256")
    if sha_path.is_file():
        report["sha256_file_exists"] = True
        report["sha256_file_sha256"] = _sha256_file_token(sha_path)
    report["sha_files_consistent"] = bool(
        report["sha256_file_sha256"]
        and report["sha256_file_sha256"] == report["manifest_sha256"]
    )
    if not report["gguf_exists"]:
        report["warnings"].append(
            f"GGUF file {reported_name!r} not present; cannot hash"
        )
        return report
    report["actual_sha256"] = sha256_of_file(gguf_path)
    expected = report["sha256_file_sha256"] or report["manifest_sha256"]
    report["verified"] = bool(expected) and report["actual_sha256"] == expected
    if not report["verified"]:
        report["warnings"].append("SHA-256 mismatch between file and manifest")
    return report


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dry_run_payload() -> dict[str, Any]:
    """Jetson dry-run lifecycle + RAM headroom + benchmark summary."""
    config = JetsonDeploymentConfig(dry_run=True)
    command = config.build_command()
    runner = JetsonRunner(config)
    started = False
    ready = False
    with runner:
        started = runner.is_running
        ready = runner.wait_ready(timeout=5.0)
    return {
        "command": command,
        "model_path": str(config.model),
        "ctx_arg": int(config.ctx_size),
        "health_url": config.health_url(),
        "started": started,
        "ready": ready,
        "cleaned_up": runner.process is None and runner.started is False,
        "ram_headroom": ram_headroom_report(config),
    }


def _run_sample_turn(
    llm_client: Any,
    sample_glosses: Sequence[str],
) -> tuple[dict[str, Any], SpeechOrchestrator]:
    """One partner question + signed utterance -> committed SpeechResult.

    Drives the exact edge loop: rolling 3-turn ASR context, accumulator
    (0.70 s = 21 IDLE frames @ 30 FPS commit), translator call, spoken
    phrase streamed through TTS.
    """
    orch = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        asr=ASRContextBuffer(),
        llm_client=llm_client,
        tts=TTSOutput(),
    )
    orch.partner_speech("Good morning, how can I help you?")
    for gloss in sample_glosses:
        orch.push_observation(gloss, conf=0.93)
    result = None
    for _ in range(IDLE_COMMIT_FRAMES):
        result = orch.push_observation("IDLE")
    if result is None and orch.results:
        result = orch.results[-1]
    if result is None:
        raise RuntimeError(
            f"no utterance committed from glosses {list(sample_glosses)!r}"
        )
    calls = getattr(orch.llm_client, "calls", None)
    return {
        "glosses": list(sample_glosses),
        "utterance": result.utterance.model_dump(mode="json", exclude_none=True),
        "spoken_text": result.spoken_text,
        "chunk_count": int(result.chunk_count),
        "bytes_emitted": int(result.bytes_emitted),
        "context_turns": [
            {"speaker": t.speaker, "text": t.text} for t in result.context_turns
        ],
        "llm_calls": len(calls) if isinstance(calls, list) else None,
        "fallback_used": result.spoken_text == orch.fallback_text,
    }, orch


def _benchmark_payload(n_samples: int) -> dict[str, Any]:
    """Compact latency-budget summary (p50/p95/max per stage removed to
    keep the acceptance report readable; full report available in dry-run).

    Per-frame sensor stages (``utterance_buffer``, ``context_lookup``) are
    gated against ``budget_ms`` (33 ms @ 30 FPS); utterance-level LLM+TTS
    stages (``slm_translate``, ``tts_chunk``, ``turn_end_to_end``) against
    ``utterance_budget_ms`` (2.5 s round trip) — the two latency classes
    are reported separately, never folded into one gate.
    """
    report = run_benchmark(n_samples=n_samples, budget_ms=BUDGET_MS)
    stages = {
        name: {
            k: s[k]
            for k in ("n", "p50_ms", "p95_ms", "max_ms", "budget_ms", "within_budget")
        }
        for name, s in report["stages"].items()
    }
    return {
        "budget_ms": report["budget_ms"],
        "utterance_budget_ms": report["utterance_budget_ms"],
        "n_samples": report["n_samples"],
        "stages": stages,
        "overall_within_budget": report["overall_within_budget"],
        "overall_hard_within_budget": report["overall_hard_within_budget"],
        "frame_stages_within_budget": report["frame_stages_within_budget"],
        "utterance_stages_within_budget": report["utterance_stages_within_budget"],
    }


def _run_sensor_loop(
    n_frames: int = 240,
    glosses: Sequence[str] | None = None,
    *,
    truncate_to: int = 600,
) -> dict[str, Any]:
    """Simulated 30 Hz sensor loop: fused pass + webcam-only fallback pass.

    Runs the full chain (spotter -> ``SPELL`` accumulator -> orchestrator ->
    TTS) twice against the :mod:`live_pipeline` driver: once with the UDP
    telemetry fused into every frame (``sensor_span_frac=1.0``) and once
    with no telemetry at all (``0.0`` — pure vision fallback). Both runs are
    fully simulated (scripted vision/spotter, real localhost UDP, mock
    translator/TTS) so they need no camera, weights, GGUF, or hardware.

    Returns a compact, JSON-serializable report; the two frame-count log
    lists (``utterances`` / ``context_turns``) are trimmed to ``truncate_to``
    so the acceptance JSON stays readable.
    """
    from live_pipeline import DEFAULT_FPS, simulated_sensor_loop

    fused = simulated_sensor_loop(
        n_frames=int(n_frames),
        glosses=tuple(glosses or DEFAULT_SAMPLE_GLOSSES),
        sensor_span_frac=1.0,
        pace=False,
    )
    vision_only = simulated_sensor_loop(
        n_frames=int(n_frames),
        glosses=tuple(glosses or DEFAULT_SAMPLE_GLOSSES),
        sensor_span_frac=0.0,
        pace=False,
    )
    truncate = max(1, int(truncate_to))
    for run in (fused, vision_only):
        run["utterances"] = run["utterances"][:truncate]
        run["context_turns"] = run["context_turns"][:truncate]
    texts = [
        u.get("spoken_text")
        for u in fused.get("utterances", [])
        if isinstance(u, dict)
    ]
    return {
        "fps": fused.get("fps", DEFAULT_FPS),
        "frame_dim": fused.get("frame_dim"),
        "pose_dim": fused.get("pose_dim"),
        "layout": {
            "pose": "[0:84] left 42 + right 42 wrist-centered hand keypoints",
            "imu": "[84:96] left + right acc_xyz,gyro_xyz (12 floats)",
            "semg": "[96:104] 8-channel sEMG (zero-filled when absent/stale)",
        },
        "fused_run": fused,
        "vision_only_run": vision_only,
        "fused_frames_fed": int(fused.get("frames_fed", 0)),
        "fused_frames_with_sensor": int(fused.get("frames_with_sensor", 0)),
        "fused_fallback_frames": int(fused.get("fallback_frames", 0)),
        "vision_only_fallback_frames": int(
            vision_only.get("fallback_frames", 0)
        ),
        "utterance_count": int(fused.get("utterance_count", 0)),
        "spoken_texts": texts,
        "context_turns": fused.get("context_turns", []),
        "udp": fused.get("udp"),
        "lifecycle": fused.get("lifecycle"),
    }


# ---------------------------------------------------------------------------
# Acceptance runner (programmatic)
# ---------------------------------------------------------------------------


def run_acceptance(
    mode: str = "mock",
    *,
    json_report: str | Path | None = None,
    url: str = DEFAULT_LIVE_URL,
    verify_sha256: bool = False,
    sample_glosses: Sequence[str] = DEFAULT_SAMPLE_GLOSSES,
    n_benchmark_samples: int = 25,
    interactive: bool = False,
    sensor_frames: int = 240,
    sensor_glosses: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the Model B acceptance flow and return a JSON-serializable report.

    Modes:

    - ``mock`` (default): headless end-to-end turn (mock translator/ASR/TTS)
      + dry-run Jetson lifecycle + latency-budget summary. Deterministic.
    - ``dry-run``: Jetson lifecycle / ``-c 1024`` / RAM headroom /
      benchmark only; no GGUF file required.
    - ``sensors``: end-to-end 30 Hz sensor loop — vision pose fused with
      loopback UDP wrist IMU/sEMG through the spotter -> accumulator
      (``SPELL`` coalescing) -> orchestrator -> TTS chain, plus a webcam-
      only fallback pass. Fully simulated (no camera/weights/GGUF).
    - ``live``: real :class:`LlamaServerClient` against ``url`` with an
      optional artifact SHA-256 integrity check. Failures (unreachable
      server, protocol errors) are reported gracefully — never raised.

    Args:
        json_report: Optional path to write the same report as JSON.
        url: llama-server origin for ``live`` mode.
        verify_sha256: Cross-check the GGUF manifest/sidecar/hash (live).
        sample_glosses: Gloss sequence for the sample turn.
        n_benchmark_samples: Timing samples per stage.
        interactive: Live-mode REPL reading space-separated gloss lines
            from stdin (EOF-safe; skipped in non-interactive contexts).
        sensor_frames: ``sensors`` mode frame count for the simulated
            30 Hz loop.
        sensor_glosses: ``sensors`` mode glosses emitted by the scripted
            spotter; defaults to ``sample_glosses``.

    Returns:
        dict: ``stage``/``mode``/``ok`` plus a per-mode ``results`` node.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    glosses = tuple(sample_glosses or DEFAULT_SAMPLE_GLOSSES)
    report: dict[str, Any] = {
        "tool": "model_b.run_model_b",
        "stage": "B8",
        "mode": mode,
        "ok": False,
        "generated_at_utc": _utc_now(),
        "warnings": [],
        "results": {},
    }

    if mode == "mock":
        results: dict[str, Any] = {}
        turn, orch = _run_sample_turn(MockTranslatorClient(), glosses)
        results["turn"] = turn
        results["asr_context_turns"] = [
            {"speaker": t.speaker, "text": t.text}
            for t in orch.asr.turns()
        ]
        results["jetson_dry_run"] = _dry_run_payload()
        results["benchmark"] = _benchmark_payload(n_benchmark_samples)
        report["results"] = results
        report["ok"] = bool(
            turn["spoken_text"]
            and turn["chunk_count"] > 0
            and turn["bytes_emitted"] > 0
        )

    elif mode == "dry-run":
        report["results"]["jetson_dry_run"] = _dry_run_payload()
        report["results"]["benchmark"] = _benchmark_payload(n_benchmark_samples)
        dry = report["results"]["jetson_dry_run"]
        report["ok"] = bool(
            dry["started"] and dry["ready"] and dry["cleaned_up"]
            and dry["ctx_arg"] == 1024
            and Path(dry["model_path"]).name.endswith(".gguf")
        )

    elif mode == "sensors":
        results = _run_sensor_loop(
            n_frames=int(sensor_frames),
            glosses=tuple(sensor_glosses) if sensor_glosses else None,
        )
        report["results"] = results
        report["ok"] = bool(
            results["utterance_count"] > 0
            and results["fused_frames_with_sensor"] > 0
            and all(u["spoken_text"] for u in results["fused_run"]["utterances"])
        )
        results["fallback_ok"] = bool(results["vision_only_fallback_frames"] > 0)

    else:  # live
        results = {"server_url": url, "reachable": False, "sha256": None}
        if verify_sha256:
            results["sha256"] = verify_artifact_integrity()
        client = LlamaServerClient(base_url=url, timeout=5.0)
        try:
            turn, orch = _run_sample_turn(client, glosses)
        except Exception as exc:  # noqa: BLE001 - graceful live failure
            results["error"] = f"{type(exc).__name__}: {exc}"
            report["results"] = results
            report["warnings"].append(
                "llama-server unreachable or protocol error; "
                "is it running? try `--mode mock` for headless verification"
            )
            return report
        results["reachable"] = True
        results["turn"] = turn
        results["asr_context_turns"] = [
            {"speaker": t.speaker, "text": t.text}
            for t in orch.asr.turns()
        ]
        if interactive:
            results["interactive_turns"] = _interactive_live(client, orch, glosses)
        report["results"] = results
        report["ok"] = bool(turn["spoken_text"] and turn["chunk_count"] > 0)

    if json_report is not None:
        out = Path(json_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _interactive_live(
    client: Any,
    orch: SpeechOrchestrator,
    bootstrap: Sequence[str],
) -> list[dict[str, Any]]:
    """EOF-safe REPL: each line is a space-separated gloss sequence."""
    turns: list[dict[str, Any]] = []
    print("Model B interactive (live). Enter glosses, empty line to quit.")
    try:
        for line in sys.stdin:
            glosses = line.split()
            if not glosses:
                break
            try:
                for gloss in glosses:
                    orch.push_observation(gloss, conf=0.93)
                for _ in range(IDLE_COMMIT_FRAMES):
                    orch.push_observation("IDLE")
                result = orch.results[-1] if orch.results else None
                turns.append(
                    {
                        "input": glosses,
                        "spoken_text": result.spoken_text if result else None,
                        "ok": result is not None,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - REPL resilience
                turns.append({"input": glosses, "spoken_text": None, "error": str(exc)})
    except KeyboardInterrupt:
        print("\ninterrupted")
    return turns


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_model_b",
        description=(
            "Model B (Translator SLM) end-to-end acceptance runner: "
            "mock / dry-run / sensors / live llama-server."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="mock",
        help="acceptance mode (default: mock — headless, fully deterministic)",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_LIVE_URL,
        help=f"llama-server origin for --mode live (default: {DEFAULT_LIVE_URL})",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the machine-readable JSON summary to PATH",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="live mode: cross-check the GGUF manifest/.sha256/file hashes",
    )
    parser.add_argument(
        "--glosses",
        nargs="+",
        default=list(DEFAULT_SAMPLE_GLOSSES),
        metavar="GLOSS",
        help=(
            "sample gloss sequence (default: HELLO WATER); must be valid "
            "ACTIVE_GLOSSES"
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=25,
        metavar="N",
        help="latency-benchmark samples per stage (default: 25)",
    )
    parser.add_argument(
        "--sensor-frames",
        type=int,
        default=240,
        metavar="N",
        help="sensors mode: frames fed to the simulated 30 Hz loop (default: 240)",
    )
    parser.add_argument(
        "--sensor-glosses",
        nargs="+",
        default=None,
        metavar="GLOSS",
        help=(
            "sensors mode: glosses emitted by the scripted spotter "
            "(default: HELLO WATER)"
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="live mode: read space-separated gloss lines from stdin (EOF-safe)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns process exit code (0 == acceptance passed)."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = run_acceptance(
        mode=args.mode,
        json_report=args.json_report,
        url=args.url,
        verify_sha256=args.verify_sha256,
        sample_glosses=tuple(args.glosses),
        n_benchmark_samples=args.samples,
        interactive=bool(args.interactive),
        sensor_frames=int(args.sensor_frames),
        sensor_glosses=(
            tuple(args.sensor_glosses) if args.sensor_glosses else None
        ),
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
