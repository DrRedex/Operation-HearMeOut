"""Stage 9 verification: deployment packaging, benchmark, regressions.

Exports a fresh ``model_a.onnx`` (random weights) from :class:
`SignSpotterBiGRU` inside a temporary directory so repo checkpoints stay
untouched, then exercises ``deploy_jetson`` (packaging + provider
resolution incl. strict ``--no-fallback`` behavior) and
``benchmark_jetson`` (real measured latency/throughput/memory), and
finally re-runs the full regression sweep (``sanity_stage1..5``,
``verify_stage6..8``).

All benchmark numbers are measured at runtime and printed verbatim.

Run: ``python -m model_a.verify_stage9``
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_a.benchmark_jetson import run_benchmark, validate_window
from model_a.deploy_jetson import (
    available_providers,
    resolve_execution_providers,
    stage_deployment,
    validate_labels,
)
from model_a.export_onnx import export_checkpoint_to_onnx
from model_a.model import SignSpotterBiGRU

HERE = Path(__file__).resolve().parent
SEED = 42
NUM_MEASURED_FRAMES = 60   # keep the benchmark quick on CPU
WARMUP_FRAMES = 10

REGRESSION_MODULES = [
    "model_a.sanity_stage1",
    "model_a.sanity_stage2",
    "model_a.sanity_stage3",
    "model_a.sanity_stage4",
    "model_a.sanity_stage5",
    "model_a.verify_stage6",
    "model_a.verify_stage7",
    "model_a.verify_stage8",
]


def export_fresh_onnx(tmp: Path) -> Path:
    """Export a valid model_a.onnx (random weights, legacy 41-class head).

    Self-contained fixture: exercises the 41-class checkpoint/ONNX export
    path that Jetson deployments still support; the shared labels map is
    validated separately against its own (67-class) count below.
    """
    model = SignSpotterBiGRU(
        in_features=104, num_classes=41, hidden_size=96, dropout=0.25,
        pool_mode="mean_max",
    )
    ckpt = tmp / "fresh_model.pt"
    torch.save(
        {
            "in_features": 104,
            "num_classes": 41,
            "hidden_size": 96,
            "dropout": 0.25,
            "pool_mode": "mean_max",
            "window_size": 30,
            "model_state_dict": model.state_dict(),
        },
        ckpt,
    )
    onnx_path = export_checkpoint_to_onnx(ckpt, tmp / "model_a.onnx")
    assert onnx_path.is_file()
    return onnx_path


def run_module(name: str, timeout_s: int) -> tuple[int, str]:
    """Run ``python -m <name>`` and return ``(returncode, full output)``."""
    proc = subprocess.run(
        [sys.executable, "-m", name],
        capture_output=True, text=True, timeout=timeout_s, check=False,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out


def main() -> dict:
    t_run0 = time.time()
    print("=" * 72)
    print("model_a/verify_stage9 — deployment packaging & benchmark")
    print("=" * 72)

    results: dict = {"checks": {}}
    avail = available_providers()
    print(f"[providers ] onnxruntime exposes: {avail}")

    with tempfile.TemporaryDirectory(prefix="verify_stage9_") as tmp_str:
        tmp = Path(tmp_str)
        labels_path = HERE / "labels.json"
        # The staging manifest reports the *shared vocabulary* class count
        # (67 today); the fresh ONNX fixture stays a legacy 41-class graph.
        expected_labels = validate_labels(labels_path)["num_classes"]

        # --- 1. export a fresh ONNX graph (temp dir) -------------------- #
        onnx_path = export_fresh_onnx(tmp)
        print("[1/5] exported fresh legacy 41-class ONNX -> "
              f"{onnx_path.name} (repo checkpoints untouched, labels "
              f"{expected_labels}-class)")

        # --- 2. deploy_jetson packaging + resolution ---------------------- #
        print("[2/5] deploy_jetson packaging + provider resolution ...")
        out_dir = tmp / "deploy" / "jetson_model_a"
        manifest = stage_deployment(onnx_path, labels_path, out_dir)
        for fname in ("model_a.onnx", "labels.json", "live_spotter.py",
                      "features.py", "dataset.py", "deploy_manifest.json"):
            assert (out_dir / fname).is_file(), f"missing staged file {fname}"
        assert manifest["labels"]["num_classes"] == expected_labels
        assert manifest["labels"]["idle_id"] == 0
        assert manifest["onnx"]["input_shape"] == [None, 30, 104]
        dm = json.loads((out_dir / "deploy_manifest.json").read_text())
        assert dm["onnx"]["input_name"] == "input"
        assert dm["labels"]["num_classes"] == expected_labels
        print(f"      staged {len(manifest['engine_files'])} artifacts -> "
              f"{out_dir}")
        print(f"      onnx contract: {dm['onnx']['input_name']!r} "
              f"{dm['onnx']['input_shape']} -> {dm['onnx']['output_name']!r}")
        results["checks"]["packaging"] = "PASS"

        # Normal fallback: unavailable provider dropped, CPU retained.
        resolved, notes = resolve_execution_providers(
            preferred=["NoSuchProvider", "CPUExecutionProvider"],
            allow_fallback=True,
        )
        assert "CPUExecutionProvider" in resolved, f"resolved={resolved}"
        assert any("unavailable" in n or "fallback" in n for n in notes), notes
        print(f"      fallback: [NoSuchProvider, CPU] -> {resolved} "
              f"({notes[-2]})")
        results["checks"]["provider_fallback"] = "PASS"

        # Strict mode: unavailable provider -> RuntimeError.
        raised = False
        try:
            resolve_execution_providers(
                preferred=["NoSuchProvider"], allow_fallback=False
            )
        except RuntimeError as exc:
            raised = True
            assert "NoSuchProvider" in str(exc)
        assert raised, "strict mode must raise on unavailable provider"
        print("      strict allow_fallback=False raises RuntimeError")
        results["checks"]["provider_strict"] = "PASS"

        # CLI dry-run packaging (no writes) + strict CLI error path.
        from model_a.deploy_jetson import main as deploy_main

        dry = deploy_main([
            "--onnx-path", str(onnx_path),
            "--labels-path", str(labels_path),
            "--out-dir", str(tmp / "deploy" / "dry"),
            "--dry-run",
            "--providers", "CPUExecutionProvider",
        ])
        assert not (tmp / "deploy" / "dry").exists()
        assert dry["labels"]["num_classes"] == expected_labels
        print("      deploy CLI --dry-run staged nothing (no writes)")
        raised = False
        try:
            deploy_main([
                "--onnx-path", str(onnx_path),
                "--labels-path", str(labels_path),
                "--out-dir", str(tmp / "deploy" / "strict"),
                "--no-fallback",
                "--providers", "NoSuchProvider",
                "--dry-run",
            ])
        except RuntimeError:
            raised = True
        assert raised, "deploy CLI --no-fallback must raise"
        print("      deploy CLI --no-fallback with unavailable provider "
              "raises")
        results["checks"]["deploy_cli"] = "PASS"

        # --- 3. benchmark (real measured numbers) ------------------------- #
        print("[3/5] benchmark_jetson (measured) ...")
        report = run_benchmark(
            onnx_path, labels_path,
            warmup_frames=WARMUP_FRAMES,
            num_frames=NUM_MEASURED_FRAMES,
            providers=None,  # default preference order with fallback
            allow_fallback=True,
            seed=SEED,
        )
        lat = report["latency_ms"]
        results["benchmark"] = report
        for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
                  "min_ms"):
            v = lat[k]
            assert np.isfinite(v) and v > 0, f"{k}={v} not finite/positive"
        assert np.isfinite(report["fps_pipeline"]) and \
            report["fps_pipeline"] > 0
        assert np.isfinite(report["fps_wall_clock"]) and \
            report["fps_wall_clock"] > 0

        # Active providers == resolved providers, all of which must really
        # be exposed by this ort build (no silent misreporting).
        assert set(report["active_providers"]) == set(report["resolved_providers"])
        for p in report["active_providers"]:
            assert p in avail, f"active provider {p} not in available {avail}"
        print(f"      active providers: {report['active_providers']} "
              f"(matches session + available set)")

        mb = report["process_memory_mb_after"]
        assert mb is not None, "process RSS telemetry unavailable"
        rss = mb.get("vm_rss_mb", mb.get("ru_maxrss_mb"))
        assert rss is not None and np.isfinite(rss) and rss > 0, mb
        print(f"      process memory: {mb}")
        sys_mem = report["system_meminfo_mb"]
        assert sys_mem is not None and sys_mem.get("MemTotal", 0) > 0, sys_mem
        print(f"      system memory: {sys_mem} "
              f"(budget {report['ram_budget_mb']} MiB)")
        print(f"      latency: mean={lat['mean_ms']:.3f}ms "
              f"p50={lat['p50_ms']:.3f}ms p95={lat['p95_ms']:.3f}ms "
              f"p99={lat['p99_ms']:.3f}ms max={lat['max_ms']:.3f}ms "
              f"min={lat['min_ms']:.3f}ms")
        print(f"      FPS: pipeline={report['fps_pipeline']:.1f} "
              f"wall={report['fps_wall_clock']:.1f} "
              f"(budget met: {report['meets_33ms_budget']})")
        results["checks"]["benchmark_metrics"] = "PASS"

        # Benchmark CLI + JSON output.
        from model_a.benchmark_jetson import main as bench_main

        json_out = tmp / "bench.json"
        bench_report = bench_main([
            "--onnx-path", str(onnx_path),
            "--labels-path", str(labels_path),
            "--warmup-frames", "5",
            "--num-frames", "20",
            "--json-out", str(json_out),
        ])
        assert json_out.is_file()
        loaded = json.loads(json_out.read_text())
        assert loaded["latency_ms"]["mean_ms"] == bench_report["latency_ms"]["mean_ms"]
        print(f"      benchmark JSON report -> {json_out.name} "
              f"(mean {loaded['latency_ms']['mean_ms']:.3f}ms)")
        results["checks"]["benchmark_cli_json"] = "PASS"

        # --- 4. non-finite / wrong-shape input guards --------------------- #
        print("[4/5] input guards (NaN / Inf / wrong shape) ...")
        good = np.zeros((30, 104), dtype=np.float32)
        c = validate_window(good)
        assert c.shape == (1, 30, 104) and c.dtype == np.float32
        for bad, desc in (
            (np.full((30, 104), np.nan, dtype=np.float32), "NaN"),
            (np.full((30, 104), np.inf, dtype=np.float32), "Inf"),
            (np.zeros((29, 104), dtype=np.float32), "wrong T"),
            (np.zeros((30, 103), dtype=np.float32), "wrong F"),
            (np.zeros((2, 30, 104), dtype=np.float32), "wrong batch"),
        ):
            raised = False
            try:
                validate_window(bad)
            except ValueError:
                raised = True
            assert raised, f"{desc} input must raise ValueError"
        print("      all 5 malformed inputs rejected with ValueError")
        results["checks"]["input_guards"] = "PASS"

    # --- 5. regression sweep --------------------------------------------- #
    print("[5/5] regression sweep: sanity_stage1..5, verify_stage6..8 ...")
    regression = {}
    for name in REGRESSION_MODULES:
        rc, out = run_module(name, timeout_s=60 * 40)
        tail = "\n".join(out.strip().splitlines()[-4:])
        ok = rc == 0
        regression[name] = {"rc": rc, "tail": tail}
        print(f"      {name}: {'PASS' if ok else 'FAIL'} (rc={rc})")
        if not ok:
            print("----- tail -----")
            print(tail)
        assert ok, f"{name} failed (rc={rc})\n{tail}"
    results["regression"] = regression
    results["checks"]["regression_sweep"] = "PASS"

    total_s = time.time() - t_run0
    passed = all(v == "PASS" for v in results["checks"].values())
    print("-" * 72)
    print(f"verify_stage9 {'PASSED' if passed else 'FAILED'} in "
          f"{total_s:.1f}s — checks: "
          f"{len(results['checks'])}/{len(results['checks'])}")
    results["elapsed_s"] = total_s
    results["passed"] = passed
    return results


if __name__ == "__main__":
    main()
