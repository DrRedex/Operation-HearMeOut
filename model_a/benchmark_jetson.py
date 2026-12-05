"""Stage 9: latency / throughput / EP-fallback / memory benchmark.

Measures the real per-window cost of ``model_a.onnx`` on this host using
``(1, 30, 104)`` float32 windows, reports percentiles, effective FPS, the
active onnxruntime execution providers (plus any fallback observed when
TensorRT/CUDA are requested but absent), and process/system memory framed
against the Orin Nano 8 GB (``8192 MiB``) unified-RAM budget.

All numbers are measured at runtime — nothing is hardcoded or estimated.

Run headless, e.g.::

    python -m model_a.benchmark_jetson --onnx-path model_a/model_a.onnx \\
        --num-frames 300 --json-out bench.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from model_a.deploy_jetson import (
    ORIN_NANO_RAM_MB,
    PREFERRED_PROVIDERS,
    process_memory_mb,
    resolve_execution_providers,
    system_meminfo_mb,
    validate_labels,
)

#: Real-time budget for 30 FPS streaming.
REALTIME_BUDGET_MS = 33.0


def validate_window(window: np.ndarray, num_features: int = 104,
                    window_size: int = 30) -> np.ndarray:
    """Coerce/validate one inference window.

    Accepts ``(30, 104)`` or ``(1, 30, 104)`` float32; rejects wrong
    shapes and NaN/Inf with a clear :class:`ValueError` (mirrors the
    guard the streaming engine applies per frame).

    Returns:
        np.ndarray: ``(1, 30, 104)`` float32 window.
    """
    arr = np.asarray(window)
    if arr.shape == (window_size, num_features):
        arr = arr[None, ...]
    if arr.shape != (1, window_size, num_features):
        raise ValueError(
            f"window must be ({window_size}, {num_features}) or "
            f"(1, {window_size}, {num_features}), got shape {arr.shape}"
        )
    arr = arr.astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("window contains NaN/Inf values — refusing to infer")
    return arr


def build_windows(
    onnx_path: str | Path,
    labels_path: str | Path,
    replay_npz: str | Path | None,
    warmup: int,
    num: int,
    seed: int = 42,
) -> tuple[np.ndarray, str]:
    """Get the benchmark window set ``(warmup + num, 1, 30, 104)``.

    With ``replay_npz``, windows come from a recorded ``(T, 104)`` frame
    matrix (stride-1 sliding windows, cycled if shorter than needed);
    otherwise realistic random ``(1, 30, 104)`` float32 windows are used.
    """
    need = warmup + num
    if replay_npz is not None:
        path = Path(replay_npz)
        with np.load(path, allow_pickle=False) as loader:
            if "features" not in loader.files:
                raise ValueError(
                    f"{path} has no 'features' key (keys: "
                    f"{sorted(loader.files)})"
                )
            frames = np.asarray(loader["features"], dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != 104:
            raise ValueError(
                f"replay npz must hold (T, 104) features, got {frames.shape}"
            )
        if not np.isfinite(frames).all():
            raise ValueError(f"{path} contains NaN/Inf frames")
        t = frames.shape[0]
        if t < 30:
            raise ValueError(
                f"replay npz must hold >= 30 frames to form windows, got {t}"
            )
        bank = np.stack(
            [frames[i:i + 30] for i in range(t - 30 + 1)]
        )  # (T-29, 30, 104)
        idx = np.arange(need) % len(bank)
        windows = bank[idx][:, None, :, :].astype(np.float32)
        source = f"replay {path.name} ({t} frames -> {len(bank)} windows)"
    else:
        rng = np.random.default_rng(seed)
        windows = rng.standard_normal((need, 1, 30, 104), dtype=np.float32)
        source = f"synthetic random windows (seed {seed})"
    assert windows.shape == (need, 1, 30, 104)
    return windows, source


def _percentiles(arr: np.ndarray) -> dict[str, float]:
    return {
        "min_ms": float(arr.min()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
        "mean_ms": float(arr.mean()),
    }


def run_benchmark(
    onnx_path: str | Path,
    labels_path: str | Path,
    replay_npz: str | Path | None = None,
    warmup_frames: int = 30,
    num_frames: int = 300,
    providers: list[str] | None = None,
    allow_fallback: bool = True,
    seed: int = 42,
) -> dict:
    """Run the full benchmark and return the measured report dict."""
    try:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "onnxruntime is required to benchmark (pip install onnxruntime)"
        ) from exc

    if warmup_frames < 0 or num_frames < 1:
        raise ValueError("warmup_frames >= 0 and num_frames >= 1 required")

    labels_info = validate_labels(labels_path)
    requested = providers or list(PREFERRED_PROVIDERS)
    resolved, notes = resolve_execution_providers(
        preferred=requested, allow_fallback=allow_fallback
    )

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_options, providers=resolved
    )
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    active = list(sess.get_providers())

    windows, source = build_windows(
        onnx_path, labels_path, replay_npz, warmup_frames, num_frames,
        seed=seed,
    )

    # Warm-up: let the EP spin up (TensorRT engine build, CUDA contexts).
    for i in range(warmup_frames):
        sess.run([output_name], {input_name: windows[i]})

    # Measured pass.
    mem_before = process_memory_mb()
    lat: list[float] = []
    t_loop0 = time.perf_counter()
    for i in range(warmup_frames, warmup_frames + num_frames):
        t0 = time.perf_counter()
        sess.run([output_name], {input_name: windows[i]})
        lat.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_loop0
    mem_after = process_memory_mb()

    lat_arr = np.asarray(lat, dtype=np.float64)
    stats = _percentiles(lat_arr)
    fps_pipeline = 1000.0 / stats["mean_ms"] if stats["mean_ms"] > 0 else 0.0
    fps_wall = num_frames / wall_s if wall_s > 0 else 0.0
    meets_budget = stats["max_ms"] < REALTIME_BUDGET_MS

    sys_mem = system_meminfo_mb()
    report = {
        "onnx_path": str(Path(onnx_path)),
        "labels_path": str(Path(labels_path)),
        "num_classes": labels_info["num_classes"],
        "source": source,
        "warmup_frames": int(warmup_frames),
        "num_frames": int(num_frames),
        "requested_providers": requested,
        "resolved_providers": resolved,
        "active_providers": active,
        "provider_notes": notes,
        "latency_ms": stats,
        "fps_pipeline": float(fps_pipeline),
        "fps_wall_clock": float(fps_wall),
        "wall_seconds": float(wall_s),
        "meets_33ms_budget": bool(meets_budget),
        "realtime_budget_ms": REALTIME_BUDGET_MS,
        "process_memory_mb_before": mem_before,
        "process_memory_mb_after": mem_after,
        "system_meminfo_mb": sys_mem,
        "ram_budget_mb": ORIN_NANO_RAM_MB,
        "input": {"name": input_name, "shape": [1, 30, 104],
                  "dtype": "float32"},
        "output": {"name": output_name},
    }
    return report


def _print_report(r: dict) -> None:
    lat = r["latency_ms"]
    print("-" * 68)
    print("model_a benchmark_jetson — measured report")
    print("-" * 68)
    print(f"[source    ] {r['source']}")
    print(f"[windows   ] warmup={r['warmup_frames']} measured="
          f"{r['num_frames']}  ({r['num_classes']} classes)")
    print(f"[providers ] requested={r['requested_providers']}")
    for note in r["provider_notes"]:
        print(f"            {note}")
    print(f"[providers ] active={r['active_providers']}")
    print(f"[latency   ] mean={lat['mean_ms']:.3f}ms "
          f"p50={lat['p50_ms']:.3f}ms p95={lat['p95_ms']:.3f}ms "
          f"p99={lat['p99_ms']:.3f}ms max={lat['max_ms']:.3f}ms "
          f"min={lat['min_ms']:.3f}ms")
    print(f"[throughput] pipeline={r['fps_pipeline']:.1f} FPS "
          f"wall-clock={r['fps_wall_clock']:.1f} FPS "
          f"({r['wall_seconds']:.2f}s over {r['num_frames']} frames)")
    print(f"[budget    ] < {r['realtime_budget_ms']} ms "
          f"(30 FPS): {'PASS' if r['meets_33ms_budget'] else 'FAIL'}")
    mb = r["process_memory_mb_after"]
    if mb:
        print(f"[memory    ] process={mb} MiB "
              f"(budget {r['ram_budget_mb']} MiB)")
    else:
        print("[memory    ] process RSS unavailable on this host")
    if r["system_meminfo_mb"]:
        print(f"[system    ] {r['system_meminfo_mb']}")
    else:
        print("[system    ] /proc/meminfo unavailable on this host")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark model_a.onnx latency/throughput/memory "
                    "with real measured numbers."
    )
    parser.add_argument("--onnx-path", type=Path,
                        default=Path(__file__).resolve().parent / "model_a.onnx")
    parser.add_argument("--labels-path", type=Path,
                        default=Path(__file__).resolve().parent / "labels.json")
    parser.add_argument("--replay-npz", type=Path, default=None,
                        help="Recorded (T, 104) features; windows are "
                             "sliced from it instead of synthetic data.")
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument("--providers", type=str, default=None,
                        help="Comma-separated provider priority list.")
    parser.add_argument("--no-fallback", action="store_true", default=False,
                        help="Fail hard if a requested provider is "
                             "unavailable.")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="Write the structured report JSON here.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None) -> dict:
    args = build_arg_parser().parse_args(argv)
    providers = None
    if args.providers:
        providers = [p.strip() for p in args.providers.split(",") if p.strip()]

    report = run_benchmark(
        args.onnx_path, args.labels_path,
        replay_npz=args.replay_npz,
        warmup_frames=args.warmup_frames,
        num_frames=args.num_frames,
        providers=providers,
        allow_fallback=not args.no_fallback,
        seed=args.seed,
    )
    _print_report(report)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[json      ] wrote {args.json_out}")
    return report


if __name__ == "__main__":
    main()
