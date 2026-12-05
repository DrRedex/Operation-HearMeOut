"""Stage 9: Jetson Orin Nano deployment packager & runtime telemetry.

``deploy_jetson`` validates and stages the artifacts the streaming engine
needs on target hardware (``model_a.onnx``, ``labels.json``,
``live_spotter.py``, ``features.py``), probes the host's execution-provider
and memory telemetry without crashing on non-Jetson machines (developers'
laptops report CPU-only providers and ``None`` Jetson flags), and exposes
a shareable provider-resolution helper used by the benchmark and the live
engine.

Everything here is headless: no GUI, no camera, no display dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

#: Canonical provider priority for the Orin Nano 8 GB (fastest FIRST).
PREFERRED_PROVIDERS = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

#: 8 GB unified RAM on the Jetson Orin Nano, in MiB, for budget framing.
ORIN_NANO_RAM_MB = 8192

_DEPLOY_FILES = ("model_a.onnx", "labels.json", "live_spotter.py",
                 "features.py")
#: Additional module the staged engine imports at runtime (replay path).
_DEPLOY_DEPENDENCIES = ("dataset.py",)


# ---------------------------------------------------------------------------
# Hardware / environment telemetry (fail-soft on non-Jetson hosts)
# ---------------------------------------------------------------------------


def available_providers() -> list[str]:
    """Execution providers this onnxruntime build exposes."""
    try:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "onnxruntime is required (pip install onnxruntime)"
        ) from exc
    return list(ort.get_available_providers())


def is_jetson() -> bool:
    """True when the host is an NVIDIA Jetson (tegrastats / tegra release)."""
    if Path("/etc/nv_tegra_release").is_file():
        return True
    return bool(shutil.which("tegrastats"))


def tegrastats_available() -> bool:
    """Whether ``tegrastats`` is on PATH (Jetson power/clock telemetry)."""
    return bool(shutil.which("tegrastats"))


def system_meminfo_mb() -> dict[str, float] | None:
    """``MemTotal`` / ``MemAvailable`` from ``/proc/meminfo`` (MiB).

    Returns None when the interface is unavailable (non-Linux).
    """
    try:
        values: dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = float(rest.strip().split()[0]) / 1024.0
        if "MemTotal" not in values:
            return None
        return values
    except (OSError, ValueError, IndexError):
        return None


def process_memory_mb() -> dict[str, float] | None:
    """Process RSS telemetry: VmRSS + VmHWM (peak) from /proc/self/status.

    Falls back to ``resource.ru_maxrss`` (Linux peak RSS in KiB) when
    the proc interface is unavailable. Returns ``{"vm_rss_mb",
    "vm_hwm_mb"}`` or ``{"ru_maxrss_mb"}``.
    """
    try:
        status: dict[str, float] = {}
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("VmRSS", "VmHWM"):
                    # Values are in kB; convert to MiB.
                    status[key] = float(rest.strip().split()[0]) / 1024.0
        if status:
            return {"vm_rss_mb": status.get("VmRSS", 0.0),
                    "vm_hwm_mb": status.get("VmHWM", 0.0)}
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource  # only on POSIX

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"ru_maxrss_mb": float(rss_kb) / 1024.0}
    except (ImportError, AttributeError, OSError):
        return None


def platform_brief() -> dict[str, Any]:
    """Non-fatal platform facts for the deploy manifest / logs."""
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "is_jetson": is_jetson(),
        "tegrastats": tegrastats_available(),
        "meminfo_mb": system_meminfo_mb(),
        "onxruntime_providers": available_providers(),
    }


# ---------------------------------------------------------------------------
# Provider resolution
# ---------------------------------------------------------------------------


def resolve_execution_providers(
    preferred: list[str] | None = None,
    allow_fallback: bool = True,
) -> tuple[list[str], list[str]]:
    """Resolve a requested provider list against this ort build.

    Args:
        preferred (list[str] | None): Priority-ordered provider names;
            defaults to ``[Tensorrt, CUDA, CPU]``.
        allow_fallback (bool): If True, drop unavailable providers and
            log the fallback; if False, raise on any missing provider.

    Returns:
        tuple[list[str], list[str]]: ``(resolved_providers, notes)`` where
        ``notes`` are human-readable log lines describing what was
        requested, what is available, and any fallback taken.

    Raises:
        ImportError: If onnxruntime is not installed.
        RuntimeError: If ``allow_fallback=False`` and a requested provider
            is unavailable, or if no provider at all is usable.
    """
    requested = preferred or list(PREFERRED_PROVIDERS)
    if not requested:
        raise ValueError("preferred must be a non-empty provider list")
    available = available_providers()
    notes = [f"requested providers: {requested}",
             f"available providers: {available}"]

    resolved = [p for p in requested if p in available]
    missing = [p for p in requested if p not in available]
    if missing:
        soft = " (falling back)" if allow_fallback else ""
        notes.append(
            f"unavailable: {missing}{soft} — present on this host: {available}"
        )
        if not allow_fallback:
            raise RuntimeError(
                f"requested provider(s) unavailable on this host: {missing}. "
                f"Available: {available}. Re-run with allow_fallback=True or "
                "--providers limited to what the runtime exposes."
            )
    if not resolved:
        cpu = "CPUExecutionProvider"
        if cpu not in available:
            raise RuntimeError(
                f"no usable execution provider — not even {cpu} is exposed "
                f"(available: {available})"
            )
        notes.append(f"no requested provider available — using {cpu}")
        resolved = [cpu]
    notes.append(f"resolved providers: {resolved}")
    return resolved, notes


# ---------------------------------------------------------------------------
# Artifact validation & staging
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_labels(labels_path: str | Path) -> dict[str, Any]:
    """Check the shared label map contract (IDLE at 0, contiguous ids)."""
    from model_a.features import load_label_map

    label_to_id, id_to_label = load_label_map(labels_path)
    by_id: dict[int, str] = {}
    for k, v in id_to_label.items():
        try:
            by_id[int(k)] = v
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-integer id in id_to_label: {k!r}") from exc
    n = len(by_id)
    if int(label_to_id["IDLE"]) != 0:
        raise ValueError("labels.json must map IDLE to class 0")
    ids = sorted(by_id)
    if ids != list(range(n)):
        raise ValueError(
            f"labels.json ids must be contiguous 0..{n - 1}, got {ids}"
        )
    return {
        "num_classes": n,
        "idle_id": int(label_to_id["IDLE"]),
        "glosses": [by_id[i] for i in range(n)],
    }


def validate_onnx(onnx_path: str | Path) -> dict[str, Any]:
    """Probe the ONNX graph's I/O contract via an onnxruntime session.

    Expects input ``(batch, 30, 104)`` float32 named ``"input"`` and
    output ``(batch, N)`` float32 named ``"logits"``, matching what
    ``export_onnx`` emits. The probe itself uses the CPU provider so it
    runs on any host.
    """
    try:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "onnxruntime is required to probe the ONNX graph"
        ) from exc

    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    name, shape, dtype = inp.name, list(inp.shape), inp.type
    # onnxruntime reports dynamic dims as None/str; normalize to ints where
    # possible for the JSON manifest.
    shape_ints = [int(d) if isinstance(d, int) else None for d in shape]
    expected = [None, 30, 104]
    if shape_ints != expected:
        raise ValueError(
            f"ONNX input {name!r} has shape {shape_ints}, expected "
            f"(batch, 30, 104)"
        )
    return {
        "input_name": name,
        "input_shape": shape_ints,
        "input_dtype": dtype,
        "output_name": out.name,
        "output_shape": [int(d) if isinstance(d, int) else None
                         for d in list(out.shape)],
        "output_dtype": out.type,
    }


def stage_deployment(
    onnx_path: str | Path,
    labels_path: str | Path,
    out_dir: str | Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate + stage the deployment artifact bundle.

    Copies the ONNX graph, label map, and the headless engine modules
    into ``out_dir`` and writes a ``deploy_manifest.json`` describing
    sources, hashes, the graph contract, and host telemetry.

    Returns:
        dict[str, Any]: The deploy manifest (also written to disk unless
        ``dry_run``).
    """
    onnx_path = Path(onnx_path).resolve()
    labels_path = Path(labels_path).resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX graph not found: {onnx_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"labels file not found: {labels_path}")

    onnx_info = validate_onnx(onnx_path)
    labels_info = validate_labels(labels_path)

    here = Path(__file__).resolve().parent
    manifest: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dry_run": bool(dry_run),
        "onnx": {"source": str(onnx_path), "sha256": _sha256(onnx_path),
                 **onnx_info},
        "labels": {"source": str(labels_path), "sha256": _sha256(labels_path),
                   **labels_info},
        "engine_files": {},
        "platform": platform_brief(),
        "ram_budget_mb": ORIN_NANO_RAM_MB,
    }

    copies: list[tuple[Path, str]] = [(onnx_path, "model_a.onnx"),
                                      (labels_path, "labels.json")]
    for name in _DEPLOY_DEPENDENCIES:
        src = here / name
        if not src.is_file():
            raise FileNotFoundError(
                f"deployment dependency missing from model_a/: {src.name} "
                "(live_spotter imports it at runtime)"
            )
        copies.append((src, src.name))
    # The remaining staged modules (live_spotter.py, features.py) are
    # copied from the package itself.
    for name in _DEPLOY_FILES:
        if name in ("model_a.onnx", "labels.json"):
            continue  # already staged above
        src = here / name
        if not src.is_file():
            raise FileNotFoundError(
                f"deployment dependency missing from model_a/: {src.name}"
            )
        copies.append((src, src.name))

    out = Path(out_dir)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    for src, dest_name in copies:
        manifest["engine_files"][dest_name] = {
            "source": str(src),
            "sha256": _sha256(src),
            "size_bytes": src.stat().st_size,
        }
        if not dry_run:
            shutil.copy2(src, out / dest_name)

    if not dry_run:
        (out / "deploy_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage model_a artifacts for Jetson Orin Nano "
                    "deployment and probe host telemetry."
    )
    parser.add_argument("--onnx-path", type=Path,
                        default=Path(__file__).resolve().parent / "model_a.onnx")
    parser.add_argument("--labels-path", type=Path,
                        default=Path(__file__).resolve().parent / "labels.json")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "deploy" / "jetson_model_a")
    parser.add_argument("--providers", type=str, default=None,
                        help="Comma-separated provider priority list, e.g. "
                             "TensorrtExecutionProvider,CUDAExecutionProvider")
    parser.add_argument("--no-fallback", action="store_true", default=False,
                        help="Fail hard if a requested provider is "
                             "unavailable (no CPU fallback).")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Validate and print the manifest without "
                             "writing any files.")
    return parser


def main(argv=None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)

    print("=" * 68)
    print("model_a deploy_jetson — artifact staging & host telemetry")
    print("=" * 68)

    brief = platform_brief()
    print(f"[platform  ] system={brief['system']} machine={brief['machine']} "
          f"python={brief['python']}")
    print(f"[hardware  ] jetson={brief['is_jetson']} "
          f"tegrastats={brief['tegrastats']} "
          f"meminfo_mb={brief['meminfo_mb']}")
    print(f"[providers ] available={brief['onxruntime_providers']}")

    preferred = None
    requested = None
    if args.providers:
        preferred = [p.strip() for p in args.providers.split(",") if p.strip()]
        requested = preferred
    resolved, notes = resolve_execution_providers(
        preferred=preferred, allow_fallback=not args.no_fallback
    )
    for note in notes:
        print(f"[resolve   ] {note}")
    if requested and not resolved:
        raise RuntimeError("provider resolution produced an empty list")

    manifest = stage_deployment(
        args.onnx_path, args.labels_path, args.out_dir, dry_run=args.dry_run
    )
    labels = manifest["labels"]
    print(f"[labels    ] {labels['num_classes']} classes, "
          f"IDLE->{labels['idle_id']}, contiguous ids "
          f"(verified)")
    print(f"[onnx      ] input={manifest['onnx']['input_name']!r} "
          f"shape={manifest['onnx']['input_shape']} "
          f"{manifest['onnx']['input_dtype']} -> output="
          f"{manifest['onnx']['output_name']!r} "
          f"shape={manifest['onnx']['output_shape']}")
    print(f"[ram       ] budget {ORIN_NANO_RAM_MB} MiB "
          f"(Orin Nano 8 GB unified)")
    print(f"[staging   ] {'dry-run: ' if args.dry_run else ''}staging "
          f"{len(manifest['engine_files'])} artifacts -> {args.out_dir}")
    for name, info in manifest["engine_files"].items():
        print(f"            - {name}  ({info['size_bytes']} B, "
              f"sha256 {info['sha256'][:12]}…)")
    if not args.dry_run:
        print(f"[manifest  ] wrote {args.out_dir}/deploy_manifest.json")
    return manifest


if __name__ == "__main__":
    main()
