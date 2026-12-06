"""Stage B7 (Model B): Jetson Orin Nano deployment runner & RAM budget.

This module owns the deployment plumbing for the local Translator SLM on
the NVIDIA Jetson Orin Nano (8 GB unified RAM):

- :class:`JetsonDeploymentConfig` — frozen, structured config targeting
  ``model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf`` with ``-c 1024``,
  configurable ``-ngl`` GPU offload, a version-aware memory-load flag
  (legacy ``--no-mmap`` or modern ``--load-mode``, see below), a
  health-check endpoint (``/health`` or ``/v1/models``) and the
  unified-RAM budget.
- :class:`JetsonRunner` — clean lifecycle management (``start()``,
  ``wait_ready()``, ``stop()``, context-manager support) with a
  deterministic **dry-run / mock-process mode** so everything runs on a
  developer laptop or CI with no physical board, no llama-server binary,
  and no 1.1 GB GGUF file on disk.

Memory-load flag (llama.cpp version gap), see also
``docs/jetson_deployment.md`` §5.4: modern llama.cpp (≥ b10242,
PR #20834) replaced the legacy ``--no-mmap`` flag with ``--load-mode``.
``build_command()`` stays deterministic (legacy ``--no-mmap`` default);
``auto_command()`` probes the installed ``llama-server --help`` once and
picks ``--load-mode none`` on modern builds, so real deployments work
with either llama.cpp version without manual flag editing.
- RAM helpers — ``system_ram_bytes()`` / ``system_ram_available_bytes()``
  (``/proc/meminfo`` with an ``os.sysconf`` fallback), model footprint
  estimation (real file size or a Q4_K_M constant), a layer-count
  heuristic (:func:`suggest_safe_ngl`) and a structured headroom report
  (:func:`ram_headroom_report`) for the 8 GB unified budget shared with
  Model A, ASR and TTS.

The real ``llama-server`` command line is reused from Stage B6
(:func:`model_b.orchestrator.build_llama_server_command`) so this stage
and the Stage B6 verify suite agree on the exact CLI shape.
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from model_b.orchestrator import (
    GGUF_ARTIFACT,
    LlamaServerConfig,
    auto_memory_flags,
    build_llama_server_command,
)

#: The Orin Nano's unified memory budget (GB) shared with Model A/ASR/TTS.
UNIFIED_RAM_BUDGET_GB: float = 8.0

#: Default health-check endpoint (llama-server ``/health``).
HEALTH_ENDPOINT_DEFAULT: str = "/health"
#: OpenAI-compatible models endpoint (accepted alternative).
MODELS_ENDPOINT: str = "/v1/models"

#: Q4_K_M footprint of the fine-tuned 1.7B model (B5 manifest, bytes).
ESTIMATED_MODEL_BYTES_Q4KM: int = 1_107_409_312
#: Rough KV-cache bytes per context token (documented heuristic; the
#: Qwen3-1.7B GQA KV cache is small — this is a conservative bound).
KV_CACHE_BYTES_PER_TOKEN: int = 512
#: Estimated baseline RAM for the rest of the live stack, in GB.
DEFAULT_OTHER_STAGES_GB: float = 2.2
#: Minimum comfortable unified-RAM headroom, in GB.
MIN_HEADROOM_GB: float = 0.5
#: Qwen3-1.7B transformer layer count (for the -ngl heuristic).
QWEN3_1_7B_LAYERS: int = 28


def _meminfo_value(key: str) -> float | None:
    """Read a ``MemTotal``-style value (in kB) from /proc/meminfo."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1])
    except OSError:
        pass
    return None


def system_ram_bytes() -> int:
    """Total physical system RAM in bytes (meminfo, then sysconf fallback).

    Falls back to the documented 8 GB Orin Nano unified memory so this
    helper is meaningful even on systems without ``/proc/meminfo``.
    """
    total_kb = _meminfo_value("MemTotal")
    if total_kb:
        return int(total_kb * 1024.0)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return int(8 * 1024**3)


def system_ram_available_bytes() -> int:
    """Currently available RAM in bytes (``MemAvailable``, sysconf est.)."""
    avail_kb = _meminfo_value("MemAvailable")
    if avail_kb:
        return int(avail_kb * 1024.0)
    # Fallback: total minus a conservative 25% system overhead.
    return int(system_ram_bytes() * 0.75)


def model_footprint_bytes(config: "JetsonDeploymentConfig | None" = None) -> int:
    """Model size on disk, or the Q4_K_M estimate when the file is absent."""
    if config is not None:
        path = Path(config.model)
        if path.is_file():
            return int(path.stat().st_size)
    return ESTIMATED_MODEL_BYTES_Q4KM


def estimate_kv_cache_bytes(config: "JetsonDeploymentConfig | None" = None) -> int:
    """Rough KV-cache size bound for the configured context window."""
    ctx = config.ctx_size if config is not None else 1024
    return max(1, int(ctx)) * KV_CACHE_BYTES_PER_TOKEN


def suggest_safe_ngl(
    model_bytes: int | None = None,
    *,
    budget_gb: float = UNIFIED_RAM_BUDGET_GB,
    other_stages_gb: float = DEFAULT_OTHER_STAGES_GB,
    gb_ram_per_layer: float = 0.04,
    min_headroom_gb: float = MIN_HEADROOM_GB,
    model_layers: int = QWEN3_1_7B_LAYERS,
) -> int:
    """Heuristic: max ``-ngl`` GPU layers that keep headroom in budget.

    ``gb_ram_per_layer`` is a documented rule-of-thumb for Q4_K_M
    Qwen3-1.7B on Orin; treat the result as a starting point, not a
    silicon measurement.
    """
    model_gb = (
        (float(model_bytes) / (1024.0**3))
        if model_bytes
        else (ESTIMATED_MODEL_BYTES_Q4KM / (1024.0**3))
    )
    room = budget_gb - model_gb - float(other_stages_gb) - float(min_headroom_gb)
    if room <= 0:
        return 1
    layers = int(room / float(gb_ram_per_layer))
    return max(1, min(int(model_layers), layers))


def ram_headroom_report(
    config: "JetsonDeploymentConfig | None" = None,
    *,
    other_stages_gb: float = DEFAULT_OTHER_STAGES_GB,
    min_headroom_gb: float = MIN_HEADROOM_GB,
    budget_gb: float | None = None,
) -> dict[str, Any]:
    """Structured unified-RAM headroom report for the Jetson budget.

    Estimates the model footprint (disk size or Q4_K_M constant) plus a
    conservative KV-cache bound plus the rest of the live stack (Model A,
    ASR, TTS), and reports whether the 8 GB budget is respected along
    with actionable warnings.
    """
    cfg = config if config is not None else JetsonDeploymentConfig(dry_run=True)
    budget = float(budget_gb if budget_gb is not None else cfg.ram_budget_gb)
    model_gb = model_footprint_bytes(cfg) / (1024.0**3)
    kv_gb = estimate_kv_cache_bytes(cfg) / (1024.0**3)
    total_gb = model_gb + kv_gb + float(other_stages_gb)
    headroom_gb = budget - total_gb

    warnings: list[str] = []
    if headroom_gb < min_headroom_gb:
        warnings.append(
            f"headroom {headroom_gb:.2f} GB below the {min_headroom_gb:.1f} GB "
            f"minimum; reduce -ngl or other-stage footprint"
        )
    if model_gb > budget * 0.5:
        warnings.append(
            f"model footprint {model_gb:.2f} GB exceeds half the "
            f"{budget:.1f} GB unified budget"
        )
    return {
        "budget_gb": round(budget, 3),
        "model_footprint_gb": round(model_gb, 4),
        "kv_cache_gb": round(kv_gb, 6),
        "other_stages_gb": round(float(other_stages_gb), 4),
        "total_estimated_gb": round(total_gb, 4),
        "headroom_gb": round(headroom_gb, 4),
        "min_headroom_gb": float(min_headroom_gb),
        "within_budget": bool(headroom_gb >= min_headroom_gb),
        "warnings": warnings,
    }


@dataclass(frozen=True)
class JetsonDeploymentConfig:
    """Structured deployment config for the Jetson Orin Nano translator.

    Defaults target ``model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf``
    with ``-c 1024``, ``--host 127.0.0.1 --port 8080`` and ``-ngl 99``.
    Set ``dry_run=True`` for deterministic laptop/CI runs (no board, no
    binary, no GGUF file required).

    Memory-load flag: ``load_mode=None`` keeps the legacy ``--no-mmap``
    in :meth:`build_command` (deterministic); real deployments can pin
    ``load_mode="none"`` (modern llama.cpp) or let :meth:`auto_command`
    probe the installed ``llama-server --help`` and pick the right flag.
    """

    model: str | Path = GGUF_ARTIFACT
    host: str = "127.0.0.1"
    port: int = 8080
    #: Context window — must cover the 3-turn payloads (B3 ceiling: 1024).
    ctx_size: int = 1024
    #: GPU offload layers; 99 = all layers on the Orin Nano GPU.
    ngl: int = 99
    #: Disable mmap so the 1.1 GB GGUF maps cleanly on the Orin Nano.
    no_mmap: bool = True
    #: Modern llama.cpp (≥ b10242 / PR #20834) memory-load mode; ``None``
    #: keeps the legacy ``--no-mmap`` default (or lets the runner probe).
    load_mode: str | None = None
    #: Health-check endpoint polled by wait_ready().
    health_endpoint: str = HEALTH_ENDPOINT_DEFAULT
    #: Readiness timeout and poll cadence.
    ready_timeout_seconds: float = 60.0
    poll_interval_seconds: float = 0.25
    #: HTTP timeout for a single health probe.
    http_timeout_seconds: float = 2.0
    #: Unified memory budget shared with Model A / ASR / TTS.
    ram_budget_gb: float = UNIFIED_RAM_BUDGET_GB
    #: Dry-run/mock mode: no real subprocess, no model file required.
    dry_run: bool = False
    #: Simulated startup delay (s) in dry-run mode before ``health_ok()``.
    ready_delay_seconds: float = 0.0
    #: Extra raw llama-server CLI flags.
    extra_args: tuple[str, ...] = ()

    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def health_url(self) -> str:
        ep = self.health_endpoint if self.health_endpoint.startswith("/") else f"/{self.health_endpoint}"
        return f"{self.base_url()}{ep}"

    def _server_config(self) -> LlamaServerConfig:
        """Inner Stage B6 config shared by the command renderers."""
        return LlamaServerConfig(
            model=str(self.model),
            host=self.host,
            port=self.port,
            ctx_size=self.ctx_size,
            ngl=self.ngl,
            no_mmap=self.no_mmap,
            load_mode=self.load_mode,
            extra_args=self.extra_args,
        )

    def build_command(self) -> list[str]:
        """Render the deterministic llama-server CLI (Stage B6 command)."""
        return build_llama_server_command(self._server_config())

    def auto_command(
        self, *, binary: str = "llama-server", timeout: float = 8.0
    ) -> list[str]:
        """Render the llama-server CLI with version-aware memory-load flags.

        Equivalent to :meth:`build_command`, but when ``load_mode`` is not
        pinned it probes ``<binary> --help`` once (see
        :func:`model_b.orchestrator.auto_memory_flags`) and emits
        ``--load-mode none`` on modern llama.cpp builds, falling back to
        the legacy ``--no-mmap`` otherwise.
        """
        flags = auto_memory_flags(self._server_config(), binary=binary, timeout=timeout)
        return build_llama_server_command(self._server_config(), memory_flags=flags)


#: Minimal duck-typed stand-in for a :class:`subprocess.Popen`.
class _MockProcess:
    """Deterministic fake process for dry-run mode: starts 'running',
    ``terminate()``/``kill()`` mark it stopped. Never spawns anything."""

    def __init__(self, command: list[str]) -> None:
        self.command = list(command)
        self.returncode: int | None = None
        self._terminated = False

    def poll(self) -> int | None:
        return self.returncode if self._terminated else None

    def terminate(self) -> None:
        self._terminated = True
        self.returncode = self.returncode if self.returncode is not None else 0

    def kill(self) -> None:
        self._terminated = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002 - duck-type parity
        return int(self.poll() if self.returncode is not None else 0)


#: ``(command: list[str]) -> process`` injection point for tests (lets a
#: client provide a fake Popen so real-mode HTTP wiring can be exercised
#: without llama-server or the GGUF file).
ProcessFactory = Callable[[list[str]], Any]


class JetsonRunner:
    """Lifecycle-managed llama-server runner for the Orin Nano."""

    def __init__(
        self,
        config: JetsonDeploymentConfig | None = None,
        *,
        health_fn: Callable[[], bool] | None = None,
        process_factory: ProcessFactory | None = None,
    ) -> None:
        self.config = config or JetsonDeploymentConfig(dry_run=True)
        #: Injectable readiness probe: overrides dry-run/HTTP simulation.
        self._health_fn = health_fn
        #: Injectable process constructor (test seam for real-mode wiring).
        self._process_factory = process_factory
        self.command: list[str] = list(self.config.build_command())
        self.process: Any = None
        self.started: bool = False
        self._sim_ready_at: float | None = None

    # -- convenience ----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self.started and self.process is not None

    @property
    def health_url(self) -> str:
        return self.config.health_url()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> "JetsonRunner":
        """Start the server (or the deterministic mock in dry-run mode)."""
        if self.started:
            return self
        self.command = list(self.config.build_command())
        if self.config.dry_run:
            self.process = _MockProcess(self.command)
        else:
            # Version-aware memory-load flag: modern llama.cpp (≥ b10242 /
            # PR #20834) replaced the legacy --no-mmap flag with
            # --load-mode. Probe the installed binary once (unless the
            # config pins load_mode or a test seam injects the process)
            # so either llama.cpp build launches unchanged.
            if self._process_factory is None and self.config.load_mode is None:
                self.command = list(self.config.auto_command())
            model_path = Path(self.config.model)
            if self._process_factory is None and not model_path.is_file():
                raise FileNotFoundError(f"GGUF model not found: {model_path}")
            if self._process_factory is not None:
                self.process = self._process_factory(self.command)
            else:
                self.process = subprocess.Popen(
                    self.command,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        self.started = True
        # Simulated startup delay for dry-run readiness (0 -> immediately).
        self._sim_ready_at = (
            time.monotonic() + self.config.ready_delay_seconds
            if self.config.dry_run and self.config.ready_delay_seconds > 0
            else None
        )
        return self

    def health_ok(self) -> bool:
        """Probe readiness: injected fn > dry-run simulation > real HTTP."""
        if self._health_fn is not None:
            return bool(self._health_fn())
        if self.config.dry_run:
            if self._sim_ready_at is not None:
                return time.monotonic() >= self._sim_ready_at
            return True
        return self._http_health()

    def _http_health(self) -> bool:
        url = self.config.health_url()
        try:
            with urllib.request.urlopen(url, timeout=self.config.http_timeout_seconds) as resp:
                return 200 <= resp.status < 300
        except OSError:
            return False

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Poll the health endpoint until ready or ``timeout`` elapses."""
        deadline = time.monotonic() + (
            timeout if timeout is not None else self.config.ready_timeout_seconds
        )
        while True:
            if self.health_ok():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(max(0.0, self.config.poll_interval_seconds))

    def stop(self, timeout: float = 5.0) -> None:
        """Terminate the process (idempotent) and clear runner state."""
        if self.process is not None:
            try:
                self.process.terminate()
                try:
                    self.process.wait(timeout=timeout)
                except Exception:
                    self.process.kill()
            except Exception:
                pass
        self.process = None
        self.started = False
        self._sim_ready_at = None

    # -- context manager ------------------------------------------------------

    def __enter__(self) -> "JetsonRunner":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.stop()
        return False


__all__ = [
    "DEFAULT_OTHER_STAGES_GB",
    "ESTIMATED_MODEL_BYTES_Q4KM",
    "HEALTH_ENDPOINT_DEFAULT",
    "JetsonDeploymentConfig",
    "JetsonRunner",
    "KV_CACHE_BYTES_PER_TOKEN",
    "MIN_HEADROOM_GB",
    "MODELS_ENDPOINT",
    "ProcessFactory",
    "QWEN3_1_7B_LAYERS",
    "UNIFIED_RAM_BUDGET_GB",
    "estimate_kv_cache_bytes",
    "model_footprint_bytes",
    "ram_headroom_report",
    "suggest_safe_ngl",
    "system_ram_available_bytes",
    "system_ram_bytes",
]
