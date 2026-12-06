#!/usr/bin/env python3
"""Fetch and/or verify pretrained runtime assets for the Hackathon stack.

Targets (deployment-time downloads, default dir ``deploy/assets/``):

  * YOLO11n-Pose weights (COCO 17-kp full-body; *desktop* demo path only
    — the hand/sign pipeline needs the 21-kp hand model, exported
    on-device, see ``docs/jetson_deployment.md`` §3)
                                                -> ``yolo11n-pose.pt``
  * whisper.cpp ``ggml-tiny.en.bin`` (standard tiny.en checkpoint; the
    ``ggml-tiny.en-q5_0.bin`` quantized variant is also valid if a
    deployment pinned that name)                -> ``ggml-tiny.en.bin``
  * Piper TTS ``en_US-lessac-medium`` voice     -> ``en_US-lessac-medium.onnx``
                                                ``en_US-lessac-medium.onnx.json``

Repo-owned artifact (never downloaded; always checksum-verified):

  * ``model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf`` against its
    sibling ``.sha256`` file.

Modes:

  ``--verify-only``
      Check local state only — never touches the network. Prints a status
      table for every asset. The exit code is driven by the repo-owned
      GGUF (0 = present + checksum OK; 1 = missing/mismatched, with
      copy/export instructions). Missing *fetchable* weights are reported
      as MISSING but do not fail the run (they are deployment-time
      downloads; use ``--all``).

  ``--all``
      Download any missing fetchable asset (skips files already present),
      then run the same verification. Fails non-zero on any download or
      checksum error.

Run from the repository root::

    python scripts/fetch_pretrained.py --verify-only
    python scripts/fetch_pretrained.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "model_b" / "artifacts"
GGUF = ARTIFACTS_DIR / "model_b_qwen3_1.7b_q4_k_m.gguf"
GGUF_SHA = GGUF.with_name(f"{GGUF.name}.sha256")

DEFAULT_ASSETS_DIR = REPO_ROOT / "deploy" / "assets"

_UA = "Hackathon-fetch-pretrained/1.0"

#: (local name, canonical source URL) for the three deployment downloads.
ASSETS: tuple[tuple[str, str], ...] = (
    (
        "yolo11n-pose.pt",
        (
            "https://github.com/ultralytics/assets/releases/download/"
            "v8.3.0/yolo11n-pose.pt"
        ),
    ),
    (
        "ggml-tiny.en.bin",
        (
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
            "ggml-tiny.en.bin"
        ),
    ),
    (
        "en_US-lessac-medium.onnx",
        (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
        ),
    ),
    (
        "en_US-lessac-medium.onnx.json",
        (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
        ),
    ),
)


def sha256_hex(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 over a (potentially multi-GB) file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def parse_sha256_file(path: Path) -> str | None:
    """Return the expected hex digest from a ``<hash>  <name>`` file."""
    try:
        first = path.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError):
        return None
    return first.lower()


def fetch(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` (atomic write via a ``.part`` file)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with part.open("wb") as out:
            done = 0
            while block := resp.read(1 << 20):
                out.write(block)
                done += len(block)
                if total:
                    pct = 100.0 * done / total
                    print(f"    {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB "
                          f"({pct:.0f}%)")
    part.replace(dest)


# ---------------------------------------------------------------------------
# GGUF verification + recovery instructions
# ---------------------------------------------------------------------------


def verify_gguf() -> tuple[str, str]:
    """Return (status, detail) for the repo-owned GGUF artifact.

    Status is one of ``OK`` / ``MISSING`` / ``MISMATCH`` / ``NO-SHA-FILE``.
    """
    if not GGUF.is_file():
        return "MISSING", f"{GGUF.relative_to(REPO_ROOT)} not found"
    expected = parse_sha256_file(GGUF_SHA)
    if expected is None:
        return "NO-SHA-FILE", f"{GGUF_SHA.relative_to(REPO_ROOT)} unreadable"
    actual = sha256_hex(GGUF)
    if actual != expected:
        return "MISMATCH", f"expected {expected[:16]}… got {actual[:16]}…"
    return "OK", f"sha256 {actual[:16]}… matches"


def print_gguf_instructions() -> None:
    """Print clear copy/export instructions when the GGUF is missing/bad."""
    print()
    print("=" * 72)
    print("MODEL B GGUF RECOVERY — export or copy instructions")
    print("=" * 72)
    print(f"Required artifact: {GGUF.relative_to(REPO_ROOT)}")
    print(f"Checksum file:     {GGUF_SHA.relative_to(REPO_ROOT)}")
    print()
    print("Option 1 — export on the DGX Spark / Colab training host:")
    print("    python model_b/train_bundle/export_gguf.py \\")
    print("        --adapter <LoRA_ADAPTER_DIR> \\")
    print("        --output-dir model_b/artifacts")
    print("    (writes the .gguf, .sha256 and gguf_manifest.json)")
    print()
    print("Option 2 — copy the three artifact files back from a previous")
    print("training run (host path shown as <ART>):")
    print("    scp <ART>/model_b_qwen3_1.7b_q4_k_m.gguf       \\")
    print("        <ART>/model_b_qwen3_1.7b_q4_k_m.gguf.sha256 \\")
    print("        <ART>/gguf_manifest.json                    \\")
    print("        model_b/artifacts/")
    print()
    print("See model_b/train_bundle/README_TRAIN.md for the full workflow.")


# ---------------------------------------------------------------------------
# Fetchable assets
# ---------------------------------------------------------------------------


def check_fetchable(assets_dir: Path) -> list[tuple[str, str, str]]:
    """Return (name, status, detail) rows for the three fetchable assets."""
    rows: list[tuple[str, str, str]] = []
    for name, _url in ASSETS:
        path = assets_dir / name
        if path.is_file() and path.stat().st_size > 0:
            rows.append((name, "OK", f"{path.stat().st_size / 1e6:.1f} MB"))
        else:
            rows.append((name, "MISSING", "use --all to download"))
    return rows


def fetch_all(assets_dir: Path) -> None:
    """Download every missing fetchable asset."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    for name, url in ASSETS:
        dest = assets_dir / name
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"skip   {name} (already present)")
            continue
        print(f"fetch  {name}")
        try:
            fetch(url, dest)
        except Exception as exc:
            raise SystemExit(f"download failed for {name}: {exc}") from exc
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch/verify pretrained runtime assets "
                    "(YOLO11n-Pose, whisper.cpp, Piper TTS) and verify the "
                    "Model B GGUF checksum.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="check local state only; never touch the network (default)",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="download missing fetchable assets, then verify everything",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help=f"directory for fetchable weights (default: {DEFAULT_ASSETS_DIR})",
    )
    args = parser.parse_args(argv)

    assets_dir = args.assets_dir.resolve()

    if args.all:
        print("Fetching deployment weights…")
        fetch_all(assets_dir)

    print("=" * 72)
    print("PRETRAINED ASSET STATUS")
    print("=" * 72)

    rows = check_fetchable(assets_dir)
    for name, status, detail in rows:
        print(f"  [{'OK' if status == 'OK' else '  '}] {status:<7s} {name:<38s} {detail}")

    gguf_status, gguf_detail = verify_gguf()
    print(f"  [{'OK' if gguf_status == 'OK' else '  '}] {gguf_status:<7s} "
          f"{GGUF.name:<38s} {gguf_detail}")

    print("=" * 72)

    if gguf_status != "OK":
        print_gguf_instructions()
        return 1
    missing = [name for name, status, _ in check_fetchable(assets_dir)
               if status != "OK"]
    if missing:
        print(f"Note: {len(missing)} fetchable asset(s) not present locally; "
              f"run with --all to download them.")
    print("GGUF checksum verified OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
