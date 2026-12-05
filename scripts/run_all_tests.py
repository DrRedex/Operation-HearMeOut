#!/usr/bin/env python3
"""Discover and run every ``verify_*.py`` verification suite in the repo.

Suites are executed **sequentially** from the repository root exactly as
documented in each module's docstring (``python <path>``), capturing
stdout/stderr, with a per-suite timeout. At the end a summary table with
suite name, relative path, status and runtime is printed, and the process
exits non-zero if any suite failed or timed out.

Canonical order (matches the stage contract):

  model_a/verify_stage6..9, model_a/verify_vision_udp,
  model_b/verify_stageB1..B3, model_b/verify_stageB6..B9_fingerspelling,
  model_b/verify_live_asr

Any additional ``verify_*.py`` discovered in the tree is appended in
alphabetical order.

Run from the repository root::

    python scripts/run_all_tests.py [--timeout 3600] [--python PATH] [--list]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

#: (relative path, table label) in canonical stage order.
_CANONICAL: tuple[tuple[str, str], ...] = (
    ("model_a/verify_stage6.py", "Stage 6  (Model A)"),
    ("model_a/verify_stage7.py", "Stage 7  (Model A)"),
    ("model_a/verify_stage8.py", "Stage 8  (Model A)"),
    ("model_a/verify_stage9.py", "Stage 9  (Model A)"),
    ("model_a/verify_vision_udp.py", "Vision→UDP (Model A)"),
    ("model_b/verify_stageB1.py", "Stage B1 (Model B)"),
    ("model_b/verify_stageB2.py", "Stage B2 (Model B)"),
    ("model_b/verify_stageB3.py", "Stage B3 (Model B)"),
    ("model_b/verify_stageB6.py", "Stage B6 (Model B)"),
    ("model_b/verify_stageB7.py", "Stage B7 (Model B)"),
    ("model_b/verify_stageB8.py", "Stage B8 (Model B)"),
    ("model_b/verify_stageB9_fingerspelling.py", "Stage B9 (Model B)"),
    ("model_b/verify_live_asr.py", "Live ASR (Model B)"),
)

_EXCLUDED_DIRS = {".venv", "__pycache__", ".git", "scripts"}


def discover() -> list[Path]:
    """Find every ``verify_*.py`` under the repo root (canonical order first)."""
    candidates: list[Path] = []
    for path in REPO_ROOT.rglob("verify_*.py"):
        if any(part in _EXCLUDED_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        candidates.append(path)

    canonical = [REPO_ROOT / rel for rel, _ in _CANONICAL]
    order = {p.resolve(): i for i, p in enumerate(canonical)}

    def sort_key(path: Path) -> tuple[int, str]:
        if path.resolve() in order:
            return (order[path.resolve()], path.name)
        return (len(_CANONICAL), str(path.resolve()))

    return sorted(candidates, key=sort_key)


def run_suite(suite: Path, python: Path, timeout: int) -> tuple[int, float]:
    """Run one suite, returning (returncode, elapsed_seconds)."""
    print(f"\n>>> running {suite.relative_to(REPO_ROOT)} …")
    print("    " + "-" * 66)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [str(python), str(suite)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        elapsed = time.monotonic() - t0
        combined = (proc.stdout or "") + (proc.stderr or "")
        # Surface the suite's own tail so failures are diagnosable here.
        tail = [ln for ln in combined.splitlines() if ln.strip()][-12:]
        for ln in tail:
            print(f"    | {ln}")
        if proc.returncode != 0:
            print(f"    ! exit code {proc.returncode}")
        return proc.returncode, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        print(f"    ! TIMED OUT after {timeout}s")
        return 124, elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all verify_*.py suites sequentially and summarize.",
    )
    parser.add_argument("--timeout", type=int, default=3600,
                        help="per-suite timeout in seconds (default 3600)")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON,
                        help=f"interpreter used to run suites "
                             f"(default: {DEFAULT_PYTHON})")
    parser.add_argument("--list", action="store_true",
                        help="print the discovered suites and exit")
    args = parser.parse_args(argv)

    suites = discover()
    if args.list:
        for suite in suites:
            print(f"  {suite.relative_to(REPO_ROOT)}")
        return 0

    if not suites:
        print("No verify_*.py suites found.", file=sys.stderr)
        return 1
    if not args.python.is_file():
        print(f"Interpreter not found: {args.python}", file=sys.stderr)
        return 2

    print(f"Found {len(suites)} verification suite(s); interpreter: {args.python}")

    results: list[tuple[str, str, int, float]] = []
    failed = 0
    for suite in suites:
        rel = suite.relative_to(REPO_ROOT)
        label = next((lab for r, lab in _CANONICAL if rel == r), suite.stem)
        rc, elapsed = run_suite(suite, args.python, args.timeout)
        status = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            failed += 1
        results.append((label, str(rel), rc, elapsed))
        print(f"    {status} in {elapsed:.1f}s — {rel}")

    print()
    print("=" * 86)
    print("VERIFICATION SUMMARY")
    print("=" * 86)
    print(f"  {'SUITE':<22s} {'PATH':<42s} {'STATUS':<6s} {'TIME':>8s}")
    print("  " + "-" * 82)
    for label, rel, rc, elapsed in results:
        status = "PASS" if rc == 0 else "FAIL"
        print(f"  {label:<22s} {rel:<42s} {status:<6s} {elapsed:>7.1f}s")
    print("  " + "-" * 82)
    total = sum(el for *_rc, el in results)
    print(f"  {'TOTAL':<22s} {'':<42s} {len(results) - failed:<6d} {total:>7.1f}s")
    print(f"  {'':<22s} {'':<42s} PASSED: {len(results) - failed}/{len(results)}")
    print("=" * 86)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
