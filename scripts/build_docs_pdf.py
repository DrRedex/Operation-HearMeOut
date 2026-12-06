#!/usr/bin/env python3
"""Regenerate docs/pdf/hearmeout.pdf with pdflatex.

Requires: pdflatex (TeX Live). Pandoc/weasyprint/typst are NOT required.

Usage:
    python scripts/build_docs_pdf.py            # full build (3 passes) + cleanup
    python scripts/build_docs_pdf.py --clean    # only remove LaTeX auxiliary files
    python scripts/build_docs_pdf.py --keep-aux # keep .aux/.log/.toc/.out after build

Source of truth for content: the tracked Markdown under docs/ and the
repository code; the LaTeX master is docs/pdf/hearmeout.tex.
"""

import argparse
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(REPO_ROOT, "docs", "pdf")
MAIN_TEX = os.path.join(PDF_DIR, "hearmeout.tex")
MAIN_PDF = os.path.join(PDF_DIR, "hearmeout.pdf")

AUX_EXTS = (".aux", ".log", ".toc", ".out", ".lof", ".lot")

PASSES = 3  # enough to settle the ToC, cross-references, and longtable headers


def _run_pdflatex() -> None:
    """Run pdflatex twice; non-interactive, -halt-on-error."""
    if not shutil.which("pdflatex"):
        raise SystemExit("pdflatex not found on PATH — install TeX Live first.")
    for i in range(1, PASSES + 1):
        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={PDF_DIR}",
            MAIN_TEX,
        ]
        print(f"[pass {i}/{PASSES}] {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True,
                              encoding="utf-8", errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            # Print the tail of the log for diagnosis.
            log_path = os.path.join(PDF_DIR, "hearmeout.log")
            tail = ""
            if os.path.exists(log_path):
                with open(log_path, encoding="utf-8", errors="replace") as fh:
                    tail = "\n".join(fh.readlines()[-40:])
            print(proc.stdout[-4000:] if proc.stdout else "")
            print("---- log tail ----\n" + tail)
            raise SystemExit(f"pdflatex failed on pass {i} (see log above).")


def _cleanup() -> None:
    for name in os.listdir(PDF_DIR):
        if name.startswith("hearmeout") and name.endswith(AUX_EXTS):
            path = os.path.join(PDF_DIR, name)
            os.remove(path)
            print(f"removed {os.path.relpath(path, REPO_ROOT)}")
    # pdflatex, when given an absolute source path, can also emit
    # "<abs-path>.aux" style artifacts; be safe:
    for name in os.listdir(PDF_DIR):
        if name.endswith(AUX_EXTS) and not name.endswith((".tex",)):
            path = os.path.join(PDF_DIR, name)
            if os.path.splitext(name)[1] in AUX_EXTS:
                os.remove(path)
                print(f"removed {os.path.relpath(path, REPO_ROOT)}")


def _verify() -> None:
    if not os.path.exists(MAIN_PDF) or os.path.getsize(MAIN_PDF) == 0:
        raise SystemExit("build completed but hearmeout.pdf is missing/empty")
    print(f"OK: {os.path.relpath(MAIN_PDF, REPO_ROOT)} "
          f"({os.path.getsize(MAIN_PDF):,} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", action="store_true",
                    help="only remove LaTeX auxiliary files, do not rebuild")
    ap.add_argument("--keep-aux", action="store_true",
                    help="leave .aux/.log/.toc/.out in docs/pdf/ after the build")
    args = ap.parse_args()

    os.makedirs(PDF_DIR, exist_ok=True)

    if args.clean:
        _cleanup()
        return 0

    if not os.path.exists(MAIN_TEX):
        raise SystemExit(f"{MAIN_TEX} not found — nothing to build.")

    _run_pdflatex()
    if not args.keep_aux:
        _cleanup()
    _verify()
    print("Tip: run `python scripts/build_docs_pdf.py --clean` anytime to "
          "strip intermediates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
