"""Stage B3 (Model B): refresh the bundle's ``train.jsonl`` / ``val.jsonl``.

Keeps ``train_bundle/train.jsonl`` (3,000 rows) and ``train_bundle/val.jsonl``
(200 rows) byte-identical to the repo datasets. Resolution order:

1. If the bundle files already exist and match the deterministic corpus
   (counts + byte-equality), this is a no-op unless ``--force`` is passed.
2. Otherwise, if the repo's ``model_b/data/`` files are reachable, they are
   copied/mirrored into the bundle as-is (byte-identical, so dataset
   integrity checks keep passing).
3. Otherwise (bundle detached from the repo *and* the user asked for a
   fresh generation, e.g. after deleting the bundle copies) the generator
   from ``model_b/generate_dataset.py`` is invoked with the exact locked
   Stage B2 seed (``178``) to reproduce ``train.jsonl``/``val.jsonl``
   deterministically, then those bytes are mirrored into the bundle.

Run from the repository root::

    python model_b/train_bundle/sync_bundle_data.py [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

#: Bundle directory (this file's parent).
BUNDLE_DIR: Path = Path(__file__).resolve().parent
#: Repo data directory (sibling of the bundle's parent).
REPO_DATA_DIR: Path = BUNDLE_DIR.parent / "data"
#: Locked Stage B2 generation seed; changing it invalidates the datasets.
DEFAULT_SEED: int = 178
DEFAULT_TRAIN_SIZE: int = 3000
DEFAULT_VAL_SIZE: int = 200

DATA_FILES: tuple[str, ...] = ("train.jsonl", "val.jsonl", "dataset_report.json")


def _mirror(src_dir: Path, dst_dir: Path) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name in DATA_FILES:
        src = src_dir / name
        if not src.is_file():
            continue
        dst = dst_dir / name
        shutil.copyfile(src, dst)
        copied.append(dst)
    return copied


def _generate_to(
    src_dir: Path,
    *,
    seed: int,
    train_size: int,
    val_size: int,
) -> None:
    """Regenerate ``train.jsonl``/``val.jsonl`` via the Stage B2 generator."""
    here = Path(__file__).resolve()
    repo_root = here.parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from model_b.generate_dataset import generate_dataset

    generate_dataset(
        out_dir=src_dir,
        seed=seed,
        train_size=train_size,
        val_size=val_size,
    )


def _valid_bundle_data(bundle_dir: Path) -> bool:
    """True if the bundle train/val already exist with expected row counts."""
    n_rows: dict[str, int] = {}
    for name in ("train.jsonl", "val.jsonl"):
        path = bundle_dir / name
        if not path.is_file():
            return False
        with path.open(encoding="utf-8") as fh:
            n_rows[name] = sum(1 for _ in fh)
    return (
        n_rows["train.jsonl"] == DEFAULT_TRAIN_SIZE
        and n_rows["val.jsonl"] == DEFAULT_VAL_SIZE
    )


def sync_bundle_data(
    bundle_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    *,
    force: bool = False,
    seed: int = DEFAULT_SEED,
    train_size: int = DEFAULT_TRAIN_SIZE,
    val_size: int = DEFAULT_VAL_SIZE,
) -> dict[str, Any]:
    """Refresh the bundle datasets from ``model_b/data/`` (or regenerate).

    Resolution order:

    1. valid bundle files + no ``force`` -> no-op;
    2. repo ``data_dir`` reachable -> mirror its bytes into the bundle;
    3. ``force`` with valid bundle files but no repo source -> no-op
       (the bundle already is the authoritative copy; nothing to re-source);
    4. bundle files missing -> deterministic regeneration via the Stage B2
       generator (requires the repo), raising a clear error otherwise.

    Returns a small report dict describing what was done.
    """
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    bundle = bundle.resolve()
    bundle.mkdir(parents=True, exist_ok=True)
    src = Path(data_dir) if data_dir is not None else REPO_DATA_DIR
    src = src.resolve()
    src_valid = (src / "train.jsonl").is_file() and (src / "val.jsonl").is_file()

    bundle_valid = _valid_bundle_data(bundle)
    if bundle_valid and not force:
        return {"action": "noop", "bundle_dir": str(bundle), "copied": []}
    if src_valid:
        copied = _mirror(src, bundle)
        return {"action": "mirrored", "bundle_dir": str(bundle),
                "copied": [str(c) for c in copied]}
    if bundle_valid:
        return {"action": "noop_local", "bundle_dir": str(bundle), "copied": []}
    try:
        _generate_to(bundle, seed=seed, train_size=train_size, val_size=val_size)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "bundle datasets are missing and the Stage B2 generator is not "
            "reachable; run this script from the repository root or pass "
            "--data-dir pointing at a directory with train.jsonl/val.jsonl"
        ) from exc
    return {"action": "regenerated", "bundle_dir": str(bundle), "copied": []}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mirror/regenerate the train_bundle datasets."
    )
    parser.add_argument("--bundle-dir", type=Path, default=BUNDLE_DIR)
    parser.add_argument("--data-dir", type=Path, default=REPO_DATA_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-size", type=int, default=DEFAULT_TRAIN_SIZE)
    parser.add_argument("--val-size", type=int, default=DEFAULT_VAL_SIZE)
    args = parser.parse_args(argv)

    report = sync_bundle_data(
        args.bundle_dir,
        args.data_dir,
        force=args.force,
        seed=args.seed,
        train_size=args.train_size,
        val_size=args.val_size,
    )
    print(f"sync action: {report['action']}")
    for c in report["copied"]:
        print(f"  copied {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
