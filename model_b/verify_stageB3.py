"""Stage B3 verification: portable train bundle + local dry-run preflight.

Self-contained regression suite for ``model_b/train_bundle/``. It runs
inside a ``tempfile.TemporaryDirectory()`` (used to stage a standalone
copy of the bundle to prove portability, and to keep all generated
artifacts out of the repo), while asserting against the *real* bundle
files on disk.

Checks:

1. **Bundle completeness** — every required bundle file exists and parses
   cleanly; the four Python tools compile; configs are valid JSON;
   ``schema_contract.py`` exactly mirrors the Stage B1 contract
   (``SLM_SYSTEM_PROMPT`` byte-identical, same 66 active glosses,
   ``MAX_SPOKEN_WORDS = 25``, same ChatML prefill).
2. **Dataset integrity** — bundle ``train.jsonl`` (3,000 rows) and
   ``val.jsonl`` (200 rows) are byte-identical to ``model_b/data/``, pass
   full schema validation (payload round-trip, gloss vocabulary, targets),
   and share zero exact ``(context, clean_gestures, target_response)``
   overlap.
3. **Token ceiling** — every single ChatML example (train + val) fits
   ``<= 1024`` tokens by a conservative atom bound and lands under 350
   tokens by the offline subword estimator (target: *well below* 1024).
4. **Zero thinking-tag leakage** — every prompt uses the exact empty
   ``<|im_start|>assistant\\n\\n`` prefill; zero targets contain think
   tags, JSON, markdown, or the ``thinking`` / ``response`` substrings.
5. **Platform configs & CLI dry-run** — ``colab_t4_l4.json`` and
   ``dgx_spark.json`` match the exact platform specs, ``Dockerfile_DGX_Spark``
   pins the NGC base image + ``--no-deps`` unsloth install, and
   ``train_slm.py --dry-run`` exits 0 for both presets — from the repo and
   from a standalone copy of the bundle (no repo files needed).

Run from the repository root:

    python model_b/verify_stageB3.py
    # or
    python -m model_b.verify_stageB3
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.slm_schema import (
    ACTIVE_GLOSSES as PYDANTIC_ACTIVE_GLOSSES,
    SLM_SYSTEM_PROMPT,
    SLMInputPayload,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE = REPO_ROOT / "model_b" / "train_bundle"
DATA_DIR = REPO_ROOT / "model_b" / "data"

# Load the bundle's stdlib contract by file path so the Stage B1 parity
# checks run against the *exact* shipped source without adding the bundle
# to sys.path (keeps static analysis clean too).
_SC_SPEC = importlib.util.spec_from_file_location(
    "schema_contract", BUNDLE / "schema_contract.py"
)
assert _SC_SPEC is not None and _SC_SPEC.loader is not None
sc = importlib.util.module_from_spec(_SC_SPEC)
_SC_SPEC.loader.exec_module(sc)

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "train.jsonl",
    "val.jsonl",
    "schema_contract.py",
    "train_slm.py",
    "eval_slm.py",
    "export_gguf.py",
    "sync_bundle_data.py",
    "configs/colab_t4_l4.json",
    "configs/dgx_spark.json",
    "Dockerfile_DGX_Spark",
    "requirements_colab.txt",
    "README_TRAIN.md",
)

_CHECKED: int = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result."""
    global _CHECKED
    _CHECKED += 1
    if not cond:
        raise AssertionError(f"[{name}] FAILED {detail}".strip())
    print(f"  ok  {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# 1. Bundle completeness + contract parity
# ---------------------------------------------------------------------------


def test_bundle_completeness() -> None:
    print("\n[1] bundle completeness & contract parity")
    missing = [f for f in REQUIRED_BUNDLE_FILES if not (BUNDLE / f).is_file()]
    check("required files present", not missing, f"missing: {missing}")

    # Every Python tool must compile cleanly (stdlib-only import surface).
    for pyfile in (
        "schema_contract.py",
        "train_slm.py",
        "eval_slm.py",
        "export_gguf.py",
        "sync_bundle_data.py",
    ):
        src = (BUNDLE / pyfile).read_text(encoding="utf-8")
        compile(src, str(BUNDLE / pyfile), "exec")
    check("python tools compile", True)

    # Configs parse as JSON objects.
    for cfg in ("configs/colab_t4_l4.json", "configs/dgx_spark.json"):
        raw = json.loads((BUNDLE / cfg).read_text(encoding="utf-8"))
        check(f"{cfg} is valid JSON", isinstance(raw, dict))

    # ---- contract parity: schema_contract mirrors slm_schema -------------
    check(
        "SLM_SYSTEM_PROMPT identical",
        sc.SLM_SYSTEM_PROMPT == SLM_SYSTEM_PROMPT,
    )
    check(
        "active glosses identical",
        set(sc.ACTIVE_GLOSSES) == set(PYDANTIC_ACTIVE_GLOSSES)
        and len(sc.ACTIVE_GLOSSES) == sc.EXPECTED_ACTIVE_COUNT,
        f"{len(sc.ACTIVE_GLOSSES)} glosses",
    )
    check("MAX_SPOKEN_WORDS == 25", sc.MAX_SPOKEN_WORDS == 25)
    check(
        "thinking-disabled prefill exact",
        sc.RESPONSE_TEMPLATE == "<|im_start|>assistant\n\n"
        and sc.THINKING_DISABLED_PREFILL == "\n\n",
    )
    check("MAX_SEQ_LENGTH == 1024", sc.MAX_SEQ_LENGTH == 1024)
    # Embedded fallback: exactly 67 entries (IDLE + 40 signs + A-Z).
    check(
        "embedded fallback 67 entries",
        len(sc.FALLBACK_LABEL_TO_ID) == sc.EXPECTED_NUM_CLASSES
        and sc.FALLBACK_LABEL_TO_ID["IDLE"] == 0
        and sc.FALLBACK_LABEL_TO_ID["HELLO"] == 1
        and sc.FALLBACK_LABEL_TO_ID["UNDERSTAND"] == 40
        and sc.FALLBACK_LABEL_TO_ID["A"] == 41
        and sc.FALLBACK_LABEL_TO_ID["Z"] == 66,
    )


# ---------------------------------------------------------------------------
# 2. Dataset integrity
# ---------------------------------------------------------------------------


def _row_key(row: dict) -> tuple:
    ctx = tuple((t["speaker"], t["text"]) for t in row["payload"]["context"])
    return (ctx, tuple(row["clean_gestures"]), row["target_response"])


def _load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_dataset_integrity() -> tuple[list[dict], list[dict]]:
    print("\n[2] dataset integrity inside train_bundle")
    for name in ("train.jsonl", "val.jsonl"):
        bundle_bytes = (BUNDLE / name).read_bytes()
        data_bytes = (DATA_DIR / name).read_bytes()
        check(
            f"{name} matches model_b/data",
            bundle_bytes == data_bytes,
            f"{len(bundle_bytes)} bytes",
        )

    train = _load_rows(BUNDLE / "train.jsonl")
    val = _load_rows(BUNDLE / "val.jsonl")
    check("train rows == 3000", len(train) == 3000, f"got {len(train)}")
    check("val rows == 200", len(val) == 200, f"got {len(val)}")

    train_keys = {_row_key(r) for r in train}
    val_keys = {_row_key(r) for r in val}
    check(
        "train/val zero overlap",
        train_keys.isdisjoint(val_keys),
        f"{len(train_keys & val_keys)} collisions",
    )

    # Full schema validation over both splits.
    n_bad = 0
    for split, rows in (("train", train), ("val", val)):
        for i, row in enumerate(rows):
            try:
                payload = SLMInputPayload.model_validate(row["payload"])
                sc.validate_spoken_output(row["target_response"])
                sc.validate_chatml_structure(row["chatml"], require_target=True)
                for tok in payload.gestures:
                    if tok.gloss not in sc.ACTIVE_GLOSSES:
                        raise ValueError(f"bad gloss {tok.gloss}")
                if len(payload.context) > 3:
                    raise ValueError("context > 3 turns")
            except Exception as exc:  # noqa: BLE001
                n_bad += 1
                if n_bad <= 3:
                    print(f"    schema violation {split}[{i}]: {exc}")
    check("all rows pass schema validation", n_bad == 0, f"{n_bad} violations")
    return train, val


# ---------------------------------------------------------------------------
# 3 + 4. Token ceiling & zero thinking-tag leakage
# ---------------------------------------------------------------------------


def test_token_ceiling_and_leakage(train: list[dict], val: list[dict]) -> None:
    print("\n[3] token ceiling (<= 1024, target < 350) & [4] zero leakage")
    worst_est = 0
    worst_atom = 0
    worst_len = 0
    leak_targets = 0
    bad_prefills = 0
    bad_ends = 0
    n_rows = 0
    for rows in (train, val):
        chatmls = [r["chatml"] for r in rows]
        top_words = sc.build_top_words(chatmls, k=4096)
        for row in rows:
            n_rows += 1
            chatml = row["chatml"]
            est = sc.estimate_tokens(chatml, top_words)
            atom = sc.count_atoms(chatml)
            worst_est = max(worst_est, est)
            worst_atom = max(worst_atom, atom)
            worst_len = max(worst_len, len(chatml))
            if est > sc.TOKEN_TARGET_MAX:
                raise AssertionError(f"estimate {est} >= {sc.TOKEN_TARGET_MAX}")
            if atom > sc.MAX_SEQ_LENGTH:
                raise AssertionError(f"atoms {atom} > {sc.MAX_SEQ_LENGTH}")
            if sc.RESPONSE_TEMPLATE not in chatml:
                bad_prefills += 1
            if chatml.count(sc.RESPONSE_TEMPLATE) != 1:
                bad_prefills += 1
            if not chatml.endswith(sc.IM_END):
                bad_ends += 1
            tgt = row["target_response"].lower()
            if (
                " thinking" in tgt
                or " response" in tgt
                or sc.THINK_OPEN in row["target_response"]
                or sc.THINK_CLOSE in row["target_response"]
                or "```" in row["target_response"]
            ):
                leak_targets += 1
            # JSON / markdown leakage caught by the spoken-output contract.
            sc.validate_spoken_output(row["target_response"])
    check(
        "token estimate < 350 everywhere",
        worst_est < 350,
        f"max est {worst_est} (chars {worst_len})",
    )
    check(
        "atom bound <= 1024 everywhere",
        worst_atom <= 1024,
        f"max atoms {worst_atom}",
    )
    check(
        "exact empty prefill once per chatml",
        bad_prefills == 0,
        f"{bad_prefills} violations",
    )
    check("chatml ends with <|im_end|>", bad_ends == 0, f"{bad_ends} violations")
    check(
        "zero thinking/response/json/markdown leakage in targets",
        leak_targets == 0,
        f"{leak_targets} targets",
    )


# ---------------------------------------------------------------------------
# 5. Platform configs, Dockerfile, CLI dry-run
# ---------------------------------------------------------------------------


def test_configs_dockerfile() -> None:
    print("\n[5] platform configs & Dockerfile")
    colab = json.loads((BUNDLE / "configs/colab_t4_l4.json").read_text(encoding="utf-8"))
    dgx = json.loads((BUNDLE / "configs/dgx_spark.json").read_text(encoding="utf-8"))

    expected_colab = {
        "load_in_4bit": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 2e-4,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "max_seq_length": 1024,
        "seed": 42,
        "eval_steps": 50,
        "save_steps": 50,
        "save_total_limit": 3,
        "logging_steps": 10,
    }
    for k, v in expected_colab.items():
        check(f"colab {k} == {v!r}", colab[k] == v, f"got {colab[k]!r}")
    check(
        "colab target_modules exact",
        colab["target_modules"]
        == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    check("colab base model Qwen/Qwen3-1.7B", colab["base_model"] == "Qwen/Qwen3-1.7B")

    expected_dgx = {
        "load_in_4bit": False,
        "bf16": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 2e-4,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "num_train_epochs": 3,
        "max_seq_length": 1024,
        "seed": 42,
    }
    for k, v in expected_dgx.items():
        check(f"dgx {k} == {v!r}", dgx[k] == v, f"got {dgx[k]!r}")

    docker = (BUNDLE / "Dockerfile_DGX_Spark").read_text(encoding="utf-8")
    check(
        "Dockerfile base image",
        "nvcr.io/nvidia/pytorch:25.11-py3" in docker,
    )
    check(
        "Dockerfile --no-deps unsloth install",
        "pip install --no-deps unsloth unsloth_zoo bitsandbytes" in docker,
    )
    check(
        "Dockerfile ulimit flags",
        "--ulimit memlock=-1 --ulimit stack=67108864" in docker,
    )
    req = (BUNDLE / "requirements_colab.txt").read_text(encoding="utf-8")
    for pkg in ("unsloth", "trl", "peft", "accelerate", "datasets", "pydantic"):
        check(f"requirements has {pkg}", pkg in req)
    readme = (BUNDLE / "README_TRAIN.md").read_text(encoding="utf-8")
    check("README references train_slm dry-run", "train_slm.py --dry-run" in readme)


def _run(argv: list[str], *, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *argv],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_cli_dry_run(tmp: Path) -> None:
    print("\n[6] train_slm.py CLI dry-run (exit 0, no GPU/torch needed)")
    cases = [
        ([str(BUNDLE / "train_slm.py"), "--dry-run"], REPO_ROOT, "colab default"),
        (
            [str(BUNDLE / "train_slm.py"), "--target", "dgx_spark", "--dry-run"],
            REPO_ROOT,
            "dgx_spark default",
        ),
        (
            [
                str(BUNDLE / "train_slm.py"),
                "--config",
                str(BUNDLE / "configs/colab_t4_l4.json"),
                "--dry-run",
            ],
            REPO_ROOT,
            "explicit colab config",
        ),
    ]
    for argv, cwd, label in cases:
        r = _run(argv, cwd=cwd)
        check(f"dry-run [{label}] exit 0", r.returncode == 0, r.stdout[-300:] + r.stderr[-300:])
        check(
            f"dry-run [{label}] reports data + ChatML OK",
            "config OK, datasets OK, ChatML structure OK" in r.stdout,
        )

    # Standalone portability: whole bundle copied alone into the temp dir.
    standalone = tmp / "standalone_bundle"
    shutil.copytree(BUNDLE, standalone)
    r = _run([str(standalone / "train_slm.py"), "--dry-run"], cwd=tmp)
    check(
        "standalone bundle dry-run exit 0 (no repo files)",
        r.returncode == 0,
        r.stdout[-300:] + r.stderr[-300:],
    )
    # Deterministic refresh tests: repo --force mirrors from model_b/data;
    # the standalone copy (already holding valid data) is a no-op, and
    # --force there degrades to a local no-op instead of failing.
    r = _run(
        [str(BUNDLE / "sync_bundle_data.py"), "--force"], cwd=REPO_ROOT
    )
    check(
        "sync_bundle_data (repo, --force) exits 0 and mirrors",
        r.returncode == 0 and "mirrored" in r.stdout,
        r.stdout[-300:] + r.stderr[-300:],
    )
    for extra, label, expected in (
        ([], "standalone no-op", "noop"),
        (["--force"], "standalone --force no-op", "noop_local"),
    ):
        r = _run(
            [str(standalone / "sync_bundle_data.py"), *extra], cwd=tmp
        )
        check(
            f"sync_bundle_data [{label}] exits 0",
            r.returncode == 0 and expected in r.stdout,
            r.stdout[-300:] + r.stderr[-300:],
        )


# ---------------------------------------------------------------------------


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        test_bundle_completeness()
        train, val = test_dataset_integrity()
        test_token_ceiling_and_leakage(train, val)
        test_configs_dockerfile()
        test_cli_dry_run(tmp)
    print(f"\nStage B3 verification PASSED — {_CHECKED} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
