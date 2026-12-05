"""Stage B3 (Model B): QLoRA fine-tuning entry point for the Translator SLM.

Trains ``Qwen/Qwen3-1.7B`` on the B2 JSONL
corpus with **assistant-only response masking**: loss is computed strictly
on the spoken-English target tokens after ``<|im_start|>assistant\\n\\n``
(the Qwen3 thinking-disabled prefill), never on the system/user prompt
boilerplate. See :data:`INSTRUCTION_TEMPLATE` / :data:`RESPONSE_TEMPLATE`
in ``schema_contract.py``.

Platform presets (``--target``):

- ``colab``     — 4-bit QLoRA (``load_in_4bit``), batch 2, grad-accum 4:
  fits a Colab T4/L4 16 GB GPU. Also supports ``--drive-checkpoint-dir``
  for Google Drive checkpoint persistence.
- ``dgx_spark`` — BF16 LoRA (``load_in_4bit=false``, ``bf16=true``),
  batch 8, grad-accum 2: fits an NVIDIA DGX Spark node (see
  ``Dockerfile_DGX_Spark``).

``--dry-run`` validates platform configs, loads and checks the JSONL
datasets and every ChatML example, and exits 0 **without importing torch,
transformers, or unsloth** (so the Stage B3 preflight runs on any machine).

Heavy dependencies are imported lazily inside functions, never at module
import time.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# Same-directory import: works both standalone (bundle zipped to Colab) and
# from the repo (script dir is put on sys.path by the interpreter).
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema_contract import (
    INSTRUCTION_TEMPLATE,
    MAX_SEQ_LENGTH,
    RESPONSE_TEMPLATE,
    build_top_words,
    estimate_tokens,
    validate_chatml_structure,
    validate_spoken_output,
)

BUNDLE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BUNDLE_DIR / "configs"

#: Every LoRA-able linear module of the Qwen3 architecture.
TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_REQUIRED_CONFIG_KEYS: tuple[str, ...] = (
    "target",
    "base_model",
    "max_seq_length",
    "load_in_4bit",
    "bf16",
    "fp16",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "warmup_ratio",
    "lr_scheduler_type",
    "eval_strategy",
    "eval_steps",
    "save_strategy",
    "save_steps",
    "save_total_limit",
    "logging_steps",
    "seed",
)


@dataclass(frozen=True)
class TrainConfig:
    """Validated training configuration loaded from a JSON config file."""

    target: str
    base_model: str
    max_seq_length: int
    load_in_4bit: bool
    bf16: bool
    fp16: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    learning_rate: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    num_train_epochs: int
    warmup_ratio: float
    lr_scheduler_type: str
    eval_strategy: str
    eval_steps: int
    save_strategy: str
    save_steps: int
    save_total_limit: int
    logging_steps: int
    seed: int
    #: Optional extra keys are preserved for training args passthrough.
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(
        cls, path: str | Path, *, target_hint: str | None = None
    ) -> TrainConfig:
        config_path = Path(path)
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except OSError as exc:  # pragma: no cover - path handling
            raise ValueError(f"cannot read config {config_path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"config {config_path} is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise TypeError(f"config {config_path} must be a JSON object")
        missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in raw]
        if missing:
            raise ValueError(
                f"config {config_path.name} missing required keys: {missing}"
            )
        declared = raw.get("target")
        if target_hint and declared and declared != target_hint:
            raise ValueError(
                f"--target {target_hint!r} conflicts with config target "
                f"{declared!r} in {config_path.name}"
            )
        if "max_seq_length" in raw and int(raw["max_seq_length"]) > MAX_SEQ_LENGTH:
            raise ValueError(
                f"max_seq_length {raw['max_seq_length']} exceeds "
                f"MAX_SEQ_LENGTH {MAX_SEQ_LENGTH}"
            )
        modules = tuple(raw["target_modules"])
        if set(modules) != set(TARGET_MODULES):
            raise ValueError(
                f"target_modules must be exactly {list(TARGET_MODULES)}, "
                f"got {list(modules)}"
            )
        known = {f.name for f in fields(cls)}
        extra = {k: raw[k] for k in raw if k not in known and k != "target"}
        return cls(
            target=declared or (target_hint or "colab"),
            base_model=str(raw["base_model"]),
            max_seq_length=int(raw["max_seq_length"]),
            load_in_4bit=bool(raw["load_in_4bit"]),
            bf16=bool(raw["bf16"]),
            fp16=bool(raw["fp16"]),
            lora_r=int(raw["lora_r"]),
            lora_alpha=int(raw["lora_alpha"]),
            lora_dropout=float(raw["lora_dropout"]),
            target_modules=modules,
            learning_rate=float(raw["learning_rate"]),
            per_device_train_batch_size=int(raw["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(raw["gradient_accumulation_steps"]),
            num_train_epochs=int(raw["num_train_epochs"]),
            warmup_ratio=float(raw["warmup_ratio"]),
            lr_scheduler_type=str(raw["lr_scheduler_type"]),
            eval_strategy=str(raw["eval_strategy"]),
            eval_steps=int(raw["eval_steps"]),
            save_strategy=str(raw["save_strategy"]),
            save_steps=int(raw["save_steps"]),
            save_total_limit=int(raw["save_total_limit"]),
            logging_steps=int(raw["logging_steps"]),
            seed=int(raw["seed"]),
            extra=extra,
        )

    def resolve_config(self) -> Path:
        """Default config file for this target (``colab_t4_l4.json`` etc.)."""
        name = {
            "colab": "colab_t4_l4.json",
            "dgx_spark": "dgx_spark.json",
        }.get(self.target)
        if name is None:
            raise ValueError(f"unknown target {self.target!r}")
        return CONFIG_DIR / name


# ---------------------------------------------------------------------------
# Dataset loading / validation (runs in dry-run without ML deps)
# ---------------------------------------------------------------------------


def _load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p.name}:{line_no} is not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"{p.name}:{line_no} must be a JSON object")
            rows.append(row)
    return rows


def check_dataset(
    rows: list[dict[str, Any]],
    *,
    name: str,
    top_words: frozenset[str],
) -> dict[str, Any]:
    """Validate every row's ChatML + target; return token/format stats."""
    n = len(rows)
    if n == 0:
        raise ValueError(f"{name} is empty")
    targets: list[str] = []
    max_tokens = 0
    for idx, row in enumerate(rows):
        chatml = row.get("chatml")
        if not isinstance(chatml, str) or not chatml:
            raise ValueError(f"{name} row {idx} missing 'chatml'")
        target = validate_chatml_structure(chatml)
        targets.append(target)
        max_tokens = max(max_tokens, estimate_tokens(chatml, top_words))
    # Target consistency: stored target must equal the ChatML-extracted one
    # and must pass the output contract.
    for idx, (row, tgt) in enumerate(zip(rows, targets)):
        stored = row.get("target_response")
        if stored is None:
            raise ValueError(f"{name} row {idx} missing 'target_response'")
        if validate_spoken_output(str(stored)) != tgt:
            raise ValueError(f"{name} row {idx} target_response != chatml target")
    return {"rows": n, "max_tokens": max_tokens}


# ---------------------------------------------------------------------------
# Training (imports unsloth/trl/transformers/datasets lazily)
# ---------------------------------------------------------------------------


def _load_sft_dataset(path: str | Path, split: str):
    """JSON -> HF dataset whose single column ``text`` is the ChatML string."""
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(Path(path)), split=split)

    def _fmt(ex: dict[str, Any]) -> dict[str, str]:
        return {"text": ex["chatml"]}

    return ds.map(_fmt).select_columns(["text"])


def _build_trainer(model, tokenizer, train_ds, eval_ds, args, seq_len):
    """SFTTrainer with assistant-only response masking.

    Preferred path uses TRL's ``train_on_responses_only`` (splitting on
    ``<|im_start|>user\\n`` and ``<|im_start|>assistant\\n\\n``); older TRL
    receives the equivalent ``DataCollatorForCompletionOnlyLM`` instead.
    """
    from trl import SFTTrainer

    try:
        return SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=args,
            max_seq_length=seq_len,
            packing=False,
            train_on_responses_only=True,
            instruction_template=INSTRUCTION_TEMPLATE,
            response_template=RESPONSE_TEMPLATE,
        )
    except TypeError:  # older TRL without the train_on_responses_only kwarg
        from trl import DataCollatorForCompletionOnlyLM

        collator = DataCollatorForCompletionOnlyLM(
            instruction_template=INSTRUCTION_TEMPLATE,
            response_template=RESPONSE_TEMPLATE,
            tokenizer=tokenizer,
        )
        return SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=args,
            max_seq_length=seq_len,
            packing=False,
            data_collator=collator,
        )


class _BestAdapterSaver:
    """Persists the best-validation adapter weights into ``<out>/best``."""

    def __init__(self) -> None:
        self.best_eval_loss: float | None = None

    def to_callback(self):
        """A TrainerCallback that tracks the best eval loss across evals."""
        from transformers import TrainerCallback

        class _BestCb(TrainerCallback):
            def __init__(self, owner: _BestAdapterSaver):
                self._owner = owner

            def on_evaluate(self, args, state, control, metrics, **kwargs):
                eval_loss = metrics.get("eval_loss")
                owner = self._owner
                if eval_loss is None:
                    return
                if (
                    owner.best_eval_loss is not None
                    and eval_loss >= owner.best_eval_loss
                ):
                    return
                owner.best_eval_loss = float(eval_loss)
                model = kwargs.get("model")
                if model is not None:
                    best_dir = Path(args.output_dir) / "best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(best_dir))

        return _BestCb(self)


def _write_training_metrics(output_dir: Path, log_history: list[dict[str, Any]]) -> None:
    train_loss = [
        float(h["loss"]) for h in log_history if h.get("loss") is not None
    ]
    eval_loss = [
        float(h["eval_loss"]) for h in log_history if h.get("eval_loss") is not None
    ]
    metrics = {
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "final_train_loss": train_loss[-1] if train_loss else None,
        "best_eval_loss": min(eval_loss) if eval_loss else None,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def train(
    config: TrainConfig,
    *,
    train_file: Path,
    val_file: Path,
    output_dir: Path,
    drive_checkpoint_dir: Path | None,
) -> dict[str, Any]:
    """Run the QLoRA/BF16 LoRA SFT loop (Colab or DGX Spark)."""
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = (
        Path(drive_checkpoint_dir) / "sft" if drive_checkpoint_dir else output_dir
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.base_model,
        max_seq_length=config.max_seq_length,
        dtype=None,  # auto: bf16 on DGX, fp16/4bit on T4/L4
        load_in_4bit=config.load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_r,
        target_modules=list(config.target_modules),
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )

    full_bs: int = (
        config.per_device_train_batch_size * config.gradient_accumulation_steps
    )
    if config.max_seq_length < 512:
        raise ValueError("max_seq_length < 512 is not supported")
    if full_bs < 4 or full_bs > 64:
        print(
            f"[warn] effective batch size {full_bs} outside the usual "
            "[4, 64] range; LR may need adjustment"
        )

    args = TrainingArguments(
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        optim=config.extra.get("optim", "adamw_8bit"),
        weight_decay=0.01,
        lr_scheduler_type=config.lr_scheduler_type,
        seed=config.seed,
        output_dir=str(checkpoint_dir),
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        report_to="none",
        run_name=f"model_b_{config.target}",
    )

    train_ds = _load_sft_dataset(train_file, split="train")
    val_ds = _load_sft_dataset(val_file, split="train")

    best_saver = _BestAdapterSaver()
    trainer = _build_trainer(
        model, tokenizer, train_ds, val_ds, args, config.max_seq_length
    )
    trainer.add_callback(best_saver.to_callback())

    print(f"[train] {config.target}: {config.base_model} "
          f"seq={config.max_seq_length} 4bit={config.load_in_4bit} "
          f"r={config.lora_r} alpha={config.lora_alpha} "
          f"lr={config.learning_rate} bs={config.per_device_train_batch_size} "
          f"grad_accum={config.gradient_accumulation_steps}")
    trainer.train()

    # Final adapter (HF LoRA) + metrics; best adapter already in <out>/best
    # when an eval loss was observed.
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    _write_training_metrics(output_dir, trainer.state.log_history)

    return {
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "best_eval_loss": best_saver.best_eval_loss,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-1.7B for the Translator SLM (Model B)."
    )
    parser.add_argument(
        "--target",
        choices=("colab", "dgx_spark"),
        default="colab",
        help="platform preset (default: colab)",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--drive-checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate config + datasets + ChatML structure, then exit 0 "
        "without loading torch/unsloth or touching a GPU",
    )
    args = parser.parse_args(argv)

    # ---- resolve & validate config -------------------------------------
    config_path = args.config
    if config_path is None:
        _default = {"colab": "colab_t4_l4.json", "dgx_spark": "dgx_spark.json"}
        config_path = CONFIG_DIR / _default[args.target]
    config = TrainConfig.from_file(config_path, target_hint=args.target)
    print(f"[config] {config_path} -> target={config.target} "
          f"base={config.base_model} 4bit={config.load_in_4bit} "
          f"bf16={config.bf16} r={config.lora_r} "
          f"lr={config.learning_rate} seed={config.seed}")

    # ---- resolve dataset files ------------------------------------------
    train_file = args.train_file or BUNDLE_DIR / "train.jsonl"
    val_file = args.val_file or BUNDLE_DIR / "val.jsonl"
    for f in (train_file, val_file):
        if not Path(f).is_file():
            parser.error(f"dataset file not found: {f}")

    # ---- dataset + ChatML checks (works on any machine) ------------------
    train_rows = _load_rows(train_file)
    val_rows = _load_rows(val_file)
    all_chatmls = [r["chatml"] for r in train_rows + val_rows]
    top_words = build_top_words(all_chatmls, k=4096)
    train_stats = check_dataset(train_rows, name="train.jsonl", top_words=top_words)
    val_stats = check_dataset(val_rows, name="val.jsonl", top_words=top_words)
    print(
        f"[data] train={train_stats['rows']} rows (max {train_stats['max_tokens']} "
        f"tokens), val={val_stats['rows']} rows (max {val_stats['max_tokens']} tokens)"
    )
    if train_stats["max_tokens"] > MAX_SEQ_LENGTH or val_stats["max_tokens"] > MAX_SEQ_LENGTH:
        parser.error("dataset exceeds max_seq_length after token estimate")

    if args.dry_run:
        print("[dry-run] config OK, datasets OK, ChatML structure OK — exiting 0")
        return 0

    # ---- real training (heavy imports) -------------------------------------
    output_dir = Path(args.output_dir) if args.output_dir else Path("model_b_checkpoints")
    result = train(
        config,
        train_file=train_file,
        val_file=val_file,
        output_dir=output_dir,
        drive_checkpoint_dir=args.drive_checkpoint_dir,
    )
    print(f"[done] adapter saved to {result['output_dir']} "
          f"(best_eval_loss={result['best_eval_loss']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
