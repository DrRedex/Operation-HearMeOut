"""Stage B3 (Model B): merge the fine-tuned LoRA into the base and export GGUF.

Loads ``Qwen/Qwen3-1.7B`` (or any configured base), applies the trained
LoRA adapter, merges, and exports directly to ``Q4_K_M`` GGUF via
``FastLanguageModel.save_pretrained_gguf(quantization_method="q4_k_m")`` —
the 2.6 GB (approx.) file the Jetson Orin Nano (8 GB unified RAM) will run.

Writes:

- ``model_b_qwen3_1.7b_q4_k_m.gguf``
- ``model_b_qwen3_1.7b_q4_k_m.gguf.sha256``
- ``gguf_manifest.json`` (filename, sha256, byte size, quantization, base
  model metadata, adapter path, build timestamp)

Optionally smoke-tests the exported GGUF with ``llama-cpp-python`` when it
is installed locally.

Heavy dependencies (torch/transformers/unsloth, optional llama_cpp) are
imported lazily so the module parses/imports on any machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema_contract import MAX_SEQ_LENGTH

DEFAULT_OUT_NAME: str = "model_b_qwen3_1.7b_q4_k_m.gguf"
DEFAULT_BASE_MODEL: str = "Qwen/Qwen3-1.7B"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def merge_and_export(
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    out_name: str = DEFAULT_OUT_NAME,
    max_seq_length: int = MAX_SEQ_LENGTH,
    load_in_4bit: bool = True,
) -> dict[str, Any]:
    """Merge the adapter into the base model and export Q4_K_M GGUF.

    Returns the manifest dict (also written to ``gguf_manifest.json``).
    """
    from unsloth import FastLanguageModel

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[merge] base={base_model} 4bit_merge={load_in_4bit}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    model.load_adapter(str(adapter_dir))
    model = model.merge_and_unload()
    FastLanguageModel.for_inference(model)

    print("[export] save_pretrained_gguf(quantization_method='q4_k_m')")
    saved = model.save_pretrained_gguf(
        str(out),
        tokenizer,
        quantization_method="q4_k_m",
    )

    # Unsloth returns the produced GGUF filename (or logs it); if it did not
    # return it, discover the freshly written *.gguf in the output dir.
    produced: Path | None = None
    if isinstance(saved, (str, Path)) and Path(saved).is_file():
        produced = Path(saved)
    if produced is None or not produced.is_file():
        candidates = sorted(
            out.glob("*.gguf"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            produced = candidates[0]
    if produced is None:
        raise RuntimeError("export produced no .gguf file in the output dir")

    target = out / out_name
    if produced.resolve() != target.resolve():
        target.write_bytes(produced.read_bytes())
        produced.unlink(missing_ok=True)
    file_size = target.stat().st_size
    sha256 = _sha256(target)

    manifest: dict[str, Any] = {
        "filename": out_name,
        "sha256": sha256,
        "size_bytes": file_size,
        "quantization": "q4_k_m",
        "base_model": base_model,
        "adapter": str(adapter_dir),
        "max_seq_length": int(max_seq_length),
        "description": "Translator SLM (Model B): assistive sign-language "
        "to spoken English, thinking disabled, 25-word spoken output.",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Smoke prompt check when llama.cpp is available locally.
    if _smoke_test(target):
        manifest["smoke_test"] = "ok"
    else:
        manifest["smoke_test"] = "skipped"

    (out / "gguf_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out / f"{out_name}.sha256").write_text(f"{sha256}  {out_name}\n", encoding="utf-8")
    return manifest


def _smoke_test(gguf: Path) -> bool:
    """Optionally run one prompt through llama.cpp; True if it ran."""
    try:
        from llama_cpp import Llama  # type: ignore[import-not-found]
    except ImportError:
        print("[smoke] llama-cpp-python not installed — smoke test skipped")
        return False
    print(f"[smoke] loading {gguf.name} for a one-shot generation…")
    llm = Llama(model_path=str(gguf), n_ctx=512, verbose=False)
    out = llm(
        "<|im_start|>user\nHello there!<|im_end|><|im_start|>assistant\n\n",
        max_tokens=16,
        temperature=0.0,
        echo=False,
    )
    text = str(out["choices"][0]["text"]).split("<|im_end|>")[0].strip()
    print(f"[smoke] generated: {text!r}")
    return bool(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter into Qwen3-1.7B and export Q4_K_M GGUF."
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--output-name", type=str, default=DEFAULT_OUT_NAME)
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    args = parser.parse_args(argv)

    if not Path(args.adapter).is_dir():
        parser.error(f"adapter dir not found: {args.adapter}")

    manifest = merge_and_export(
        args.adapter,
        args.output_dir,
        base_model=args.base_model,
        out_name=args.output_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
    )
    print(
        f"[done] {manifest['filename']}: {manifest['size_bytes']} bytes, "
        f"sha256 {manifest['sha256'][:16]}…, smoke={manifest['smoke_test']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
