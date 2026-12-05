"""Stage B3 (Model B): evaluate a trained Translator SLM against ``val.jsonl``.

Evaluates either:

- a LoRA adapter checkpoint (via Unsloth ``FastLanguageModel`` +
  ``transformers`` ``generate``), or
- a local GGUF file (via ``llama-cpp-python``), or
- a ``llama-server`` HTTP endpoint (``--server-url``).

and writes ``eval_report.json`` with:

1. **format compliance** — the share of generations that pass
   :func:`validate_spoken_output` (zero unclosed think tags, zero
   JSON/markdown/code-fence leakage),
2. **word-budget compliance** — share with ``<= 25`` words plus mean/max
   word counts,
3. **intent accuracy** — exact-match rate plus token-F1 and normalized
   similarity (``difflib.SequenceMatcher`` ratio) with the ground-truth
   target,
4. everything **stratified by ``is_noisy``** so clean (-intent) and noisy
   (sensor-corrupted) performance are reported separately.

Evaluation prompts are re-rendered from the stored ``payload`` so the
exact same JSON the dataset used (context + noisy gestures) is sent, with
the target text stripped and the thinking-disabled prefill appended.

Heavy dependencies (torch/transformers/unsloth/llama_cpp) load lazily.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema_contract import (
    MAX_SPOKEN_WORDS,
    RESPONSE_TEMPLATE,
    render_generation_prompt,
    spoken_word_count,
    tokenize_for_f1,
    validate_spoken_output,
)

BUNDLE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Generators (deterministic-ish; each yields prompt -> text)
# ---------------------------------------------------------------------------


def _make_adapter_predictor(
    adapter_dir: str,
    base_model: str,
    *,
    max_new_tokens: int,
    max_seq_length: int = 1024,
    load_in_4bit: bool = True,
    temperature: float = 0.0,
    seed: int = 42,
) -> Callable[[str], str]:
    """Build a predictor from a LoRA adapter merged over the base model."""
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    model.load_adapter(str(adapter_dir))
    FastLanguageModel.for_inference(model)

    def predict(prompt: str) -> str:
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.95,
                do_sample=temperature > 0.0,
                seed=seed,
            )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    return predict


def _make_gguf_predictor(gguf_path: str, *, n_ctx: int, max_new_tokens: int, seed: int = 42) -> Callable[[str], str]:
    """Build a predictor over a GGUF file via llama-cpp-python."""
    from llama_cpp import Llama  # type: ignore[import-not-found]

    llm = Llama(model_path=str(gguf_path), n_ctx=n_ctx, seed=seed, verbose=False)

    def predict(prompt: str) -> str:
        out = llm(
            prompt,
            max_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            echo=False,
        )
        return str(out["choices"][0]["text"])

    return predict


def _make_server_predictor(server_url: str, *, max_new_tokens: int, timeout: float = 60.0) -> Callable[[str], str]:
    """Build a predictor over a llama-server / vLLM OpenAI-compatible endpoint."""
    import urllib.request

    base = server_url.rstrip("/")
    if base.endswith("/v1"):
        base = base.removesuffix("/v1")

    def predict(prompt: str) -> str:
        body = json.dumps(
            {
                "prompt": prompt,
                "max_tokens": max_new_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 42,
                "stop": ["<|im_end|>"],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["content"])

    return predict


# ---------------------------------------------------------------------------
# Metrics (pure)
# ---------------------------------------------------------------------------


def _token_f1(pred: str, ref: str) -> float:
    p = tokenize_for_f1(pred)
    r = tokenize_for_f1(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = sum((min(p.count(t), r.count(t)) for t in set(p)), 0)
    if common == 0:
        return 0.0
    precision = common / len(p)
    recall = common / len(r)
    return 2 * precision * recall / (precision + recall)


def _normalized_sim(pred: str, ref: str) -> float:
    return SequenceMatcher(None, pred.lower(), ref.lower()).ratio()


def _strip_prefill(raw: str) -> str:
    """Remove any accidental leading response-template artifact."""
    idx = raw.find(RESPONSE_TEMPLATE)
    if idx >= 0:
        return raw[idx + len(RESPONSE_TEMPLATE):]
    return raw


def evaluate(predict: Callable[[str], str], rows: list[dict[str, Any]], *, max_new_tokens: int) -> dict[str, Any]:
    """Run predictions over rows and compute stratified metrics."""
    totals: dict[str, list[bool]] = {"": []}
    per_words: dict[str, list[int]] = {"": []}
    per_exact: dict[str, list[bool]] = {"": []}
    per_f1: dict[str, list[float]] = {"": []}
    per_sim: dict[str, list[float]] = {"": []}
    failures: list[dict[str, Any]] = []

    for row in rows:
        payload = row["payload"]
        context_turns = [
            (t["speaker"], t["text"]) for t in payload.get("context", [])
        ]
        prompt = render_generation_prompt(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            context_turns,
        )
        raw = _strip_prefill(predict(prompt))
        raw = raw.split("<|im_end|>")[0].strip()
        ref = row["target_response"]

        try:
            cleaned = validate_spoken_output(raw)
            format_ok = True
        except ValueError:
            cleaned = raw[:200]
            format_ok = False

        words = spoken_word_count(cleaned) if format_ok else spoken_word_count(raw)
        budget_ok = words <= MAX_SPOKEN_WORDS
        exact = format_ok and cleaned == validate_spoken_output(ref)
        f1 = _token_f1(cleaned if format_ok else raw, ref)
        sim = _normalized_sim(cleaned if format_ok else raw, ref)

        strata = ["", "clean" if not row.get("is_noisy") else "noisy"]
        for s in strata:
            key = s if s else "overall"
            bucket_t = totals.setdefault(key, [])
            bucket_w = per_words.setdefault(key, [])
            bucket_x = per_exact.setdefault(key, [])
            bucket_f = per_f1.setdefault(key, [])
            bucket_s = per_sim.setdefault(key, [])
            bucket_t.append(format_ok)
            bucket_w.append(words)
            bucket_x.append(exact)
            bucket_f.append(f1)
            bucket_s.append(sim)

        if not format_ok or not budget_ok:
            failures.append(
                {
                    "example_id": row.get("example_id"),
                    "is_noisy": bool(row.get("is_noisy")),
                    "scenario": row.get("scenario"),
                    "target_response": ref,
                    "raw_output": raw,
                }
            )

    def _stats(key: str) -> dict[str, float]:
        n = len(totals[key])
        fmt = sum(totals[key]) / n
        budget = sum(w <= MAX_SPOKEN_WORDS for w in per_words[key]) / n
        em = sum(per_exact[key]) / n
        return {
            "n": n,
            "format_compliance": round(fmt, 4),
            "word_budget_compliance": round(budget, 4),
            "exact_match": round(em, 4),
            "token_f1_mean": round(sum(per_f1[key]) / n, 4),
            "normalized_sim_mean": round(sum(per_sim[key]) / n, 4),
            "mean_words": round(sum(per_words[key]) / n, 3),
            "max_words": max(per_words[key]),
        }

    return {
        "total_examples": len(rows),
        "max_new_tokens": max_new_tokens,
        "overall": _stats("overall"),
        "clean": _stats("clean"),
        "noisy": _stats("noisy"),
        "failure_examples": failures[:50],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a Translator SLM checkpoint/GGUF against val.jsonl."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir")
    src.add_argument("--gguf", type=Path, default=None, help="local Q4_K_M GGUF file")
    src.add_argument("--server-url", type=str, default=None, help="llama-server /completion URL")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    args = parser.parse_args(argv)

    val_file = args.val_file or BUNDLE_DIR / "val.jsonl"
    rows: list[dict[str, Any]] = []
    with val_file.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        parser.error(f"empty validation file: {val_file}")

    if args.adapter:
        predictor = _make_adapter_predictor(
            str(args.adapter),
            args.base_model,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=args.load_in_4bit,
        )
        source = {"kind": "adapter", "path": str(args.adapter), "base_model": args.base_model}
    elif args.gguf:
        predictor = _make_gguf_predictor(str(args.gguf), n_ctx=args.n_ctx, max_new_tokens=args.max_new_tokens)
        source = {"kind": "gguf", "path": str(args.gguf)}
    else:
        predictor = _make_server_predictor(args.server_url, max_new_tokens=args.max_new_tokens)
        source = {"kind": "server", "url": args.server_url}

    report = evaluate(predictor, rows, max_new_tokens=args.max_new_tokens)
    report["source"] = source

    out = args.output or BUNDLE_DIR / "eval_report.json"
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out} (overall format {report['overall']['format_compliance']}, "
          f"exact-match {report['overall']['exact_match']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
