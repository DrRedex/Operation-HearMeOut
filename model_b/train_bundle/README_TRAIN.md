# Translator SLM (Model B) — External Training Bundle

Portable, self-contained training kit for the **Model B translator SLM**:
a fine-tuned `Qwen/Qwen3-1.7B` with thinking
**disabled**, plain **English spoken output** (≤ 25 words), later quantized
to `Q4_K_M` GGUF for the NVIDIA Jetson Orin Nano (8 GB unified RAM).

This directory is fully self-contained: zip it, upload it to Google Colab
(or copy it to a DGX Spark node), no other repo files needed.

---

## Contents

| File | Purpose |
|---|---|
| `train.jsonl` / `val.jsonl` | 3,000 / 200 SFT examples (sync with `sync_bundle_data.py`) |
| `schema_contract.py` | stdlib-only contract: 66 glosses (40 signs + A–Z), system prompt, 25-word output checks, ChatML validation, offline token estimator |
| `train_slm.py` | QLoRA/BF16-LoRA fine-tuning CLI (Unsloth + TRL, assistant-only response masking, `--dry-run`) |
| `eval_slm.py` | evaluate a LoRA adapter, GGUF, or `llama-server` against `val.jsonl` → `eval_report.json` |
| `export_gguf.py` | merge LoRA → export `Q4_K_M` GGUF → sha256 + `gguf_manifest.json` |
| `sync_bundle_data.py` | mirror/regenerate the JSONL datasets deterministically |
| `configs/colab_t4_l4.json` | 4-bit QLoRA preset for Colab T4/L4 (16 GB) |
| `configs/dgx_spark.json` | BF16 LoRA preset for DGX Spark |
| `Dockerfile_DGX_Spark` | NVIDIA PyTorch 25.11 container + Unsloth bitsandbytes |
| `requirements_colab.txt` | lightweight Colab deps |

## Dataset contract

- `train.jsonl`: 3,000 rows, `val.jsonl`: 200 rows (locked, disjoint).
- Every gesture is one of the 66 active glosses (never `IDLE`), plus
  coalesced `SPELL:...` fingerspelling tokens (e.g. `SPELL:F-A-I-Z`);
  `target_response` ≤ 25 words, no JSON/markdown/thinking leakage.
- ChatML uses the Qwen3 thinking-disabled prefill
  `<|im_start|>assistant\n\n<target><|im_end|>`. Offline token estimate
  per example is < 350 tokens (well under `max_seq_length=1024`).

## Quick start

### Google Colab (T4/L4, 16 GB)

```python
# 1) Unsloth environment cell, then:
# !pip install --no-deps unsloth unsloth_zoo bitsandbytes
# !pip install -r requirements_colab.txt

# 2) Verify everything offline before training:
# !python train_slm.py --dry-run                       # colab preset
# !python train_slm.py --config configs/dgx_spark.json --dry-run

# 3) Train (T4/L4 default):
# !python train_slm.py --target colab --output-dir /content/model_b_checkpoints
```

Google Drive persistence (checkpoint dir on Drive, resumeable via the
`--drive-checkpoint-dir` flag):

```python
from google.colab import drive
drive.mount('/content/drive')
# !python train_slm.py --output-dir /content/model_b_checkpoints \
#   --drive-checkpoint-dir /content/drive/MyDrive/model_b_sft
```

### DGX Spark

```bash
docker build -f Dockerfile_DGX_Spark -t model-b:dgx-spark .
docker run --gpus all --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$PWD":/workspace/train_bundle \
  model-b:dgx-spark \
  python train_slm.py --target dgx_spark --output-dir /workspace/out
```

## CLI reference

### `train_slm.py`

```
python train_slm.py [--target {colab,dgx_spark}] [--config PATH]
                    [--train-file PATH] [--val-file PATH]
                    [--output-dir PATH] [--drive-checkpoint-dir PATH]
                    [--dry-run]
```

- `--target colab` (default): `load_in_4bit=true`, batch 2, grad-accum 4.
- `--target dgx_spark`: `load_in_4bit=false`, `bf16=true`, batch 8, grad-accum 2.
- `--dry-run`: validates the platform config, loads both JSONL files, checks
  every ChatML example (structure + token ceiling), exits 0 **without** a
  GPU or torch. Reports `train_loss`/`eval_loss` history in
  `training_metrics.json` plus the best-epoch adapter in `<output>/best`.
- Assistant-only response masking: loss is computed strictly on the spoken
  target after `<|im_start|>assistant\n\n` (splits on
  `<|im_start|>user\n` and `<|im_start|>assistant\n\n`).

### `eval_slm.py`

```
python eval_slm.py --adapter <dir> [--base-model Qwen/Qwen3-1.7B]
python eval_slm.py --gguf <model_b_qwen3_1.7b_q4_k_m.gguf>
python eval_slm.py --server-url http://localhost:8080
```

Writes `eval_report.json`: format compliance, word-budget compliance,
exact-match, token-F1, normalized similarity — overall **and** stratified
by `is_noisy` (clean vs sensor-noise intent recovery).

### `export_gguf.py`

```
python export_gguf.py --adapter <dir> --output-dir <out>
```

Produces `model_b_qwen3_1.7b_q4_k_m.gguf` +
`.gguf.sha256` + `gguf_manifest.json` (Q4_K_M via
`save_pretrained_gguf(quantization_method="q4_k_m")`), with an optional
llama.cpp smoke check when `llama-cpp-python` is installed.

### `sync_bundle_data.py`

```
python sync_bundle_data.py            # no-op when data already in sync
python sync_bundle_data.py --force    # re-mirror from ../data (or regenerate)
```
