# Hackathon — Sign Spotter (Model A) × Context-to-Speech SLM (Model B)

Two-model assistive-communications system targeting the **NVIDIA Jetson Orin
Nano 8 GB**: a wearable sign-language spotter (Model A) driving a
context-aware speech synthesizer (Model B), fused in a real-time 30 Hz loop.

- **Model A — The Sign Spotter**: 2-layer BiGRU (`< 500K` params) that maps a
  fused `(104,)` per-frame feature vector — hand-pose `[0:84]` + wrist
  IMU/sEMG `[84:104]` — to gloss classes from a single shared vocabulary
  (`model_a/labels.json`: `IDLE` at index 0 + 40 signs + `A`–`Z`).
- **Model B — Context-to-Speech SLM**: a fine-tuned, thinking-disabled
  `Qwen/Qwen3-1.7B` quantized to `Q4_K_M` GGUF that turns the spotted gloss
  sequence into plain English speech requests (≤ 25 words), with
  whisper.cpp ASR context and Piper TTS output.
- **30 Hz fusion loop**: camera frames (pose) aligned by timestamp with UDP
  wrist telemetry (IMU/sEMG) → `assemble_104_frame` → spotter debounce
  (whole-word latch + letter cooldown) → utterance accumulator (`SPELL:`
  coalescing, 21-IDLE-frame commit) → orchestrator → LLM → TTS.
  When no wrist boards are attached, the pipeline degrades to a
  **webcam-only fallback**: the `[84:104]` sensor block is zero-filled and
  the loop keeps running at 30 Hz.

---

## Repository layout

```text
Hackathon/
├── .gitignore                    # venv/caches, *.gguf/*.onnx/*.pt/*.bin/*.jsonl, outputs/, …
├── README.md                     # this file
├── live_pipeline.py              # Step 3 end-to-end 30 Hz live loop (vision + IMU/sEMG → speech)
│
├── model_a/                      # Model A: Sign Spotter (Stages 1–9, frozen)
│   ├── labels.json               # ← single source of truth: 67-class gloss vocabulary (IDLE + 40 + A–Z)
│   ├── checkpoints/              # best_model.pt, calibrated_model.pt (git-ignored)
│   ├── model_a.onnx              # exported spotter graph (git-ignored)
│   ├── sanity_stage1..5.py       # Stage 1–5 verifications (frozen)
│   ├── verify_stage6..9.py       # Stage 6–9 verifications (frozen)
│   ├── verify_vision_udp.py      # vision → UDP bridge verification
│   └── core pipeline modules     # dataset / features / model / train / live_spotter /
│                                 # udp_receiver / vision_producer / calibrate / export_onnx /
│                                 # deploy_jetson / benchmark_jetson / record_calibration
│
├── model_b/                      # Model B: Translator SLM & audio orchestrator
│   ├── __init__.py
│   ├── slm_schema.py             # payload/chatml/output contract (Stage B1)
│   ├── utterance_buffer.py       # idle-commit utterance accumulation (Stage B1)
│   ├── noise_injector.py         # deterministic sensor-noise corruption (Stage B2)
│   ├── generate_dataset.py       # synthetic train/val JSONL generator (Stage B2)
│   ├── asr_context.py            # VAD + whisper.cpp bridge, rolling 3-turn context
│   ├── orchestrator.py           # gloss → speech orchestration, LLM client, budget checks
│   ├── jetson_runner.py          # llama-server lifecycle + 8 GB headroom report
│   ├── benchmark_budget.py       # per-stage latency-budget profiler
│   ├── tts_output.py             # Piper TTS (headless PCM fallback)
│   ├── run_model_b.py            # end-to-end acceptance runner & CLI (mock | dry-run | sensors | live)
│   ├── verify_stageB1..B3, B6..B9.py, verify_live_asr.py   # frozen verification suites
│   ├── checkpoints/              # placeholder (.gitkeep) — downloaded GGUF lives in artifacts/
│   ├── data/                     # generated train.jsonl / val.jsonl / dataset_report.json (git-ignored)
│   └── artifacts/                # 🔒 protected: gguf, .sha256, gguf_manifest.json
│       ├── model_b_qwen3_1.7b_q4_k_m.gguf          (~1.1 GB, git-ignored, protected)
│       ├── model_b_qwen3_1.7b_q4_k_m.gguf.sha256   (checksum, tracked)
│       └── gguf_manifest.json                      (metadata, tracked)
│
├── model_b/train_bundle/         # Self-contained, uploadable training kit (DGX Spark / Colab)
│   ├── train.jsonl / val.jsonl   # 3,000 / 200 SFT examples — sync with sync_bundle_data.py
│   ├── schema_contract.py        # stdlib-only contract mirror (Stage B1 parity)
│   ├── train_slm.py              # QLoRA/BF16 fine-tuning CLI (--dry-run supported)
│   ├── eval_slm.py               # evaluate LoRA / GGUF / llama-server → eval_report.json
│   ├── export_gguf.py            # merge LoRA → Q4_K_M GGUF → .sha256 + manifest
│   ├── sync_bundle_data.py       # mirror/regenerate bundle datasets deterministically
│   ├── configs/colab_t4_l4.json, dgx_spark.json
│   ├── Dockerfile_DGX_Spark      # NVIDIA PyTorch 25.11 + Unsloth
│   └── requirements_colab.txt, README_TRAIN.md
│
├── scripts/
│   ├── fetch_pretrained.py       # fetch/verify YOLO11n-Pose, whisper.cpp, Piper; verify GGUF sha256
│   ├── run_all_tests.py          # discover + run all verify_*.py suites with summary table
│   └── build_docs_pdf.py         # regenerate docs/pdf/*.pdf with pdflatex (see docs/)
│
├── hardware/                     # tracked mechanical & electrical deliverables
│   ├── cad/                      # .step enclosure/mount models + .bgcode prints
│   └── bio_amplifier/            # sEMG perfboard project sheet, BOM, 3D model
│
├── docs/                         # canonical documentation (source-of-truth = code)
│   ├── architecture.md           # end-to-end system data-flow & contracts
│   ├── hardware_bio_amp.md       # TLC274CN two-stage sEMG bio-amplifier
│   ├── mechanical_cad.md         # chest rig / phone / IMU / power mounts
│   ├── jetson_deployment.md      # Orin Nano setup, TensorRT, networking, power
│   ├── README-verification-report.md  # teammate-notes vs. code discrepancies
│   └── pdf/                      # generated publication PDFs (not hand-edited)
│
└── deploy/                       # unified on-device deployment assets (placeholder .gitkeep)
```

> **Protected paths — never delete or modify:**
> `model_a/labels.json`, `model_b/artifacts/*`, `model_b/data/*`.
> `model_b/train_bundle/train.jsonl` + `val.jsonl` are kept byte-identical
> to `model_b/data/` via `sync_bundle_data.py` — Stage B3/B8 verify suites
> assert exactly this.

---

## Fresh-clone setup

Requires Python **3.13+** (the shared `.venv` was built against 3.13) and
`pip`.

```sh
# 1. Create the shared environment (one venv for Model A and Model B).
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r <requirements.txt>   # see note below
```

> **Note:** the repo intentionally tracks no root `requirements.txt`
> (`requirements.txt` is whitelisted in `.gitignore` for when you add one).
> Today the pinned dependency manifests are:
>
> - `model_b/train_bundle/requirements_colab.txt` — Colab/DGX training deps.
> - Install the runtime deps explicitly, e.g.
>   `numpy torch torchaudio onnxruntime pydantic ultralytics`,
>   plus *optional* `piper` (TTS), whisper.cpp CLI, and `llama-cpp-python`
>   / a running `llama-server` for live mode.

### 2. Fetch / verify pretrained assets

```sh
# Offline check: verifies the Model B GGUF against its .sha256 in artifacts/.
.venv/bin/python scripts/fetch_pretrained.py --verify-only

# Download the deployment weights (YOLO11n-Pose, whisper.cpp, Piper ONNX)
# into deploy/assets/ (skip files already present), then verify everything.
.venv/bin/python scripts/fetch_pretrained.py --all
```

- **Model B GGUF**: never downloaded — it is an artifact of the training
  pipeline. If missing or checksum-mismatched, the script prints exact
  recovery steps: `model_b/train_bundle/export_gguf.py --adapter … --output-dir model_b/artifacts`
  on the training host, or `scp` the 3 artifact files back into
  `model_b/artifacts/`.
- `--verify-only` exits `0` when the GGUF checksum matches; missing
  fetchable weights are reported but do not fail the check.

### 3. Run the regression suite (13 suites)

Discovers and runs **every** `verify_*.py` in the tree sequentially with a
summary table; exits non-zero on any failure.

```sh
.venv/bin/python scripts/run_all_tests.py            # all 13 suites
.venv/bin/python scripts/run_all_tests.py --list     # just list them
.venv/bin/python scripts/run_all_tests.py --timeout 3600   # per-suite timeout
```

Current baseline: **13/13 PASS** (`verify_stage6..9`, `verify_vision_udp`,
`verify_stageB1..B3`, `verify_stageB6..B9`, `verify_live_asr`).

---

## Hardware & documentation

- **Docs** start at [`docs/architecture.md`](docs/architecture.md)
  (system), [`docs/hardware_bio_amp.md`](docs/hardware_bio_amp.md)
  (bio-amplifier), [`docs/mechanical_cad.md`](docs/mechanical_cad.md)
  (enclosures/mounts), and [`docs/jetson_deployment.md`](docs/jetson_deployment.md)
  (device setup). Discrepancies between teammate notes and the code are
  tracked in [`docs/README-verification-report.md`](docs/README-verification-report.md)
  — the **code is the source of truth**.
- **Hardware deliverables** live in [`hardware/`](hardware/)
  (`hardware/cad/` `.step` models + `.bgcode` prints, `hardware/bio_amplifier/`
  perfboard sheet/BOM/3D). Raw teammate chat logs stay out of the repo
  (git-ignored `_teammate_docs/`).
- **PDF documentation** is generated, not hand-edited:
  `python scripts/build_docs_pdf.py` (requires `pdflatex`), output in
  `docs/pdf/`.

---

## Running Model B end-to-end (`model_b/run_model_b.py`)

```sh
# --mode mock (default): deterministic offline/CI run — mock translator +
# mock ASR/TTS + dry-run JetsonRunner + latency-budget summary.
# No external binaries, GPU, GGUF, or network required.
.venv/bin/python model_b/run_model_b.py

# --mode dry-run: validates the Jetson deployment lifecycle, llama-server
# command construction (-c 1024), 8 GB headroom report, and benchmark
# profiler — no 1.1 GB GGUF needed.
.venv/bin/python model_b/run_model_b.py --mode dry-run

# --mode sensors: end-to-end 30 Hz live sensor loop (vision [0:84] fused
# with loopback UDP IMU/sEMG [84:104] through spotter -> accumulator ->
# orchestrator -> TTS), plus a webcam-only fallback pass. Fully simulated —
# no camera, weights, GGUF, or hardware required.
.venv/bin/python model_b/run_model_b.py --mode sensors
.venv/bin/python model_b/run_model_b.py --mode sensors --sensor-frames 480 \
    --sensor-glosses HELLO WATER THANK-YOU

# --mode live: talk to a running llama-server endpoint (default origin
# http://127.0.0.1:8080), optionally cross-check artifact SHA-256s, then run
# sample (or interactive) turns and print a structured JSON summary.
.venv/bin/python model_b/run_model_b.py --mode live \
    --url http://127.0.0.1:8080 --verify-sha256 --glosses HELLO WATER
.venv/bin/python model_b/run_model_b.py --mode live --interactive \
    --json-report /tmp/live_report.json
```

Useful flags: `--samples N` (latency-benchmark samples, default 25),
`--json-report PATH` (write the machine-readable JSON summary),
`--verify-sha256` (GGUF manifest/.sha256/file hash cross-check).

---

## Running the live pipeline (`live_pipeline.py`)

```sh
# Headless smoke / contract checks — no camera, weights, or temp files.
.venv/bin/python live_pipeline.py --smoke

# Simulated end-to-end loop (scripted vision/spotter + real localhost UDP).
.venv/bin/python live_pipeline.py --sim --frames 240

# Real loop on the device (Jetson Orin Nano defaults shown):
.venv/bin/python live_pipeline.py --live --camera 0 \
    --pose-model deploy/assets/yolo11n-pose.pt \
    --spotter-onnx model_a/model_a.onnx \
    --labels model_a/labels.json \
    --url http://127.0.0.1:8080 \
    --piper-cmd piper --piper-model deploy/assets/en_US-lessac-medium.onnx

# Webcam-only fallback (no wrist boards): disable the UDP receiver entirely.
.venv/bin/python live_pipeline.py --live --camera 0 \
    --pose-model deploy/assets/yolo11n-pose.pt --no-udp
```

> **Model choice for sign spotting (applied ruling):** the sign/hand
> pipeline needs the **21-keypoint hand-pose model** (`chrismuntean/
> YOLO11n-pose-hands` → `hand_pose21_fp16.engine`, `run_ipwebcam_trt.py`'s
> default `--engine`). `deploy/assets/yolo11n-pose.pt` in the examples
> above is the COCO **17-keypoint full-body** model for the desktop demo
> path only — feeding it into the 21-kp hand feature pipeline saturates
> IDLE and spams `W` (see `docs/jetson_deployment.md` §3 and
> `docs/README-verification-report.md`).

Key flags: `--camera` (index, video file, or gstreamer pipeline string),
`--pose-model` (YOLO11n-Pose `.pt` / `.onnx` / `.engine`), `--spotter-onnx`
(SpotterBiGRU ONNX graph), `--labels`, `--left-port`/`--right-port`/`--udp-host`
(UDP wrist telemetry), `--no-udp` (webcam-only fallback), `--url`
(`llama-server` origin, default headless mock client), `--piper-cmd` +
`--piper-model` (real TTS), `--frames` / `--max-seconds` / `--glosses`
(simulated loop), `--conf-thres` / `--device` / `--imgsz` (pose backend),
`--log-level`.

---

## Conventions

1. **`model_a/` is frozen/read-only.** Do not move, rename, or edit anything
   inside it; relative imports and the Stage 1–9 verification scripts must
   keep working.
2. **One vocabulary, one source of truth.** Model B reads the gloss map
   directly from `model_a/labels.json` by reference (`model_b.load_labels()`)
   — no copies.
3. **One environment.** All Python work reuses the shared `.venv/`, never
   create a second virtual environment.
4. **`train_bundle/` is self-contained.** Zip it and upload to Colab/DGX;
   never import paths back into the repo from inside it. Keep bundle datasets
   in sync with `python model_b/train_bundle/sync_bundle_data.py --force`.
5. **Raw teammate chats stay in `_teammate_docs/`** (git-ignored). Only
   clean, verified deliverables and documentation belong in `hardware/`,
   `docs/`, and this README.
