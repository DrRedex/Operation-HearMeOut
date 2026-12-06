# Architecture — Operation: HearMeOut

This document describes the end-to-end architecture of the wearable
sign-to-speech assistive system. It is the canonical technical reference
for how the software (`live_pipeline.py`, `run_ipwebcam_trt.py`,
`model_a/`, `model_b/`) and the hardware (wearable, bio-amplifier, IMU
boards, phone) fit together.

> Source-of-truth note: every value below was cross-checked against the
> tracked code. Where teammate notes conflict with the code, the code
> wins and the conflict is listed in
> [docs/README-verification-report.md](README-verification-report.md).

---

## 1. System overview

A 30 Hz real-time loop on a **NVIDIA Jetson Orin Nano 8 GB** fuses three
sensor streams and drives a small language model to speech:

1. **Vision (Model A input `[0:84]`)** — a chest/phone camera captures
   both hands; a 21-keypoint hand-pose detector (`YOLO11n-Pose`
   hand variant, COCO-free) produces per-hand landmarks that are
   wrist-centered and hand-scale-normalized into 84 pose features
   (`[0:42]` left hand, `[42:84]` right hand).
2. **Wrist IMU/sEMG telemetry (`[84:104]`)** — two wrist microcontrollers
   (XIAO ESP32-S3 + LSM6DS3, Nano ESP32 + BNO055) stream IMU
   (`[84:96]`, 6-DOF per wrist) and sEMG RMS envelopes (`[96:104]`,
   8 channels, currently 1–2 active) over Wi-Fi UDP to ports **5001
   (left) / 5002 (right)**.
3. **Model A — Sign Spotter** (`SignSpotterBiGRU`, ≈ 376 K params,
   `(30, 104)` float32 windows at 30 Hz, 67 classes) converts the fused
   stream into debounced gloss events.
4. **Model B — Translator SLM** (`Qwen3-1.7B` Q4_K_M GGUF via
   `llama-server`, port 8080) turns the buffered gloss sequence + rolling
   3-turn dialogue context into ≤ 25-word plain-English speech requests.
5. **Speech I/O** — Piper TTS synthesizes the reply; whisper.cpp +
   silero-vad transcribes the conversation partner for context. In the
   phone-deployment flow, audio is carried bidirectionally over **IP
   Webcam** (`/audio.wav` in, `/audio/upload` out).

The loop runs at **30 FPS** with a **33 ms per-frame budget** for Model A
and the sensor chain; Model B's LLM round-trip is an utterance-level
(≈ 300–500 ms) operation, not a per-frame one.

---

## 2. Feature layout (the `104`-vector contract)

The per-frame feature vector is the invariant that every subsystem
preserves (`model_a/features.py`):

| Slice     | Width | Contents                                                    |
|-----------|-------|-------------------------------------------------------------|
| `[0:42]`  | 42    | Left hand: 21 keypoints × (x, y), wrist-centered, scale-norm |
| `[42:84]` | 42    | Right hand: same normalization                              |
| `[84:90]` | 6     | Left wrist IMU: `ax, ay, az, gx, gy, gz`                    |
| `[90:96]` | 6     | Right wrist IMU: `ax, ay, az, gx, gy, gz`                   |
| `[96:104]`| 8     | Forearm sEMG RMS envelopes (zero-filled when absent)         |

- `FRAME_FEATURES = 84 + 12 + 8 = 104` (`model_a/features.py`).
- Windows are `(30, 104)` float32; `WINDOW_SIZE = 30`.
- **Webcam-only fallback:** with no wrist boards attached (or stale
  telemetry older than `max_age_s = 0.1` s), `[84:104]` is zero-filled
  and the loop continues at 30 Hz.

---

## 3. Dataflow

```mermaid
flowchart LR
    subgraph sensors[Sensors / Wearable]
        CAM[Phone / USB camera<br/>IP Webcam :8081] --> POSEPROD[21-kp hand pose<br/>TensorRT FP16 / YOLO]
        LEFT[XIAO ESP32-S3 + LSM6DS3<br/>wrist L] -->|"UDP 5001<br/>50-100 Hz csv/pkt"| UDP
        RIGHT[Nano ESP32 + BNO055<br/>wrist R] -->|"UDP 5002"| UDP
        EMG[TLC274CN bio-amp<br/>ESP32-S3 ADC1] --> LEFT
    end

    subgraph jetson[Jetson Orin Nano 8 GB, 25 W headless]
        UDP[UdpReceiver<br/>ring buffers 2 s] --> F104[assemble_104_frame<br/>(104,) float32]
        POSEPROD --> F104
        F104 --> A[Model A SignSpotterBiGRU<br/>(30,104)-win, 67 cls<br/>debounce: streak/cooldown/rearm]
        A --> ACC[UtteranceAccumulator<br/>SPELL: coalescing, 21-IDLE commit]
        ACC --> ORCH[SpeechOrchestrator]
        ORCH --> B[Model B Qwen3-1.7B Q4_K_M<br/>llama-server :8080, -c 1024]
        B --> TTS[Piper TTS 22.05 kHz]
        PHONEMIC[IP Webcam /audio.wav] --> VAD[VAD + whisper.cpp<br/>3-turn context]
        VAD --> ORCH
    end

    TTS -->|"resample 44.1k PCM<br/>POST /audio/upload"| PHONE[Phone speaker]
    PHONE -. "two-way audio" .-> PHONEMIC
```

Sequence per frame (`live_pipeline.py` / `run_ipwebcam_trt.py`):

1. `VisionProducer.produce_once()` — latest camera frame → hand detections
   → `build_pose84()`.
2. `UdpReceiver.get_latest_vector(target_ts)` — nearest-timestamped
   wrist vector within `max_age_s`; zero-fill otherwise.
3. `assemble_104_frame(pose84, sensor_vec20)` → finite `(104,)` float32.
4. `LiveSpotter.process_frame()` — window inference + 4-stage debounce.
5. `UtteranceAccumulator.step()` — buffer + SPELL-coalesce + commit
   (0.70 s IDLE → 21 frames @ 30 Hz, or 8-gesture cap).
6. `SpeechOrchestrator` → `LlamaServerClient` → Piper → audio out.

---

## 4. Software stack

### 4.1 Model A — Sign Spotter (`model_a/`)

| Item | Value |
|------|-------|
| Architecture | 2-layer BiGRU + GELU/Linear head (`model_a/model.py`) |
| Parameters | ≈ 375–376 K (budget `PARAM_BUDGET = 500_000`) |
| Input | `(B, 30, 104)` float32 |
| Output | `(B, 67)` logits |
| Vocabulary | `IDLE`=0, 40 core signs (1–40), `A`–`Z` (41–66) — `labels.json` |
| ONNX | `model_a/model_a.onnx` (git-ignored); TRT FP16 `model_a_fp16.engine` |
| Debounce | `conf_threshold 0.75`, `min_streak 4`, `cooldown_frames 15`, letter `7`, rearm `0.45` |

> Note: `run_ipwebcam_trt.py` CLI defaults are looser for live use
> (`--spotter-conf 0.40`, `--min-streak 2`, `--cooldown-frames 10`) —
> see the verification report, §conflicts.

### 4.2 Model B — Translator SLM (`model_b/`)

| Item | Value |
|------|-------|
| Base model | `Qwen/Qwen3-1.7B`, QLoRA-tuned, exported `Q4_K_M` GGUF |
| Artifact | `model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf` (~1.1 GB) |
| Serving | `llama-server -c 1024 -ngl 99 --port 8080` + **version-aware** load flag: `--load-mode none` on modern llama.cpp (≥ b10242 / PR #20834), legacy `--no-mmap` otherwise; `model_b/orchestrator.py` probes `llama-server --help` (`load_mode` pin optional) |
| Output contract | ≤ 25 words, plain prose, no think tags / JSON / markdown |
| Context | rolling 3 turns (`MAX_CONTEXT_TURNS = 3`, ≤ 240 chars/turn) |
| Failure handling | `fallback_on_invalid` → canned gloss phrases |

### 4.3 Vision (hand pose)

- `model_a/vision_producer.py` — `FrameCapture`, `UltralyticsPoseDetector`
  (`.pt/.onnx/.engine`), `OnnxPoseDetector` fallback, `InjectedHandDetector`
  for tests.
- **21-keypoint hand model required.** The first deployed COCO 17-keypoint
  `yolo11n-pose_fp16.engine` saturated IDLE and emitted `W` spam; the
  migration to `chrismuntean/YOLO11n-pose-hands` (`hand_pose21_fp16.engine`,
  `(1,3,320,320)` → `(1,68,2100)`, ~2.35–2.45 ms GPU/host) fixed it.
- The 21-kp ordering contract (wrist at index 0, MediaPipe landmark order,
  kpt_shape `(21,3)`) is verified end-to-end against the code
  (`pred[5:68].reshape(21,3)` → `[0:42]`/`[42:84]`). The HF repo is gated
  (HTTP 401), so the engine is exported on-device — confirm the deployed
  engine's provenance (chrismuntean `best.pt` export vs. a custom/
  MediaPipe-labeled export); see the verification report §1.
- `run_ipwebcam_trt.py` uses a `ctypes`/`libcudart` TensorRT path (no
  `torch.cuda` required) and NMS for ≤ 2 hands.

### 4.4 UDP telemetry (`model_a/udp_receiver.py`)

| Constant | Value |
|----------|-------|
| `DEFAULT_LEFT_PORT` | 5001 |
| `DEFAULT_RIGHT_PORT` | 5002 |
| `DEFAULT_HOST` | `0.0.0.0` |
| `DEFAULT_RETENTION_S` | 2.0 |
| `DEFAULT_MAX_AGE_S` | 0.1 |
| `DEFAULT_MAX_HZ` | 200 |
| `PACKET_MAGIC` | `IMU1` (binary) |

Formats accepted: CSV
`timestamp_ms,ax,ay,az,gx,gy,gz[,emg0..emg7]` and packed binary
`magic|flags|reserved|ts_f32|imu 6×f32|[emg 8×f32]`. Time is aligned to
`time.monotonic()` in `run_ipwebcam_trt.py`'s relay
(`5001→15001`, `5002→15002` → `UdpReceiver(15001, 15002)`).

### 4.5 ASR + TTS

- `model_b/asr_context.py` — VAD (512-sample chunks @ 16 kHz, silero or
  RMS energy fallback; pre-roll 250 ms, hangover 300 ms, min speech
  250 ms, max segment 30 s) → whisper.cpp (`whisper-cli` or HTTP
  `/inference`; model standardized as `deploy/assets/ggml-tiny.en.bin`,
  `--whisper-model`) → 3-turn context.
- `model_b/tts_output.py` — Piper CPU (`PIPER_SAMPLE_RATE = 22050`),
  `SLMOutput`-validated text only; deterministic mock tone for CI.
- `run_ipwebcam_trt.py` phone loop — mic `/audio.wav` (44.1 kHz mono
  s16le → 16 kHz) in; TTS out via `POST /audio/upload` (44.1 kHz PCM)
  with `/audioin.wav` fallback, echo-gated (mic paused during playback).

---

## 5. Hardware interfaces (summary)

| Interface | Spec | Owner |
|-----------|------|-------|
| Electrodes → bio-amp | Ag/AgCl or conductive-gel pads, 2 sensing + 1 REF, 10–20 mm spacing | `hardware/bio_amplifier/` |
| Bio-amp → ESP32-S3 | TLC274CN two-stage ≈ 462× (21× × 22×), 0–3.8 V → divider 0–2.44 V, ADC1 GPIO 1–10, ≥ 1 kHz sample | `hardware/bio_amplifier/` |
| ESP32-S3 → Jetson | 5 V (VBUS), 50–100 Hz UDP to `10.42.0.1:5001|5002` | `model_a/udp_receiver.py` |
| IMU wiring | LSM6DS3 I²C `0x6A`, BNO055 I²C `0x28` (or UART); XIAO SDA=D4/GPIO5, SCL=D5/GPIO6 | docs/jetson_deployment.md |
| Camera | USB/CSI on laptop, IP Webcam on phone (`127.0.0.1:8081/video`) | `run_ipwebcam_trt.py` |
| Power (Jetson) | 9–20 V DC barrel (5.5×2.5 mm center+) via USB-C PD trigger @ 15 V/45 W | docs/jetson_deployment.md |

See [docs/hardware_bio_amp.md](hardware_bio_amp.md),
[docs/mechanical_cad.md](mechanical_cad.md), and
[docs/jetson_deployment.md](jetson_deployment.md) for details.

---

## 6. RAM budget (Jetson Orin Nano 8 GB, headless, 25 W)

| Component | Typical footprint |
|-----------|-------------------|
| Headless OS (`multi-user.target`) | 0.8–1.0 GB |
| Hand pose TensorRT FP16 | 0.4–0.5 GB |
| whisper.cpp tiny/base Q5/Q8 + VAD | 0.3–0.5 GB |
| Model A ONNX (CPU EP) | ~0.15 GB |
| Qwen3-1.7B Q4_K_M (`llama-server`) | 1.7–2.0 GB |
| Piper TTS | 0.25–0.3 GB |
| Glue / ring buffers | 0.2–0.3 GB |
| **Total** | **~3.8–4.7 GB** (< 5.5 GB budget) |

See [docs/jetson_deployment.md](jetson_deployment.md) for tuning
commands (`nvpmodel -m 1`, `jetson_clocks`, 8 GB swap, and the
version-aware LLM load flag: `--load-mode none` on modern llama.cpp,
legacy `--no-mmap` otherwise).

---

## 7. Verification matrix

13 suites, discovered and run by `scripts/run_all_tests.py`:

- Model A: `verify_stage6..9.py`, `verify_vision_udp.py`
- Model B: `verify_stageB1..B3.py`, `verify_stageB6..B9.py`,
  `verify_live_asr.py`

On the Jetson (CPU-only torch/onnxruntime), the baseline measured
`verify_stage8` ≈ 873 FPS and `benchmark_jetson` ≈ 1.15–1.72 ms/frame —
well inside the 33 ms budget.
