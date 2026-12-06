# Jetson Orin Nano Deployment

Canonical on-device deployment page for the edge AI pipeline. Everything
here was cross-checked against the teammate deployment logs
(`flashing_jetson`, `Jetson phone connection`, `Jetson Deployment
Audit`, `Jetson Hand Pose Migration`) and the tracked code
(`run_ipwebcam_trt.py`, `model_b/`, `scripts/fetch_pretrained.py`).
Where the logs conflict with the code, the difference is flagged in
[docs/README-verification-report.md](README-verification-report.md).

---

## 1. Platform baseline (device facts)

| Item | Value (verified in logs) |
|------|--------------------------|
| Board | NVIDIA Jetson Orin Nano 8 GB (developer kit) |
| OS image | JetPack 6.2 → L4T **R36.4.3**, Linux 5.15.148-tegra |
| GPU | Ampere, compute capability **sm_87** |
| Power mode | **25 W** (`nvpmodel -m 1` + `jetson_clocks`) |
| Python/ML stack | CPU-only torch 2.4.1 (no `torch.cuda`); GPU via TensorRT 10.3 + `ctypes`/`libcudart` path |
| Default boot | `multi-user.target` (headless) |
| RAM baseline | ~7.4 GiB total; **> 6.8 GiB available** idle after tuning |
| Swap | 3.7 GiB zram (default) + **8 GiB NVMe swapfile** (recommended, see §5) |
| Hotspot | NetworkManager shared-mode AP, static IP **10.42.0.1/24**, SSID `JetsonNet` (see §4) |

---

## 2. Quick-start (what works today)

```sh
# 1. (once) Power + network lock, tuned build environment — see §5.
# 2. Fetch deployment weights into deploy/assets/ (YOLO pose, whisper, Piper).
.venv/bin/python scripts/fetch_pretrained.py --all
#    whisper model standardized as deploy/assets/ggml-tiny.en.bin

# 3. Live pipeline (webcam-only fallback first, no wrist boards):
.venv/bin/python run_ipwebcam_trt.py \
    --camera-url http://127.0.0.1:8081/video \
    --engine deploy/assets/hand_pose21_fp16.engine \
    --spotter-onnx model_a/model_a.onnx --labels model_a/labels.json \
    --whisper-bin ~/whisper.cpp/build/bin/whisper-cli \
    --whisper-model deploy/assets/ggml-tiny.en.bin \
    --llm-url http://127.0.0.1:8080 \
    --piper-cmd piper --piper-model deploy/assets/en_US-lessac-medium.onnx \
    --max-seconds 120
```

> **Model A on Jetson:** `verify_stage8` measured ≈ 873 FPS and
> `benchmark_jetson` ≈ 1.15–1.72 ms/frame on-device (CPU
> onnxruntime) — comfortably inside the 33 ms frame budget.

---

## 3. Vision: TensorRT hand-pose export & engine

`run_ipwebcam_trt.py` requires a **21-keypoint hand-pose TensorRT FP16
engine** named `deploy/assets/hand_pose21_fp16.engine`
(`--engine` default). Production path:

1. Export the hand model checkpoint to ONNX (fixed `imgsz` 320 or 640):
   ```sh
   # chrismuntean/YOLO11n-pose-hands best.pt -> hand_pose21.onnx
   # (kpt_shape (21,3), MediaPipe landmark order, wrist at index 0)
   python - <<'EOF'
   from ultralytics import YOLO
   m = YOLO("/tmp/hand_pose_src/hand_pose21.pt")
   m.export(format="onnx", imgsz=320, simplify=True, opset=17)
   EOF
   mv -f /tmp/hand_pose_src/hand_pose21.onnx deploy/assets/hand_pose21.onnx
   ```
2. Build the FP16 TensorRT engine (JetPack 10.3 TensorRT):
   ```sh
   trtexec --onnx=deploy/assets/hand_pose21.onnx \
     --saveEngine=deploy/assets/hand_pose21_fp16.engine \
     --fp16 --maxShapes=input:1x3x320x320
   ```
3. Verify latency — measured on device (100-run averages):
   `input (1,3,320,320) → output (1,68,2100)`,
   **GPU ≈ 2.35 ms, host ≈ 2.45 ms** (enqueue ≈ 1.91 ms).

The runtime path is pure `ctypes`/`libcudart` + TensorRT — no
`torch.cuda` anywhere (torch is CPU-only on device). NMS keeps ≤ 2 hands
(left/right) and orders landmarks with **wrist at index 0** for
`features.normalize_hand_keypoints`.

> **Do NOT use the COCO 17-keypoint engine for sign spotting.** The first
> deployed `yolo11n-pose_fp16.engine` (17-kp, full body) broke Model A's
> 21-keypoint wrist-origin normalization: IDLE confidence saturated at
> ~0.9996 and the debouncer spammed `W`. The fix was exactly the 21-kp
> hand model above.
>
> **Model choice (applied ruling #1):** the 21-kp hand checkpoint is the
> correct runtime model for `run_ipwebcam_trt.py` and the hand pipeline.
> `scripts/fetch_pretrained.py` still ships `yolo11n-pose.pt` (COCO
> 17-kp full-body) — that artifact serves the *desktop* `live_pipeline.py`
> demo path only, and is **not** the hand/sign model.
>
> **Ordering & provenance caveat:** the 21-kp ordering contract (wrist at
> index 0, MediaPipe landmark order, kpt_shape `(21,3)`) is verified
> end-to-end against the code (`pred[5:68].reshape(21,3)`, `[0:42]`/
> `[42:84]` normalization). Confirm the deployed `hand_pose21_fp16.engine`
> came from the `chrismuntean/YOLO11n-pose-hands` checkpoint rather than a
> custom/MediaPipe-labeled export — the HF repo is gated (HTTP 401), so
> the .pt source is not auto-fetched and the engine is built on-device
> with the export steps above.

---

## 4. Networking: hotspot, UDP telemetry, IP Webcam

### 4.1 Jetson as 2.4 GHz Wi-Fi AP (wrist boards + phone)

NetworkManager shared mode gives the Jetson static **10.42.0.1/24** and
a DHCP server — no manual IP configuration on clients:

```sh
sudo nmcli connection add type wifi ifname wlP1p1s0 con-name jetson-ap \
    autoconnect yes ssid JetsonNet
sudo nmcli connection modify jetson-ap 802-11-wireless.mode ap \
    802-11-wireless.band bg ipv4.method shared
sudo nmcli connection modify jetson-ap wifi-sec.key-mgmt wpa-psk \
    wifi-sec.psk "YourPassword123"
sudo nmcli connection up jetson-ap
# verify: inet 10.42.0.1/24 on wlP1p1s0
```

**Lock 2.4 GHz (band `bg`)** — 5 GHz AP mode is unreliable on the Orin
Nano wlP1p1s0 and some clients cannot see it. ESP32 boards and the phone
all join `JetsonNet` and reach the Jetson at `10.42.0.1`.

> **Historical note:** early notes referenced `192.168.4.1`; the actual
> production subnet is **10.42.0.x**. Sensor firmware and any
> hard-coded client URL must point at `10.42.0.1`.

### 4.2 UDP telemetry contract

| Port (wire) | Port (repo `UdpReceiver`) | Stream |
|-------------|---------------------------|--------|
| 5001 | 15001 (relayed) | Left wrist IMU/sEMG (`IMU1`) |
| 5002 | 15002 (relayed) | Right wrist IMU/sEMG |

`run_ipwebcam_trt.py` spawns two relay threads (`5001→15001`,
`5002→15002`) and `UdpReceiver(left_port=15001, right_port=15002,
max_age_s=0.1)`. Boards stream CSV or packed-binary `IMU1` packets at
50–100 Hz; telemetry older than 100 ms is zero-filled (webcam-only
fallback). See [docs/architecture.md](architecture.md) §4.4.

> **Legacy ports (applied ruling #2):** 5005/5006 were early-draft ports
> used by the first board firmwares. The active contract is **5001/5002**;
> update the firmware to those ports. Boards still on 5005/5006 can be
> accommodated without firmware changes via
> `run_ipwebcam_trt.py --left-port 5005 --right-port 5006` (or
> `live_pipeline.py --left-port/--right-port`), but the firmware source
> should be aligned (see the verification report).

### 4.3 IP Webcam (phone loop)

IP Webcam on the S21 listens on **8080**; the repo URLs use
**127.0.0.1:8081** — the phone is reached through an ADB forward
(`8081→8080`) or SSH tunnel:

```sh
adb forward tcp:8081 tcp:8080          # from PC; or ssh -L 8081:127.0.0.1:8080
ffmpeg -i http://127.0.0.1:8081/video -f null -   # sanity check (~1–5 Mbps @ 720p)
```

Two-way audio loop (implemented in `run_ipwebcam_trt.py`):
- **In:** mic stream pulled from `/audio.wav` (44.1 kHz mono s16le),
  resampled to 16 kHz, VAD + whisper.cpp ASR (model standardized as
  `deploy/assets/ggml-tiny.en.bin`, passed via `--whisper-model`;
  `whisper-cli` built sm_87 CUDA at `~/whisper.cpp/build/bin/whisper-cli`).
- **Out:** Piper synthesis (22 050 Hz) resampled to 44.1 kHz PCM and
  `POST /audio/upload` (fallback `/audioin.wav`) so it plays on the
  phone's earpiece/speaker. Echo gating: while TTS plays, the mic is
  paused to avoid looping the assistant's own voice.

---

## 5. Power, performance & stability lock

### 5.1 Power (rig config)

- **AC bench:** 9–20 V DC barrel (5.5×2.5 mm, center+) — dev-kit
  supply or USB-C PD trigger @ 15 V.
- **Wearable:** Sandberg Travel Powerbank 20 000 / **PD65W (420-95)** →
  USB-C to barrel adapter. Outputs 12 V/3 A (36 W), 15 V/3 A (45 W);
  20 V/3.25 A available. ~77 Wh × ~85 % conversion ≈ **65 Wh usable**.
- **Runtime estimate (25 W mode):** ≈ 1.5–2 h continuous; expect more in
  real use (25 W is the SoC TDP, idle duty is lower).
- **Caveats (from tests):** the Sandberg has **no pass-through
  charging**; plugging a second device into USB-A while it powers the
  Jetson rebalances the 65 W load (brief current dip) — avoid USB-A
  loads while running. The Jetson's power negotiation *briefly* spikes
  near 20 V; the PD trigger handles it, but don't stack another
  high-draw PD device on the same pack.

### 5.2 Performance lock (run once per boot — or service)

```sh
sudo nvpmodel -m 1          # 25 W mode (MAXN is 15 W on Orin Nano unless unlocked)
sudo jetson_clocks          # lock max clocks for stable latency
sudo systemctl set-default multi-user.target   # headless boot
```

### 5.3 Swap (LLM + TRT builds)

Default zram is ~3.7 GiB total; the audit recommends adding an 8 GiB
NVMe swapfile so heavy quantized-LLM serving + TensorRT exports do not
OOM:

```sh
sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 5.4 CUDA builds (llama.cpp / whisper.cpp)

Both are compiled for **sm_87 with CUDA offload**:

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j $(nproc)
```

`llama-server` runs Qwen3-1.7B Q4_K_M:

```sh
# Modern llama.cpp (≥ b10242, PR #20834): --load-mode replaces --no-mmap.
llama-server -m model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf \
    -c 1024 -ngl 99 --load-mode none --port 8080
# Legacy llama.cpp builds (only know --no-mmap):
#   llama-server -m ... -c 1024 -ngl 99 --no-mmap --port 8080
```

> **Resolved — version-aware load flag (applied ruling #4).** The two
> flags in the teammate notes are both correct; which one works depends on
> the llama.cpp build. Modern builds (≥ b10242 / PR #20834) advertise
> `-lm, --load-mode MODE` — the device's build does, and the audit log
> shows the working invocation was `-c 1024 -ngl 99 --load-mode none`
> (“healthy at 127.0.0.1:8080”). Older builds reject `--load-mode` and
> use `--no-mmap`. The tracked `model_b/orchestrator.py` now handles both:
> `build_llama_server_command` keeps the deterministic legacy `--no-mmap`
> default, while `auto_memory_flags()` / `JetsonDeploymentConfig.auto_command()`
> probe `llama-server --help` once and emit `--load-mode none` on modern
> builds, falling back to `--no-mmap`. Pin a specific llama.cpp build by
> setting `load_mode="none"` in `JetsonDeploymentConfig`. Either way, the
> VM-buffering avoidance (no mmap, no unified-memory double-buffering)
> is preserved.

### 5.5 Measured numbers (device, 25 W)

| Metric | Value |
|--------|-------|
| Hand-pose TRT FP16 | GPU 2.35 ms / host 2.45 ms per frame |
| Model A onnxruntime (CPU) | 1.15–1.72 ms/frame; verify_stage8 ≈ 873 FPS |
| llama-server Q4_K_M decode | **40.7–42.2 tok/s** (13→ ~43.7 tok/s with `--load-mode none`), prompt eval ≈ 277 tok/s |
| Reply latency (15–20 tokens) | ≈ 0.4–0.5 s decode + Piper startup |
| Idle RAM after lock | ≈ 6.2–6.8 GiB available |

---

## 6. RAM budget

| Component | Footprint |
|-----------|-----------|
| Headless OS (`multi-user.target`) | 0.8–1.0 GB |
| Hand-pose TRT FP16 engine | 0.4–0.5 GB |
| whisper.cpp tiny/base + VAD | 0.3–0.5 GB |
| Model A ONNX (CPU EP) | ~0.15 GB |
| Qwen3-1.7B Q4_K_M (`llama-server`) | 1.7–2.0 GB |
| Piper TTS | 0.25–0.3 GB |
| Glue / ring buffers | 0.2–0.3 GB |
| **Total** | **~3.8–4.7 GB** (< 5.5 GB budget) |

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| IDLE ~0.9996, `W` spam | 17-kp COCO engine in use — swap to `hand_pose21_fp16.engine` (§3) |
| Port 8080 busy on Jetson | ADB cannot bind (SSH tunnel / llama-server holds it) → forward `8081→8080` (e.g. `adb forward tcp:8081 tcp:8080`) |
| v4l2loopback `modprobe: FATAL` | Module not in stock 5.15.148-tegra — `sudo apt install -y v4l2loopback-dkms v4l2loopback-utils`, then `sudo modprobe v4l2loopback` |
| `--no-mmap` rejected by llama-server | Old llama.cpp build — run `--load-mode none`; the orchestrator auto-probes and picks the right flag (§5.4), or pin `load_mode="none"` in `JetsonDeploymentConfig` |
| No wrist telemetry | Boards on wrong subnet? (must be 10.42.0.x); ports 5001/5002 (not 5000/5005); telemetry > 100 ms old is zero-filled by design |
| LLM OOM during export/serve | Add 8 GiB swapfile (§5.3); keep `-c 1024`, never MAXN+unlocked clocks without swap |
| Phone stream stutters | Confirm 2.4 GHz band (`band bg`), ~1–5 Mbps @ 720p is typical; check `iftop -i wlP1p1s0 -f "port 8080"` |
| TTS not audible on phone | Try `/audioin.wav` fallback; verify `POST /audio/upload` returns 200 and playback isn't echo-gated |

---

## 8. What is *not* yet verified on device

- Word-level WER of whisper.cpp in a live signer conversation (logs show
  transcripts but no formal metric).
- Full battery → TTS endurance run end-to-end (runtime estimate only).
- Multi-channel sEMG (only 1 channel/arm built; see
  [docs/hardware_bio_amp.md](hardware_bio_amp.md) §4).
