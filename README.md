# Operation: HearMeOut — Sign in. Understand. Speak out. All on the edge.

A wearable **sign → speech** assistant that runs **100 % on-device** — no cloud, no API keys, no internet needed. Built for a physical hackathon's **Edge AI track**, it fuses **camera vision + physical wrist sensors + a tiny on-device language model** into one real-time loop: *you sign → it understands → it speaks for you (and listens back).*

**Quick links:** [Architecture](docs/architecture.md) · [Jetson Deployment](docs/jetson_deployment.md) · [Hardware / CAD](hardware/cad/) · [sEMG Bio-Amp](docs/hardware_bio_amp.md) · [System PDF](docs/pdf/hearmeout.pdf) · [Demo Video](https://youtu.be/zqb7hFVvBCM) · [Repo](https://github.com/DrRedex/Operation-HearMeOut)

## Highlights

- **Real-time, on-device inference** — Jetson Orin Nano 8 GB, 30 Hz sensor-fusion loop with a 33 ms/frame budget. The spotter itself measures ~1.2–1.7 ms/frame on-device (CPU ONNX Runtime, per [`docs/jetson_deployment.md`](docs/jetson_deployment.md) §2).
- **Physical sensors + vision fusion** — 21-keypoint hand pose `[0:84]` + dual-wrist IMU/sEMG telemetry `[84:104]` fused into a single 104-dim feature vector, timestamp-aligned per frame.
- **Bidirectional voice loop** — partner speech → whisper.cpp ASR → SLM context → Piper TTS answer. Conversation flows **both ways**, fully offline.
- **Tiny SLM, big sentences** — a ~1.1 GB `Qwen3-1.7B` Q4_K_M GGUF (llama.cpp, port 8080) turns gloss bursts into natural English, ≤ 25 words per utterance.
- **Open & reproducible** — checksummed model artifacts, one-command asset fetching, and **13/13 passing verification suites** (`scripts/run_all_tests.py`).

## Overview

**HearMeOut is a wearable system that turns signs into spoken English — and understands the answer.** A camera (phone or USB) watches both hands while wrist microcontrollers stream IMU + sEMG readings over UDP. `live_pipeline.py` fuses vision + wrist data into one 104-dim vector, a tiny `SignSpotterBiGRU` (376 K params, 67 gloss classes: `IDLE` + 40 signs + `A`–`Z`) turns the stream into debounced *glosses* (whole-word latch + letter cooldown for spell-outs), and a small on-device LLM converts each utterance into a natural spoken reply via Piper TTS. When no wrist boards are attached, the sensor block is zero-filled and the loop keeps running (webcam-only fallback).

The loop is built like real edge firmware: timestamp alignment, debounce, utterance commit after 21 idle frames, `SPELL:` coalescing, llama-server 8 GB headroom checks, and a headless PCM TTS fallback — so the same deterministic behavior holds on-device, not just in a notebook.

### Who Made This

Built by a **three-person hackathon team** that splits the work the way the system itself splits the signal — hardware, firmware, and the ML edge:

- **Mohamed Faiz Padinjara Valappil** — AI/ML pipeline & edge deployment, plus bio-amp electronics design. From the sign-spotter and on-device SLM to the Jetson bring-up (`live_pipeline.py` → `run_ipwebcam_trt.py`) — and the two-stage sEMG bio-amplifier that captures the muscle signal in the first place.
- **Maxwell Kendall** — bio-amp electronics design & perfboard assembly. The TLC274CN two-stage differential amplifier in `hardware/bio_amplifier/` — designed, assembled, and shipped with a BOM, build sheet, and 3D model.
- **Lyubomir Sbirkov** — electronics assembly, sensors, and I/O firmware & software. The wrist boards (ESP32-S3 + LSM6DS3, Nano ESP32 + BNO055) and the UDP telemetry that carry IMU + sEMG into the fusion loop — the system's physical voice.

No big lab and no large team — three people wired the boards, tuned the models, and ran the demos, which is why sign → speech ships as one integrated loop. The project is public on [GitHub](https://github.com/DrRedex/Operation-HearMeOut), every doc is cross-checked against the code, conflicts are tracked openly in [`docs/README-verification-report.md`](docs/README-verification-report.md), and raw teammate chats stay out of the repo by design.

### Where It Fits (Edge AI & Ecosystem)

Cloud translation is a non-starter in a noisy hall with no signal: every round-trip adds latency, needs connectivity, and ships your signing data somewhere else. Pure-camera pipelines miss the *physical* story — wrist IMU and forearm sEMG capture signing dynamics cameras can't see — and pure-wearable rigs lose multimodal context. HearMeOut sits in the middle: **all detection, fusion, LLM, ASR, and TTS on one 8 GB Jetson**, real hardware in the loop (camera, ESP32 wrist boards, bio-amp, phone audio), ~33 ms per-frame fusion, and utterance-level LLM replies (~300–500 ms). That's the Edge AI sweet spot: low latency, offline-first, privacy-preserving, and easy to demonstrate live.

### Quick Answers

- **Does this solve my problem?** Need real-time sign/gesture → spoken output with a physical-sensor story and zero cloud dependency (assistive comms, hackathon demo, edge research)? Yes — this is exactly it.
- **Can I use this code?** Yes. Python 3.13+, deps install in minutes, and there's a fully offline `mock` mode plus headless simulator modes, so you can run and test it **without any hardware**.
- **Who made this?** A three-person team — see [Who Made This](#who-made-this).
- **How can I learn more?** Read [`docs/architecture.md`](docs/architecture.md) → [`docs/jetson_deployment.md`](docs/jetson_deployment.md) → or just run the 13-suite regression below and watch it pass.

### How It Works — One Diagram

Everything below runs in a single loop on the Jetson — the phone serves only as a camera, mic, and speaker bridge.

```mermaid
flowchart LR
    subgraph IN["Physical Inputs & Phone Bridge"]
        direction TB
        CAM["Phone Camera — IP Webcam :8081"]
        WRIST["Bio-Amp sEMG + Wrist IMUs — UDP :5001 / :5002"]
        MIC["Partner Mic — IP Webcam Audio :8081 · Echo Gate"]
    end

    subgraph EDGE["Jetson Orin Nano — 100% On-Device Edge AI (Offline · ~13 ms/frame)"]
        direction TB
        POSE["TensorRT FP16 Hand Pose — hand_pose21_fp16.engine"]
        FUSE["Time-Aligned 104-D Fusion — assemble_104_frame"]
        SPOT["LiveSpotter Gesture + Pause Batching — --utterance-pause-s"]
        LLM["Local llama.cpp Quantized LLM :8080 — Gloss → English"]
        ASR["Local whisper.cpp CUDA ASR — ggml-tiny.en.bin"]
        TTS["Local Piper Neural TTS — 22.05 → 44.1 kHz PCM"]
    end

    subgraph OUT["Bidirectional Outputs"]
        direction TB
        SPEAKER["Phone Speaker — POST /audio/upload · /audioin.wav (echo-gated)"]
        TXT["Local Partner Transcript Display"]
    end

    CAM --> POSE
    WRIST --> FUSE
    MIC --> ASR
    POSE --> FUSE
    FUSE --> SPOT
    SPOT --> LLM
    ASR --> LLM
    LLM --> TTS
    TTS --> SPEAKER
    ASR --> TXT
    SPEAKER -. "echo gate · pause mic" .-> MIC
```

**Why the Edge AI architecture matters (for judges and reviewers):**

- **Zero internet / cloud latency** — every frame, gloss, and word is processed inside the Jetson: no round-trips, no queues, no buffering in a crowded hall.
- **Full biometric & voice privacy** — signing motion, muscle signals, and conversation audio never leave the device; nothing is uploaded or logged.
- **Deterministic real-time fusion** — a fixed 30 Hz loop with timestamp-aligned multimodal fusion behaves identically offline, so it can be demoed with the network disabled.

## Usage Instructions

### Fresh-clone setup (Python 3.13+)

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# Runtime deps (no root requirements.txt by design — Colab/DGX training deps live in train_bundle):
.venv/bin/pip install numpy torch torchaudio onnxruntime pydantic ultralytics
# Optional extras for full voice: piper, whisper.cpp CLI + ggml-tiny.en.bin, llama-cpp-python / llama-server
```

> Weight files are **fetched and checksum-verified, not bundled** in git.

```bash
# Offline check: verifies the SLM GGUF against its tracked .sha256 (no network).
.venv/bin/python scripts/fetch_pretrained.py --verify-only

# Download deployment weights (YOLO pose, whisper.cpp, Piper) into deploy/assets/.
.venv/bin/python scripts/fetch_pretrained.py --all
```

### Prove it works (13/13 suites)

```bash
.venv/bin/python scripts/run_all_tests.py --list     # the 13 verification suites
.venv/bin/python scripts/run_all_tests.py            # run them all (currently 13/13 PASS)
```

### Run it without hardware

```bash
.venv/bin/python model_b/run_model_b.py                                # offline mock: translator + SLM + TTS
.venv/bin/python model_b/run_model_b.py --mode sensors \
    --sensor-glosses HELLO WATER THANK-YOU                              # simulated 30 Hz sensor loop
.venv/bin/python live_pipeline.py --smoke                              # headless contract checks
.venv/bin/python live_pipeline.py --sim --frames 240                   # simulated end-to-end loop
```

### Desktop demo (webcam-only or with wrist boards)

```bash
.venv/bin/python live_pipeline.py --live --camera 0 \
    --pose-model deploy/assets/yolo11n-pose.pt \
    --spotter-onnx model_a/model_a.onnx --labels model_a/labels.json \
    --url http://127.0.0.1:8080 --piper-cmd piper \
    --piper-model deploy/assets/en_US-lessac-medium.onnx
# No wrist boards? Add --no-udp for the webcam-only fallback.
```

### The hackathon demo path (Jetson Orin Nano + phone)

Point a phone at the signed conversation via IP Webcam (`adb forward tcp:8081 tcp:8080` or an SSH tunnel), serve the SLM, then run the TensorRT FP16 loop:

```bash
# Terminal 1 — serve the SLM (≈1.1 GB GGUF, port 8080):
llama-server -m model_b/artifacts/model_b_qwen3_1.7b_q4_k_m.gguf \
    -c 1024 -ngl 99 --load-mode none --port 8080    # older llama.cpp builds: use --no-mmap

# Terminal 2 — run the live loop:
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

> **The main pitfall:** sign spotting needs the **21-keypoint hand model** (`hand_pose21_fp16.engine`, exported on-device per `docs/jetson_deployment.md` §3). The 17-keypoint COCO `yolo11n-pose.pt` is desktop-demo only — feeding it to the hand pipeline saturates `IDLE` and spams `W`.

### Demo visuals — add your media

Live demo video: [youtu.be/zqb7hFVvBCM](https://youtu.be/zqb7hFVvBCM)

Add screenshots, GIFs, or a demo clip here so reviewers can skim the demo instantly (files live under `docs/media/`).

```text
![Live demo GIF](docs/media/demo.gif)        <!-- add your demo clip -->
![Wearable rig photo](docs/media/rig.jpg)      <!-- add a rig photo -->
![Pipeline screenshot](docs/media/pipeline.png) <!-- add a loop/screenshot -->
```
# Firmware setup
## 1. Jetson Network Host Setup (Offline)

The Jetson hosts an isolated local network and assigns IP addresses to connected devices via DHCP without requiring an upstream internet connection.

### Option A: Wi-Fi Access Point (Hotspot)

1. *Identify your Jetson's wireless interface name* (e.g., wlan0):
   bash
   nmcli device
   

2. *Create and configure the local Wi-Fi Access Point:*
   Replace <WIFI_IFACE>, <NETWORK_SSID>, and <NETWORK_PASSWORD> with your values. Using ipv4.method shared with a static address starts a local DHCP server so connected devices automatically receive IPs in the 192.168.50.x subnet:
   bash
   sudo nmcli connection add type wifi ifname <WIFI_IFACE> con-name jetson-ap autoconnect yes ssid "<NETWORK_SSID>"
   sudo nmcli connection modify jetson-ap 802-11-wireless.mode ap 802-11-wireless.band bg
   sudo nmcli connection modify jetson-ap wifi-sec.key-mgmt wpa-psk wifi-sec.psk "<NETWORK_PASSWORD>"
   sudo nmcli connection modify jetson-ap ipv4.method shared ipv4.addresses 192.168.50.1/24
   

3. *Bring up the network:*
   bash
   sudo nmcli connection up jetson-ap
   

### Option B: Wired Ethernet Host

If hosting the network over Ethernet (via a switch or direct cable) instead of Wi-Fi:
bash
sudo nmcli connection add type ethernet ifname <ETH_IFACE> con-name jetson-lan autoconnect yes
sudo nmcli connection modify jetson-lan ipv4.method shared ipv4.addresses 192.168.50.1/24
sudo nmcli connection up jetson-lan


### Verify the Host Network

1. On the Jetson, confirm the active connection and host IP (192.168.50.1):
   bash
   nmcli connection show --active
   ip -4 addr show
   
2. Connect your laptop to <NETWORK_SSID> (or the Ethernet link) and verify reachability:
   bash
   ping -c 4 192.168.50.1
   

---

## 2. Flashing Firmware to the Two Arduino Boards (Laptop)

All firmware compilation and uploading is performed on your *laptop* using arduino-cli (or the Arduino IDE).

### 2.1 Install Board Cores and Libraries

On your laptop, update the arduino-cli index and install the core and libraries required by your boards (e.g., arduino:avr or esp32:esp32):
bash
arduino-cli core update-index
arduino-cli core install <CORE_PACKAGE>
arduino-cli lib install "<LIBRARY_NAME>"


### 2.2 Identify Serial Ports

Connect *Board 1* to your laptop via USB and check its assigned port (e.g., /dev/ttyACM0, /dev/ttyUSB0, /dev/cu.usbmodem*, or COM3):
bash
arduino-cli board list

(Tip: Flash one board at a time if both boards use identical USB-to-serial chips so their ports are not mixed up.)

### 2.3 Compile and Flash Board 1

Replace <FQBN_1> with the board's Fully Qualified Board Name (e.g., arduino:avr:nano or esp32:esp32:XIAO_ESP32S3) and <PORT_1> with its detected port:
bash
arduino-cli compile --fqbn <FQBN_1> ./firmware/board_1
arduino-cli upload -p <PORT_1> --fqbn <FQBN_1> ./firmware/board_1


### 2.4 Compile and Flash Board 2

Disconnect Board 1 (or connect Board 2 to a second port), run arduino-cli board list to confirm <PORT_2>, and flash the second sketch:
bash
arduino-cli compile --fqbn <FQBN_2> ./firmware/board_2
arduino-cli upload -p <PORT_2> --fqbn <FQBN_2> ./firmware/board_2


### 2.5 Verify Serial Output

Monitor each board from the laptop to confirm it boots cleanly (adjust the baud rate to match your sketch):
bash
arduino-cli monitor -p <PORT_1> -c baudrate=115200

Press Ctrl+C to exit the monitor, then repeat for <PORT_2>.

---

## 3. Connecting the Boards to the Jetson

* *Wireless Boards (Wi-Fi / UDP / TCP):* Ensure both firmware sketches are configured with <NETWORK_SSID>, <NETWORK_PASSWORD>, and the Jetson host IP (192.168.50.1). Once powered on, check connected clients on the Jetson:
  bash
  ip neigh
  
* *Wired Serial Boards:* Disconnect the flashed boards from the laptop and plug them into the Jetson's USB ports. Verify they enumerate on the Jetson:
  bash
  ls -l /dev/ttyACM* /dev/ttyUSB*
  

---

## Troubleshooting

* *Boards cannot connect to the Jetson Wi-Fi AP:* Most microcontroller Wi-Fi radios only support 2.4 GHz. Confirm 802-11-wireless.band bg is set on jetson-ap and that Wi-Fi is unblocked on the Jetson (nmcli radio wifi on).
* *Local traffic blocked on the Jetson:* If packets from the boards do not reach your Jetson listener service, allow traffic from the local subnet:
  bash
  sudo ufw allow from 192.168.50.0/24
  
* *Serial permission denied on the laptop (Linux):* Add your laptop user to the dialout group and log out/in:
  bash
  sudo usermod -aG dialout $USER
  
* *Wrong board flashed:* Unplug both boards, connect only one at a time while running arduino-cli board list, or check the board's serial number column to distinguish between them.

## Learn More & Repo Map

| Area | What's inside | Start here |
|---|---|---|
| Docs | Architecture, Jetson deployment, bio-amp, mechanical CAD, verification report | [`docs/architecture.md`](docs/architecture.md) |
| Model A | Sign spotter pipeline: features, BiGRU, calibrate, export ONNX, deploy/benchmark Jetson | [`model_a/`](model_a/) · [`labels.json`](model_a/labels.json) |
| Model B | Qwen3-1.7B SLM: utterance buffer, orchestrator, ASR context, TTS, `run_model_b.py` CLI | [`model_b/run_model_b.py`](model_b/run_model_b.py) |
| Training kit | Self-contained QLoRA bundle for Colab / DGX Spark → GGUF export | [`model_b/train_bundle/README_TRAIN.md`](model_b/train_bundle/README_TRAIN.md) |
| Scripts | Fetch/verify weights, run 13 verification suites, rebuild PDFs | [`scripts/`](scripts/) |
| Hardware | Chest-rig / phone / Jetson / IMU / battery mounts (`.step` + `.bgcode`) + sEMG bio-amp perfboard, BOM, 3D | [`hardware/`](hardware/) · [`docs/hardware_bio_amp.md`](docs/hardware_bio_amp.md) |
| PDFs | Generated publication PDF (LaTeX-driven, never hand-edited) | [`docs/pdf/hearmeout.pdf`](docs/pdf/hearmeout.pdf) |
| Deploy | On-device assets fetched into `deploy/assets/` | [`deploy/`](deploy/) · [`docs/jetson_deployment.md`](docs/jetson_deployment.md) |

**Contributor notes:** `model_a/` is frozen/read-only · one shared `.venv`, never a second one · the vocabulary lives in exactly one place — `model_a/labels.json` (no copies) · `model_b/artifacts/`, `model_b/data/`, and the `train_bundle` datasets are checksummed/protected (never edit) · raw teammate chats stay in git-ignored `_teammate_docs/`.
