# Verification Report — Teammate Docs vs. Codebase

Source-of-truth policy: **the tracked code wins.** Teammate chat notes
(git-ignored `_teammate_docs/`) document intent; the repo defines
behavior. This page lists every discrepancy found when cross-checking
the two, so reviewers can pick a resolution. All docs under `docs/`
cite this file when they reference a conflict.

---

## Hard conflicts — applied rulings (all resolved)

| # | Area | Teammate notes say | Ruling / repo truth (verified) | State |
|---|------|--------------------|-------------------------------|-------|
| 1 | Pose model | Deployed `yolo11n-pose_fp16.engine` (COCO 17-kp) | **21-keypoint hand model is right** for `run_ipwebcam_trt.py` / the sign pipeline (`deploy/assets/hand_pose21_fp16.engine`, `chrismuntean/YOLO11n-pose-hands`, kpt_shape `(21,3)`). The ordering contract is verified end-to-end in code: wrist at index 0, `pred[5:68].reshape(21,3)`, `[0:42]`/`[42:84]` normalisation. The 17-kp COCO body model is wrong for hand/sign spotting (IDLE ~0.9996, `W` spam) but remains `fetch_pretrained.py`'s `yolo11n-pose.pt` for the desktop `live_pipeline.py` demo path only. | **RESOLVED** — open: confirm the deployed engine's provenance (chrismuntean export vs. custom/MediaPipe-labeled export); the HF repo is gated (HTTP 401), so it is exported on-device per [docs/jetson_deployment.md](jetson_deployment.md) §3 |
| 2 | UDP ports | Boards initially streamed to 5005/5006 | Contract is **5001 (left) / 5002 (right)** (`run_ipwebcam_trt.py`, `model_a/udp_receiver.py` defaults; relay 5001→15001, 5002→15002). 5005/5006 are **legacy/early-draft** ports. Update board firmware to 5001/5002 — or pass `--left-port`/`--right-port` to `run_ipwebcam_trt.py`/`live_pipeline.py` while testing legacy firmware. | **RESOLVED** — open: store the wrist firmware source/config in-repo (e.g. `hardware/firmware/`) before docs can claim the ports are “adopted” |
| 3 | Hotspot subnet | “192.168.4.1” in early notes | Canonical: **10.42.0.1/24** (NetworkManager shared mode, SSID `JetsonNet`). 192.168.4.1 is a stale ESP/AP default from early notes; note it only if an old AP config is still in use. | **RESOLVED** |
| 4 | llama-server flag | `--no-mmap` (in `model_b/orchestrator.py`) | Both flags are correct depending on the llama.cpp build: modern (≥ b10242, PR #20834) uses `--load-mode none` (on-device build advertises `-lm, --load-mode`; audit log: “healthy at 127.0.0.1:8080 (-c 1024 -ngl 99 --load-mode none)”); older builds use `--no-mmap`. **Code fix applied:** `LlamaServerConfig.load_mode` pin + `auto_memory_flags()` probes `llama-server --help` once; `JetsonRunner` swaps the flag at real start (see [docs/jetson_deployment.md](jetson_deployment.md) §5.4). | **RESOLVED** |
| 5 | ASR presence | One doc claims whisper built, another says absent | Whisper **is present and working** on the Jetson (`~/whisper.cpp/build/bin/whisper-cli`, sm_87 CUDA build + `ggml-tiny.en.bin` in `deploy/assets/`); the “absent” doc is a pre-build timeline artifact. **Filename standardized** to `ggml-tiny.en.bin` across `scripts/fetch_pretrained.py`, `model_b/asr_context.py`, `run_ipwebcam_trt.py --whisper-model` and the docs (the `…-q5_0.bin` URL 404'd during the device audit; q5_0 remains a valid-but-nonstandard whisper.cpp name). | **RESOLVED** |
| 6 | Bio-amp VREF cap C3 | Early netlist: “100 nF or 1 µF” | Final sheet/BOM: **220 µF electrolytic + 100 nF C3b** | **RESOLVED** (see [docs/hardware_bio_amp.md](hardware_bio_amp.md) §7) |

---

## Open follow-ups (need your review)

1. **Ruling #1 — engine provenance.** Confirm `deploy/assets/hand_pose21_fp16.engine`
   was exported from the `chrismuntean/YOLO11n-pose-hands` checkpoint (`best.pt`)
   rather than a custom/MediaPipe-labeled export. The HF repo is gated (HTTP 401),
   so `scripts/fetch_pretrained.py` intentionally does **not** auto-download it —
   the on-device export path is documented in `docs/jetson_deployment.md` §3.
2. **Ruling #2 — firmware source.** The wrist-board firmware (Arduino/Nano + XIAO
   sketches) is not tracked in the repo yet. Until it is stored under e.g.
   `hardware/firmware/`, treat “ports adopted” claims as documentation only, and
   use `--left-port`/`--right-port` for any boards still on legacy 5005/5006.

---

## Soft conflicts / ambiguities (notes vs. notes)

| # | Area | Notes say | Notes say | State |
|---|------|-----------|-----------|-------|
| 7 | sEMG magnitude | "0.05–2 mV" (DIY gel doc) | "50 µV–5 mV" (LLM compute doc) | Both fit TLC274CN + 462× headroom; design assumes ≤ ~2 mV RMS |
| 8 | Electrode spacing | 10–20 mm (DIY doc) | "2–3 cm" (LLM compute) | 10–20 mm chosen for single-channel board; 45×45 mm TENS pads blur/monopack channels |
| 9 | IC suffix | "TLC274AC" (`Model A Training Data`) | "TLC274CN" (BOM + project sheet) | CN (DIP-14 PDIP) is the build target |
| 10 | Channel count | DIY doc wants 4–8 channels/arm | 1 channel/arm built | Documented scaling path, not a bug |
| 11 | BNO055 link | UART allowed | XIAO/Nano build uses I²C (`0x28`) | I²C is what ships; LSM6DS3 `0x6A` |

---

## Missing specs (teammate notes lack — code has)

1. **Exact UDP packet layout** — binary format (`PACKET_MAGIC b"IMU1"`,
   flags/reserved/ts/6×f32/8×f32) is defined only in
   `model_a/udp_receiver.py`. Board firmware notes describe CSV only.
2. **Debounce parameters** — `conf_threshold 0.75`, `min_streak 4`,
   `cooldown_frames 15`, `letter_cooldown 7`, `rearm 0.45` exist only in
   `model_a/live_spotter.py`; `run_ipwebcam_trt.py` live CLI loosens
   them (0.40/2/10/0.30). No teammate doc lists either set.
3. **Utterance commit timing** — `0.70 s` IDLE (21 frames @ 30 Hz) and
   the 8-gesture cap are code-only (`model_b/utterance_buffer.py`).
4. **Normative model budgets** — `PARAM_BUDGET = 500_000` (Model A) and
   `MAX_SPOKEN_WORDS = 25` (Model B) come from code, not notes.

---

## Verified-consistent claims (sample)

- **XIAO ESP32-S3 + LSM6DS3 (left), Nano ESP32 + BNO055 (right)** —
  matches `[84:90]`/`[90:96]` slices and the IMU wiring table.
- **JetPack 6.2 / L4T R36.4.3 / sm_87 / 25 W (`nvpmodel -m 1`)** —
  confirmed by `tegrastats`/`nvidia-smi`-style logs.
- **Hand-pose engine ≈ 2.35 ms GPU / 2.45 ms host** — 100-run
  `trtexec`-reported averages, consistent with the 33 ms budget.
- **llama-server ≈ 40.7–42.2 tok/s decode** on Q4_K_M 1.7B.
- **Pipeline RAM ≈ 3.8–4.7 GB** — consistent with headless + zram/swap
  snapshot (~6.2–6.8 GiB available idle).
- **TLC274CN stage gains 21× × 22× ≈ 462×; divider 0.643 → 0–2.44 V**
  — derived from the BOM/sheet values independently and matches
   [docs/hardware_bio_amp.md](hardware_bio_amp.md).

---

## Files this report covers

- `docs/architecture.md` — system/data-flow reference.
- `docs/hardware_bio_amp.md` — bio-amplifier + conflicts table (§7).
- `docs/mechanical_cad.md` — CAD/ergonomics (verification of FeatureScript
  params vs. part file names).
- `docs/jetson_deployment.md` — device deployment + troubleshooting.
- PDF bundle under `docs/pdf/` (generated — see `scripts/build_docs_pdf.py`).
