# Hardware — Two-Stage Differential sEMG Bio-Amplifier (TLC274CN + ESP32-S3)

Canonical hardware page for the forearm sEMG front-end. The raw design
sheet (Perfboard Designer project, 14 pages: layout, circuit view,
per-component placement, build steps, netlist, checks), the shopping-list
BOM, and a 3D model of the perfboard live in
[`hardware/bio_amplifier/`](../hardware/bio_amplifier/):

| File | What it is |
|------|-----------|
| `semg-bioamp-perfboard-project-sheet.pdf` | Full Perfboard Designer sheet: schematic/nets, 24×18 grid layout, 8 build steps, 08 Checks |
| `semg-bioamp-bom-shopping-list.pdf` | Printable shopping list (12 kinds, 29 parts) |
| `semg-bioamp-perfboard-3d.glb` | 3D model of the populated perfboard (glTF binary) |

> Everything in this document was cross-checked against the project sheet,
> the BOM, `sEMG Circuit Analysis`, and `Emergency EMG Workarounds`
> teammate notes. Conflicts between those notes and the final sheet are
> flagged at the bottom.

---

## 1. Purpose and placement in the system

One amplifier board per forearm produces the sEMG RMS envelope that lands
in the `[96:104]` slice of the Model A feature vector. The signal chain:

```
Ag/AgCl snap or conductive-gel pads (IN+, IN-, REF)
   -> TLC274CN two-stage differential amp (+5 V single supply)
   -> 3.3 V ADC divider (R15/R16)
   -> ESP32-S3 ADC1 pin (GPIO 1-10)
   -> firmware: >= 1 kHz sampling, baseline subtract, 50 Hz notch,
      50-100 ms rolling RMS envelope
   -> Wi-Fi UDP to Jetson 10.42.0.1:5001 (left) / 5002 (right)
```

Design targets (from teammate notes + analysis):

- Muscle signal magnitude ≈ **0.05–5 mV**.
- Total system gain ≈ **462×** (21× differential × 22× stage-2).
- Band-limited **~16 Hz – 482 Hz** (matches the 20–450 Hz sEMG content).
- Input-referred offset biased to mid-scale so the 3.3 V ESP32-S3 ADC
  stays linear; **battery-only power** while electrodes touch skin.

---

## 2. Analog front-end — TLC274CN quad CMOS op-amp

Single +5 V supply, DIP-14 (`U1`, notch on the left). The canonical
TLC274CN pinout (validated by the Perfboard Designer electrical checks):

| Pin | Function | Pin | Function |
|-----|----------|-----|----------|
| 1   | 1OUT     | 14  | 4OUT     |
| 2   | 1IN-     | 13  | 4IN-     |
| 3   | 1IN+     | 12  | 4IN+     |
| 4   | VCC+     | 11  | GND      |
| 5   | 2IN+     | 10  | 3IN+     |
| 6   | 2IN-     | 9   | 3IN-     |
| 7   | 2OUT     | 8   | 3OUT     |

### Topology (two stages)

**Stage 1 — 3-op-amp instrumentation amplifier (≈ 21× differential):**

- Buffers: op-amp 1 (`1IN-/1OUT`) and op-amp 2 (`2IN-/2OUT`) with
  feedback `R11 = R12 = 10 kΩ` and the bridge gain set by
  `R7 = 1 kΩ` → differential gain has the classic
  `1 + 2·10k/1k ≈ 21×`.
- Subtrator: op-amp 3 (`3IN-` pin 9, `3IN+` pin 10, `3OUT` pin 8) with
  `R4 = R5 = R6 = R8 = 10 kΩ`.
- Input bias: `R13 = R14 = 1 MΩ` from `IN+`/`IN-` to `VREF`.

**Stage 2 — AC-coupled, band-limited gain (≈ 22×, ~16 Hz – 482 Hz):**

- `C4` (10 µF electrolytic — **not** MLCC, to avoid microphonics) AC-couples
  stage-1 output into `R9 = 1 kΩ`.
- Op-amp 4 (`4IN+` pin 12 → `VREF`, `4IN-` pin 13, `4OUT` pin 14) is an
  inverting stage with `R10 = 22 kΩ` feedback; `C5 = 15 nF` in parallel
  with `R10` sets the anti-aliasing pole at ≈ **482 Hz**.
- High-pass corner: `C4·R9` → ≈ 16 Hz.

**Output divider (3.3 V ADC safety):**

- `R15 = 10 kΩ` (series) + `R16 = 18 kΩ` (to GND) scale the 0–3.8 V
  stage-2 swing to **0–2.44 V** (×0.643), keeping the ESP32-S3 ADC1
  input safe and linear. Net gain at the ADC ≈ **297×**; quiescent bias
  ≈ 1.27–1.31 V; source impedance ≈ 6.4 kΩ (fine for the ADC S/H).

---

## 3. Power, virtual ground, and protection

| Subsystem | Components | Behavior |
|-----------|-----------|----------|
| Filtered +5 V rail | `R17` (47 Ω) + `C2` (10 µF) + `C1` (100 nF) | ≈ 335–340 Hz RC low-pass; isolates op-amps/VREF from ESP32-S3 Wi-Fi TX spikes |
| Stiffened virtual ground (`VREF` ≈ 1.97–2.04 V) | `R1` (10 kΩ) to +5 V_FILT; `R2` (10 kΩ) ∥ `R3` (22 kΩ) = 6.875 kΩ to GND; bypass `C3` (220 µF electrolytic) + `C3b` (100 nF) | VREF impedance ≈ 14.5 Ω @ 50 Hz — preserves CMRR and sinks body displacement current |
| Input ESD / fault protection | `R18`, `R19`, `R20` (10 kΩ each) in series on `IN+`, `IN-`, `REF` | Protects CMOS gates during pad snapping; current limiting |
| Decoupling | `C1` (100 nF) + `C2` (10 µF) at U1 | Local rail bypass |

Safety rule from every teammate note and the analysis chat: **when
electrodes touch skin, power the board + ESP32 from battery only
(LiPo / 3×AA / unplugged power bank)** and stream to the Jetson over
Wi-Fi UDP — never wall-power a device connected to the body.

---

## 4. Headers and ESP32-S3 interface

Two 3×1 headers on opposite edges:

| Header | Pin | Net | Goes to |
|--------|-----|-----|---------|
| `J1` (electrodes, left edge) | 1 | `IN+` | sensing pad 1 |
| | 2 | `IN-` | sensing pad 2 (10–20 mm away, same muscle belly) |
| | 3 | `REF` | bone reference (elbow olecranon / outer wrist) |
| `J2` (ESP32-S3, right edge) | 1 | `GND` | ESP32 GND |
| | 2 | `OUT` | ADC1 pin (GPIO 1–10) via R15/R16 divider |
| | 3 | `+5V_IN` | ESP32-S3 VBUS/5 V |

ESP32-S3 firmware requirements (from `sEMG Circuit Analysis` + `EMG
Hardware Setup`):

- Sample the **ADC1** pin (GPIO 1–10) at **≥ 1000 Hz** (hardware timer /
  DMA). ADC2 (GPIO 11–20) shares hardware with Wi-Fi and gives
  unreliable readings while transmitting — never use it here.
- `ADC_ATTEN_DB_12` + factory eFuse calibration
  (`analogReadMilliVolts` / `adc_cali_create_scheme_curve_fitting`).
- Subtract baseline (≈ 1310 mV quiescent), 50 Hz digital notch, then a
  **50–100 ms rolling RMS** envelope.
- Normalize the envelope to **[0.0, 1.0]** (rest = 0.0, tight-fist MVC =
  1.0) before packing into `[96]` — the model is trained with
  zero-filled sEMG and raw counts are out-of-distribution.
- Stream at **50–100 Hz** to `10.42.0.1:5001/5002` (see
  `model_a/udp_receiver.py` for packet formats).

> Only 1 channel is implemented per arm today (2 boards total, filling
> 2 of the 8 `[96:104]` slots). Scaling to 4–8 channels per arm would
> need smaller (10–20 mm) snap contacts or an elastic cuff — 45×45 mm
> TENS pads blur adjacent muscles and cannot pack multiple channels.

---

## 5. Bill of materials (from `semg-bioamp-bom-shopping-list.pdf`)

12 kinds, 29 parts, 24×18 perfboard (61 × 45.7 mm):

| Qty | Part | Value | Refdes |
|-----|------|-------|--------|
| 1× | Resistor | 47 Ω | R17 |
| 2× | Resistor | 1 kΩ | R7, R9 |
| 12× | Resistor | 10 kΩ | R1, R2, R4, R5, R6, R8, R11, R12, R15, R18, R19, R20 |
| 1× | Resistor | 18 kΩ | R16 |
| 2× | Resistor | 22 kΩ | R3, R10 |
| 2× | Resistor | 1 MΩ | R13, R14 |
| 1× | Ceramic capacitor | 15 nF | C5 |
| 2× | Ceramic capacitor | 100 nF | C1, C3b |
| 2× | Electrolytic capacitor (5 mm) | 10 µF | C2, C4 |
| 1× | Electrolytic capacitor (5 mm) | 220 µF | C3 |
| 1× | IC | TLC274CN (DIP-14) | U1 |
| 2× | Header pins (3×1) | — | J1, J2 |

> Use **1% metal-film** resistors for the stage-1 bridge (R4, R5, R6, R8,
> R11, R12); 5% carbon tolerance can drop subtractor CMRR to ~20 dB.

---

## 6. Build notes / gotchas (from the project sheet + analysis)

1. **C3 must be the 220 µF electrolytic** (+ to VREF, − to GND) with
   `C3b` 100 nF parallel. The earlier netlist draft listed C3 as
   100 nF/1 µF — that starves VREF at 50 Hz and destroys CMRR (see
   conflicts below).
2. **C4 is the 10 µF electrolytic, not ceramic** — MLCC is piezoelectric
   and injects motion artifacts at high gain.
3. **All 7 copper-side wire links and the OUT wire are insulated 30 AWG
   (Kynar)**, not bare — they cross bare power paths.
4. VREF divider: `R2 ∥ R3` = 6.875 kΩ; do not bridge `R3`.
5. Pre-power tests (chips out): U1.4 = +5 V, U1.11 = 0 V, VREF ≈
   2.04 V before inserting the TLC274CN.
6. Electrode placement for one channel: two sensing pads stacked
   vertically on the flexor belly (inner mid-forearm), REF on the elbow
   bone or outer wrist; leave a 3–5 cm strain-relief loop and strap pads
   with kinesiology tape; never add wet gel over sticky hydrogel.

---

## 7. Conflicts/ambiguities found in teammate notes

| # | Issue | Notes say | Final/verified state |
|---|-------|-----------|----------------------|
| 1 | VREF bypass `C3` | `Emergency EMG Workarounds` netlist: "100 nF or 1 µF"; `sEMG Circuit Analysis` recommends 100–470 µF | Final sheet/BOM: **220 µF electrolytic + 100 nF C3b** — matches the fix |
| 2 | Total gain | General guidance wants 500–1000× | Built: **462×** (~297× at ADC after divider) — accepted trade-off |
| 3 | sEMG magnitude | "0.05–2 mV" (DIY doc) vs "50 µV–5 mV" (LLM compute doc) | Both within TLC274 + 462× headroom; design assumes ≤ ~2 mV RMS |
| 4 | Electrode spacing | 10–20 mm (DIY doc) vs "2–3 cm" (LLM compute) | 10–20 mm chosen for the single-channel board |
| 5 | IC suffix | `Model A Training Data` says "TLC274AC"; BOM+sheet use **TLC274CN** | CN (DIP-14, PDIP) is the build target |
| 6 | ADC output swing | Some notes quote "0–2.44 V ÷ 0.643" with VREF ≈ 1.97–2.04 V; `sEMG Circuit Analysis` derives quiescent 1.27–1.31 V at ADC | Consistent: amp VREF ≈ 2.04 V, ADC quiescent ≈ 1.31 V after divider |
| 7 | Channel count | `DIY Conductive Gel` wants 4–8 channels/arm for full signs | 1 channel/arm today; documented as a scaling path |
| 8 | UART vs I²C for IMU | BNO055 can use UART; XIAO build uses I²C | I²C used (`0x28` BNO055, `0x6A` LSM6DS3) |

> One functional warning from the analysis chat is *already fixed* in the
> final design: early drafts omitted the ADC divider and anti-aliasing
> cap; both appear in the final sheet (`R15/R16`, `C5`).
