# Mechanical CAD & Wearable Ergonomics

Canonical hardware page for the wearable enclosure/mount designs. All
source `.step` models and pre-sliced `.bgcode` prints live in
[`hardware/cad/`](../hardware/cad/). The originals (plus the full
Onshape FeatureScript design chat) remain in the git-ignored
`_teammate_docs/`; this page is the tracked, code-reviewed summary.

| File | Part | Notes |
|------|------|-------|
| `jetson-module.step` | "Jetson module" | Orin Nano carrier SBC mount |
| `jetson-module-print-0.4n-0.1mm-PLA-COREONE.bgcode` | Print job | 0.4 mm nozzle / 0.1 mm layers, PLA, Bambu COREONE |
| `phone-case-s21.step` | "Phone case" | Samsung Galaxy S21 cradle |
| `battery-holder.step` | "Battery Holder" | AA/LiPo cell holder insert |
| `powerbank-module.step` | "Powerbank module" | Sandberg PD65W 20 000 mAh powerbank mount |
| `bno055-imu-module.step` | "BNO055 IMU module" | Right-wrist IMU (Nano ESP32 + BNO055) mount |
| `lsm6ds3-imu-module.step` | "LSM6DS3 IMU module" | Left-wrist IMU (XIAO ESP32-S3 + LSM6DS3) mount |
| `lsm6ds3-module-print-0.4n-0.1mm-PLA-COREONE.bgcode` | Print job | 0.4 mm nozzle / 0.1 mm layers, PLA, Bambu COREONE |

> Generated from the teammate `chestrig` (Onshape) design chat and the
> individual part files. Dimensions below were transcribed from the
> FeatureScript parameters and the v6 "fast-print" revision; they are
> design parameters (not measured parts) unless noted.

---

## 1. Chest rig — Jetson base + S21 cradle (Onshape FeatureScript)

The main wearable is a single printable assembly (chest backplate +
integrated Jetson tray + S21 cradle) with a separate snap-fit cap.
Two revisions were iterated in the design chat; **v6 "Fast-Print"** is
the recommended build.

### v1 (baseline) parameters

| Param | Value | Meaning |
|-------|-------|---------|
| `pLen` | 153 mm (S21 length) | Galaxy S21 body length |
| `pWid` | 73 mm (S21 width) | Galaxy S21 body width |
| `pThk` | 10 mm | Phone pocket depth (+ case) |
| `trayInnerX` | 102 mm | Jetson tray internal width |
| `trayInnerY` | 81 mm | Jetson tray internal depth |
| `standoffH` | 5–15 mm (default ~8) | SSD clearance under carrier board |
| `holeDia` | 2.2 mm (M2.5) / 3.8 mm (insert) | Standoff screw holes |
| `snapTol` | 0.15–0.8 mm | Snap-fit clearance |
| `wall` | 3–10 mm | Wall/plate thickness |
| `strapW` | 15–50 mm (default 28) | Chest strap width |
| Jetson hole grid | 86 × 58 mm | Carrier mounting hole pattern |

### v6 "Fast-Print" changes

- **Ladder frame instead of solid slab.** The 205 × 214 mm solid
  backplate + bathtub tray were replaced with an open perimeter frame
  tying the four standoffs directly into the S21 cradle. Gives the
  underside NVMe SSD full airflow.
- **Thinner walls.** Wall thickness 4 → **2.4 mm**; cap bezel 3 →
  2.0 mm; snap arms 2.4 → **1.8 mm** (improves PLA snap flex).
- **Skeletonized S21 cradle.** Pass-through window in the phone-pocket
  floor (5 mm retaining lip), non-structural walls between corner stops
  and snap-catch segments removed (clears USB-C, speakers, buttons).
- **Minimal cap.** 10 mm corner tabs instead of full alignment skirts;
  retaining lip narrowed to 3.5 mm.
- **~65–70 % less filament and print time**, 100 % support-free.
- Four **harness strap ears** (2 on the S21 cradle, 2 on the Jetson
  rails) with 4 mm slots for a 28 mm strap.

### Snap-fit cap

Four cantilever snap arms with **45° stepped, support-free barbs**
(3-step ramp per arm) engage the cradle's snap-catch grooves. The cap
has a **50 mm camera bay** on the −X end (clears the S21 camera bump /
ultra-wide FOV) and a **USB-C cutout**; it prints flat upside-down next
to the rig.

### Slicer settings (from design chat)

- Layer height **0.28 mm** on a 0.4 mm nozzle (0.32–0.40 mm on 0.6 mm) —
  stepped barbs resolve cleanly at 0.28 mm.
- Arachne wall generator, **3 walls** (0.42–0.45 mm line width) so the
  2.4 mm frame and 1.8 mm snap arms print as continuous perimeter lines.
- Infill **15 % Lightning or Grid** (only in standoffs/corner junctions).

The shipped `.bgcode` files were sliced 0.4 mm nozzle /
0.1 mm layers / PLA for the Bambu COREONE (`jetson-module-print…`,
`lsm6ds3-module-print…`) — higher quality than the chat's fast settings,
at longer print times.

---

## 2. Phone cradle (`phone-case-s21.step`)

Samsung Galaxy S21 holder that also serves as the rig's front face
(camera + speakers facing outward). Key features:

- Snap-fit pocket sized for **S21 with a slim case** (153 × 73 × 10 mm
  pocket).
- Skeletonized floor window with a 5 mm retaining lip.
- Corner stops + snap-catch segments; USB-C and side-button relief.
- On the chest rig assembly it mounts **below the Jetson**, separated
  by an 18 mm center gap (`gapY`), putting the back camera at sternum
  height — the field of view that the hand-pose pipeline expects
  (both hands in frame, wrist index 0 normalization).

---

## 3. Power & battery mount (`battery-holder.step`, `powerbank-module.step`)

Two power options are modeled:

| Part | Contents | Notes |
|------|----------|-------|
| `battery-holder.step` | AA / LiPo holder insert | Small-format cell holder (peripheral rigs: IMU/ESP32 boards) |
| `powerbank-module.step` | Sandberg Travel Powerbank 20 000 PD65W (420-95) | Chest-worn powerbank for the Jetson (see [docs/jetson_deployment.md](jetson_deployment.md) §Power) |

The powerbank module keeps the 20 000 mAh / 77 Wh pack on the rig with
its USB-C PD output reachable for the Jetson's 15 V/3 A (45 W) barrel
adapter.

---

## 4. Wrist IMU mounts (`bno055-imu-module.step`, `lsm6ds3-imu-module.step`)

Small wrist cuffs housing each sensor board + its ESP32 companion:

| Mount | Sensor | Companion MCU | Interface |
|-------|--------|---------------|-----------|
| `bno055-imu-module.step` | BNO055 (I²C `0x28`/UART) | Nano ESP32 (right wrist) | IMU `[90:96]` |
| `lsm6ds3-imu-module.step` | LSM6DS3 (I²C `0x6A`) | XIAO ESP32-S3 (left wrist) | IMU `[84:90]` + sEMG `[96]` (ADC1) |

The left-wrist module is the one with a shipped print
(`lsm6ds3-module-print-0.4n-0.1mm-PLA-COREONE.bgcode`). The XIAO
ESP32-S3 + LSM6DS3 board streams `IMU1` packets at 50–100 Hz to the
Jetson AP (see [docs/architecture.md](architecture.md) §4.4).

---

## 5. Ergonomics & wear notes

1. **Weight distribution.** All heavy items (Jetson + powerbank) sit at
   the sternum/chest, keeping wrists free for signing.
2. **Camera geometry.** S21 at ~sternum height, camera out — verified in
   deployment logs to put both hands in the 320×320 pose frame reliably.
3. **Strain relief.** Leave 3–5 cm loops where IMU/sEMG wires leave the
   wrist cuffs; strap cuffs with kinesiology tape (see
   [docs/hardware_bio_amp.md](hardware_bio_amp.md) §6).
4. **Underside airflow.** The v6 ladder frame leaves the NVMe SSD
   exposed; do not add a solid cover over the SSD side.
5. **Bio-amp perfboard.** Not part of the CAD set — a 3D model of the
   populated perfboard ships as `hardware/bio_amplifier/semg-bioamp-perfboard-3d.glb`.
