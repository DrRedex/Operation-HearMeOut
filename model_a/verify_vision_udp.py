"""Stage 3 (Model A) verification: vision pose bridge + IMU/sEMG UDP bridge.

Self-contained acceptance checks for the two model-A sensor front-ends,
running entirely inside a ``tempfile.TemporaryDirectory()`` with injected
synthetic data — no camera, no model weights, no hardware, no stray files.

Checks (one section per contract family):

1. **(30, 104) window assembly** — 30 synthetic pose frames fused with
   timestamp-aligned simulated UDP packets (``send_simulated_packet`` on
   ephemeral ``UdpReceiver`` ports) stack into a finite ``(30, 104)``
   ``float32`` window via ``build_window_tensor``; shorter runs zero-pad
   at the head.
2. **Handedness + zero-fill** — ``assign_handedness`` maps detections into
   ``[0:42]`` left / ``[42:84]`` right wrist-centered, hand-scale
   normalized blocks (detector label beats position), and missing hands
   contribute clean 42-dim zero blocks.
3. **IMU/sEMG alignment** — ``get_latest_vector`` returns the ``(20,)``
   nearest-sample join (``[0:12]`` IMU -> ``[84:96]``, ``[12:20]`` sEMG ->
   ``[96:104]``), zero-fills stale/absent channels (``age > max_age_s``),
   sanitizes NaN/Inf, and ``assemble_104_frame``/``overlay_frame`` fuse the
   two blocks; webcam-only fallback (no UDP) zero-fills ``[84:104]``.

Run from the repository root:

    python model_a/verify_vision_udp.py
    # or
    python -m model_a.verify_vision_udp
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live_pipeline import assemble_104_frame
from model_a.features import (
    BOTH_HANDS_FEATURES,
    FRAME_FEATURES,
    WINDOW_SIZE,
    build_window_tensor,
    normalize_hand_keypoints,
)
from model_a.udp_receiver import (
    VEC_DIM,
    UdpReceiver,
    decode_binary_packet,
    decode_csv_packet,
    encode_binary_packet,
    overlay_frame,
    send_simulated_packet,
)
from model_a.vision_producer import (
    HandDetection,
    assign_handedness,
    build_pose84,
    detections_to_frame,
    detections_to_frame84,
)

MODEL_A = Path(__file__).resolve().parent
LABELS_JSON = MODEL_A / "labels.json"

#: Running assertion count — stored in a list so ``check()`` can increment
#: without rebinding an uppercase name (basedpyright treats those as
#: constants via ``reportConstantRedefinition``).
_CHECKED: list[int] = [0]


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result."""
    _CHECKED[0] += 1
    if not cond:
        raise AssertionError(f"[{name}] FAILED {detail}".strip())
    print(f"  ok  {name}" + (f" — {detail}" if detail else ""))


def raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__} from {fn.__name__}")


def _landmarks(wrist_x: float, wrist_y: float, spread: float = 200.0) -> np.ndarray:
    """Synthetic 21-point hand ``(21, 2)`` float32 keypoints (wrist = kp[0])."""
    kp = np.zeros((21, 2), dtype=np.float32)
    for i in range(21):
        kp[i, 0] = wrist_x + spread * (0.5 - i / 21.0)
        kp[i, 1] = wrist_y + spread * (i / 21.0)
    return kp


def _xyv(landmarks: np.ndarray) -> np.ndarray:
    """Attach full visibility so the pair is a valid ``(21, 3)`` landmark set."""
    return np.ascontiguousarray(
        np.concatenate([landmarks, np.ones((21, 1), dtype=np.float32)], axis=1)
    )


def _wait_for(rx: UdpReceiver, role: str, count: int, timeout_s: float = 2.0) -> None:
    """Block until the receiver's per-role packet counter reaches ``count``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if rx.stats()[role]["packets"] >= count:
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {role} packet count {count}")


# ---------------------------------------------------------------------------
# 1. (30, 104) window assembly: vision frames + simulated UDP packets
# ---------------------------------------------------------------------------


def test_window_assembly(tmp: Path) -> None:
    print("\n[1] (30, 104) window assembly (vision + simulated UDP)")

    n = WINDOW_SIZE
    left_imu = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    right_imu = (10.0, 11.0, 12.0, 13.0, 14.0, 15.0)
    emg = tuple(round(0.1 + 0.1 * i, 6) for i in range(8))

    rx = UdpReceiver(host="127.0.0.1", left_port=0, right_port=0,
                     max_age_s=0.1, retention_s=2.0)
    rx.start()
    try:
        check("receiver bound ephemeral ports", rx.left_port > 0 and rx.right_port > 0)
        for i in range(n):
            ts_ms = i * 1000.0 / n
            send_simulated_packet(
                rx.left_port, host="127.0.0.1", ts_ms=ts_ms,
                imu=left_imu, emg=emg, fmt="csv",
            )
            send_simulated_packet(
                rx.right_port, host="127.0.0.1", ts_ms=ts_ms,
                imu=right_imu, fmt="binary",
            )
        _wait_for(rx, "left", n)
        _wait_for(rx, "right", n)

        pose: np.ndarray = build_pose84(
            _landmarks(160.0, 240.0), _landmarks(480.0, 240.0)
        )
        frames: list[np.ndarray] = []
        for i in range(n):
            vec = rx.get_latest_vector(i / n)
            frames.append(assemble_104_frame(pose, vec))
        win = build_window_tensor(np.stack(frames, axis=0), window_size=WINDOW_SIZE)

        check("window shape (30, 104)",
              win.shape == (WINDOW_SIZE, FRAME_FEATURES), str(win.shape))
        check("window float32 finite contiguous",
              win.dtype == np.float32 and bool(np.isfinite(win).all())
              and win.flags["C_CONTIGUOUS"])
        check("pose block preserved in every row",
              all(np.array_equal(win[i, :BOTH_HANDS_FEATURES], pose)
                  for i in range(n)))
        check("imu [84:96] joined per frame",
              np.array_equal(win[0, 84:96], np.asarray(left_imu + right_imu,
                                                       dtype=np.float32)))
        check("semg [96:104] joined per frame",
              np.array_equal(win[n - 1, 96:104], np.asarray(emg, dtype=np.float32)))

        # Shorter runs zero-pad at the head (pad_mode="pre").
        win10 = build_window_tensor(np.stack(frames[:10], axis=0),
                                    window_size=WINDOW_SIZE, pad_mode="pre")
        check("padded window shape (30, 104)", win10.shape == win.shape)
        check("padded head rows are zero",
              bool(np.all(win10[: WINDOW_SIZE - 10] == 0.0)))
        check("padded tail rows are the real frames",
              np.array_equal(win10[20:], np.stack(frames[:10], axis=0)))

        # The isolated temp dir holds any artifact we produce.
        npy_path = tmp / "window.npy"
        np.save(npy_path, win)
        win_rt = np.load(npy_path)
        check("window round-trips save/load in tmp dir",
              np.array_equal(win_rt, win) and win_rt.shape == (30, 104))
    finally:
        rx.stop()
    check("receiver stopped cleanly", not rx.is_running)


# ---------------------------------------------------------------------------
# 2. Handedness mapping and clean zero-fill
# ---------------------------------------------------------------------------


def test_handedness_and_zerofill(tmp: Path) -> None:
    print("\n[2] left/right handedness mapping + zero-fill")

    width = 640  # image-left half < 320 -> "left" slot (calibration convention)
    left_kp = _landmarks(160.0, 240.0)
    right_kp = _landmarks(480.0, 240.0)
    det_left = HandDetection(_xyv(left_kp), conf=0.91)
    det_right = HandDetection(_xyv(right_kp), conf=0.92)

    check("left kp sits image-left, right kp image-right",
          det_left.center_x < width / 2 and det_right.center_x > width / 2)

    sides = assign_handedness([det_left, det_right], width)
    check("two hands mapped by position",
          sides["left"] is det_left and sides["right"] is det_right)

    sides = assign_handedness([det_left], width)
    check("single hand leaves the other slot None",
          sides["left"] is det_left and sides["right"] is None)

    labelled = HandDetection(_xyv(right_kp), conf=0.93, handedness="left")
    sides = assign_handedness([labelled], width)
    check("detector handedness label beats position",
          sides["left"] is labelled and sides["right"] is None)

    frame = detections_to_frame84([det_left, det_right], width)
    check("frame84 is (84,) float32",
          frame.shape == (BOTH_HANDS_FEATURES,) and frame.dtype == np.float32)
    check("[0:42] == normalized left hand",
          np.array_equal(frame[:42], normalize_hand_keypoints(left_kp)))
    check("[42:84] == normalized right hand",
          np.array_equal(frame[42:], normalize_hand_keypoints(right_kp)))
    check("wrist-centered (kp0 == origin in each block)",
          frame[0] == 0.0 and frame[1] == 0.0
          and frame[42] == 0.0 and frame[43] == 0.0)
    norm_left = frame[:42].reshape(21, 2)
    check("hand-scale normalized (max wrist distance == 1.0)",
          bool(np.isclose(float(np.max(np.linalg.norm(norm_left, axis=1))), 1.0,
                          atol=1e-6)))

    check("no hands -> all-zero pose block",
          bool(np.all(detections_to_frame84([], width) == 0.0)))
    only_left = detections_to_frame84([det_left], width)
    check("left-only -> right block zero-filled",
          bool(np.all(only_left[:42] == normalize_hand_keypoints(left_kp)))
          and bool(np.all(only_left[42:] == 0.0)))
    via_pose84 = build_pose84(
        None, right_kp, left_present=False, right_present=True
    )
    check("build_pose84 missing left -> zeros + right kept",
          bool(np.all(via_pose84[:42] == 0.0))
          and np.array_equal(via_pose84[42:], normalize_hand_keypoints(right_kp)))
    check("degenerate/collapsed hand -> zero block",
          bool(np.all(build_pose84(
              np.zeros((21, 2), dtype=np.float32), right_kp
          )[:42] == 0.0)))
    raises(ValueError, detections_to_frame, [det_left], width, semg=np.zeros(4))


# ---------------------------------------------------------------------------
# 3. IMU/sEMG alignment, stale zero-fill, webcam-only fallback
# ---------------------------------------------------------------------------


def test_imu_semg_alignment(tmp: Path) -> None:
    print("\n[3] IMU [84:96] / sEMG [96:104] alignment")

    left_imu = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    right_imu = (10.0, 11.0, 12.0, 13.0, 14.0, 15.0)
    emg8 = tuple(round(0.1 + 0.1 * i, 6) for i in range(8))

    # -- datagram codecs (no sockets) -------------------------------------
    ts, imu, emg = decode_csv_packet(
        b"1000.0,1,2,3,4,5,6,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8\n"
    )
    check("csv: ts_s is seconds", abs(ts - 1.0) < 1e-9)
    check("csv: [0:6] acc_xyz,gyro_xyz per wrist",
          bool(np.allclose(imu, left_imu)))
    assert emg is not None
    check("csv: [12:20] 8-channel emg", bool(np.allclose(emg, emg8)))
    blob = encode_binary_packet(2000.0, right_imu, emg8)
    ts_b, imu_b, emg_b = decode_binary_packet(blob)
    check("binary: round-trip ts/imu/emg",
          abs(ts_b - 2.0) < 1e-6 and bool(np.allclose(imu_b, right_imu))
          and emg_b is not None and bool(np.allclose(emg_b, emg8)))

    # -- live localhost loop ----------------------------------------------
    rx = UdpReceiver(host="127.0.0.1", left_port=0, right_port=0,
                     max_age_s=0.1, retention_s=2.0)
    no_packets: UdpReceiver | None = None
    rx.start()
    try:
        empty = rx.get_latest_vector(0.5)
        check("empty ring -> zero (20,) float32 vector",
              empty.shape == (VEC_DIM,) and empty.dtype == np.float32
              and bool(np.all(empty == 0.0)) and bool(np.isfinite(empty).all()))

        ok_l = send_simulated_packet(
            rx.left_port, host="127.0.0.1", ts_ms=1000.0,
            imu=left_imu, emg=emg8, fmt="csv",
        )
        ok_r = send_simulated_packet(
            rx.right_port, host="127.0.0.1", ts_ms=1016.0,
            imu=right_imu, fmt="binary",
        )
        check("simulated csv+binary deliverable", ok_l and ok_r)
        _wait_for(rx, "left", 1)
        _wait_for(rx, "right", 1)

        v = rx.get_latest_vector(1.016)
        check("vector shape/dtype/contiguous/finite",
              v.shape == (VEC_DIM,) and v.dtype == np.float32
              and v.flags["C_CONTIGUOUS"] and bool(np.isfinite(v).all()))
        check("nearest join [0:6] left imu",
              bool(np.allclose(v[0:6], left_imu)))
        check("nearest join [6:12] right imu",
              bool(np.allclose(v[6:12], right_imu)))
        check("nearest join [12:20] semg", bool(np.allclose(v[12:20], emg8)))

        # Stale gate: samples farther than max_age_s contribute zeros.
        stale = rx.get_latest_vector(5.0)
        check("stale target (age > max_age_s) -> clean zeros",
              bool(np.all(stale == 0.0)) and bool(np.isfinite(stale).all()))
        stale2 = rx.get_latest_vector(1.05, max_age_s=0.001)
        check("tight max_age leaves both wrists stale", bool(np.all(stale2 == 0.0)))

        # NaN/Inf payloads are sanitized before they reach the model.
        send_simulated_packet(
            rx.left_port, host="127.0.0.1", ts_ms=2000.0,
            imu=(float("nan"), 2.0, 3.0, 4.0, 5.0, float("inf")), fmt="csv",
        )
        _wait_for(rx, "left", 2)
        v2 = rx.get_latest_vector(2.0)
        check("nan/inf sanitized to 0, vector stays finite",
              v2[0] == 0.0 and v2[5] == 0.0 and v2[1] == 2.0
              and bool(np.isfinite(v2).all()))

        # Fusion of pose + sensor blocks via overlay_frame / assemble_104_frame.
        pose: np.ndarray = build_pose84(
            _landmarks(160.0, 240.0), _landmarks(480.0, 240.0)
        )
        full: np.ndarray = assemble_104_frame(pose, v)
        check("fused (104,) float32 finite",
              full.shape == (FRAME_FEATURES,) and full.dtype == np.float32
              and bool(np.isfinite(full).all()))
        check("overlay keeps [0:84] pose", bool(np.all(full[:84] == pose)))
        check("[84:96] == imu [0:12]", bool(np.all(full[84:96] == v[:12])))
        check("[96:104] == semg [12:20]", bool(np.all(full[96:104] == v[12:])))
        base104 = np.zeros(FRAME_FEATURES, dtype=np.float32)
        base104[:BOTH_HANDS_FEATURES] = pose
        check("overlay_frame slicing matches assemble_104_frame",
              np.array_equal(overlay_frame(base104, v), full))

        # Webcam-only fallback: no UDP attachment -> clean zero sensor block.
        fallback: np.ndarray = assemble_104_frame(pose, None)
        check("webcam-only fallback keeps pose",
              bool(np.all(fallback[:84] == pose)))
        check("webcam-only fallback zero-fills [84:104]",
              bool(np.all(fallback[84:104] == 0.0))
              and bool(np.isfinite(fallback).all()))
        no_packets = UdpReceiver(host="127.0.0.1", left_port=0, right_port=0)
        no_packets.start()
        try:
            check("receiver without packets -> all-zero join",
                  bool(np.all(no_packets.get_latest_vector(0.0) == 0.0)))
        finally:
            no_packets.stop()
    finally:
        rx.stop()
    check("receivers stopped cleanly",
          not rx.is_running and not no_packets.is_running)


def main() -> int:
    before = sorted(p.name for p in MODEL_A.iterdir() if p.is_file())
    labels_mtime = LABELS_JSON.stat().st_mtime_ns
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        test_window_assembly(tmp)
        test_handedness_and_zerofill(tmp)
        test_imu_semg_alignment(tmp)
    after = sorted(p.name for p in MODEL_A.iterdir() if p.is_file())
    check("no stray files left in model_a/",
          before == after, f"before {before} after {after}")
    check("labels.json untouched", LABELS_JSON.stat().st_mtime_ns == labels_mtime)
    print(f"\nverify_vision_udp PASSED — {_CHECKED[0]} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
