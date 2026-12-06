"""Step 3 (Model A): live IMU / sEMG bridge — UDP datagrams -> ``[84:104]``.

This is the *sensor front-end bridge* for the wearable Sign Spotter
pipeline: two background UDP listeners (Left wrist on ``5001``, Right
wrist on ``5002`` by default) receive compact IMU/sEMG telemetry from the
wrist boards and park the freshest samples in a thread-safe **ring buffer
with 2.0 s retention**.  ``live_spotter`` frames are 104 floats wide; the
sensor block this module feeds is exactly::

    [0:6]   left wrist  IMU  (ax, ay, az, gx, gy, gz)
    [6:12]  right wrist IMU  (ax, ay, az, gx, gy, gz)
    ------------------------------------------------  <- columns [84:96]
    [12:20] sEMG envelope    (8 channels)
    ------------------------------------------------  <- columns [96:104]

matching ``features.py``'s ``[left_hand(42), right_hand(42), left_imu(6),
right_imu(6), reserved_semg(8)]`` layout (``[96:104]`` is zero-filled when
sEMG is absent or stale, per the dataset contract).

Wire it to a vision frame like this::

    rx = UdpReceiver().start()          # left=5001, right=5002
    pose104 = detections_to_frame(dets, width)   # [84:104] still zero
    vec20   = rx.get_latest_vector(camera_ts_s)  # nearest-sample join
    full104 = overlay_frame(pose104, vec20)      # finite float32 (104,)
    spotter.process_frame(full104, timestamp_s=camera_ts_s)

Datagram formats
----------------
The listener auto-detects the format by peeking at the first four bytes:

* **CSV** – ``timestamp_ms,ax,ay,az,gx,gy,gz[,emg0..emg7]`` (7..15 comma
  separated fields).  sEMG channels beyond the first 8 are ignored; fewer
  than 8 are zero-padded.
* **Packed binary** – ``PACKET_MAGIC`` (``b"IMU1"``) + flags byte
  (bit 0 = sEMG present) + reserved byte + ``float32`` timestamp millis +
  6× ``float32`` IMU + optional 8× ``float32`` sEMG (little-endian).
  :func:`encode_binary_packet` builds this for a sender;
  :func:`send_simulated_packet` can emit either format over localhost.

Threading model
---------------
:class:`UdpReceiver` runs one blocking ``recvfrom`` loop per sensor port
on a small ``ThreadPoolExecutor`` (daemon-friendly, bounded by
``listen_interval_s`` so ``stop()`` joins quickly).  Parsing is fast
(pure NumPy over a handful of floats) so it happens inline in the
listener thread; a slow 30 Hz inference consumer never touches the
network path.  All sample state lives in :class:`SensorRingBuffer`, which
is lock-guarded and evicts entries older than the retention window.

Alignment for ``get_latest_vector(target_ts)``
----------------------------------------------
For each 30 Hz camera frame at ``target_ts`` (seconds, same timebase as
the sensor ``timestamp_ms``), each channel picks its **nearest** stored
sample by ``|sample.ts - target_ts|``.  A channel whose nearest sample is
older than ``max_age_s`` (or absent) contributes a clean zero block —
``get_latest_vector`` always returns a finite ``(20,)`` float32 vector,
so ``live_spotter.process_frame`` never sees NaN/Inf.

Run the headless smoke check (no hardware, no temp files; only NumPy and
the standard library, sending to localhost)::

    python -m model_a.udp_receiver --smoke
"""

from __future__ import annotations

import argparse
import logging
import socket
import struct
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
try:
    from typing import Self  # Python 3.11+
except ImportError:
    from typing_extensions import Self

import numpy as np

from model_a.features import (
    BOTH_HANDS_FEATURES,
    DEFAULT_SEMG_CHANNELS,
    FRAME_FEATURES,
    IMU_FEATURES,
)

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public contract constants
# ---------------------------------------------------------------------------

#: Left wrist listener port (default).
DEFAULT_LEFT_PORT = 5001

#: Right wrist listener port (default).
DEFAULT_RIGHT_PORT = 5002

#: Bind host — ``0.0.0.0`` accepts the wearable over Ethernet/USB on the
#: Jetson; pass ``127.0.0.1`` for localhost-only testing.
DEFAULT_HOST = "0.0.0.0"

#: Ring retention in seconds (keep the newest 2.0 s of telemetry).
DEFAULT_RETENTION_S = 2.0

#: A channel is *stale* when its nearest sample is farther than this from
#: the camera frame timestamp (default 100 ms is generous for 30 Hz video).
DEFAULT_MAX_AGE_S = 0.1

#: Assumed worst-case sensor stream rate used to size the ring when a
#: caller does not provide an explicit capacity.
DEFAULT_MAX_HZ = 200

#: Width of the two-wrist IMU block ``[0:12]`` (columns ``[84:96]``).
VEC_IMU_DIM = IMU_FEATURES

#: Width of the sEMG block ``[12:20]`` (columns ``[96:104]``).
VEC_SEMG_DIM = DEFAULT_SEMG_CHANNELS

#: Full sensor vector width returned by :meth:`UdpReceiver.get_latest_vector`.
VEC_DIM = VEC_IMU_DIM + VEC_SEMG_DIM

#: Packed-binary datagram magic (first four bytes of the payload).
PACKET_MAGIC = b"IMU1"

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_LEFT_PORT",
    "DEFAULT_MAX_AGE_S",
    "DEFAULT_MAX_HZ",
    "DEFAULT_RETENTION_S",
    "DEFAULT_RIGHT_PORT",
    "PACKET_MAGIC",
    "VEC_DIM",
    "VEC_IMU_DIM",
    "VEC_SEMG_DIM",
    "SensorRingBuffer",
    "SensorSample",
    "UdpReceiver",
    "decode_binary_packet",
    "decode_csv_packet",
    "encode_binary_packet",
    "overlay_frame",
    "send_simulated_packet",
]

#: One wrist's IMU width (6: 3 accel + 3 gyro).
_IMU_PER_WRIST = IMU_FEATURES // 2

#: Start of the sensor block inside a ``(104,)`` frame.
_POSE_END = BOTH_HANDS_FEATURES

# -- packed-binary layout ---------------------------------------------------

_BIN_FLAG_HAS_EMG = 0x01
_BIN_HEAD = struct.Struct("<4sBB")  # magic(4), flags(1), reserved(1)
_BIN_TS = struct.Struct("<f")  # timestamp_ms as float32
_BIN_IMU = struct.Struct("<6f")
_BIN_EMG = struct.Struct("<8f")


def _sanitize_vec(values, dim: int) -> np.ndarray:
    """Coerce to a ``(dim,)`` float32 vector with NaN/Inf replaced by 0.0."""
    out = np.asarray(values, dtype=np.float32).reshape(-1)
    if out.shape[0] != dim:
        raise ValueError(f"expected {dim} values, got {out.shape[0]}")
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


def _finite_ts_ms(value) -> float:
    """Validate + convert a millisecond timestamp; reject NaN/Inf."""
    ts = float(value)
    if not np.isfinite(ts):
        raise ValueError(f"non-finite timestamp: {value!r}")
    return ts


# ---------------------------------------------------------------------------
# Datagram codecs
# ---------------------------------------------------------------------------


def decode_csv_packet(data) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Parse a CSV datagram into ``(ts_s, imu6, emg8_or_None)``.

    Format: ``timestamp_ms,ax,ay,az,gx,gy,gz[,emg0..emg7]``.  ``ts`` is
    returned in **seconds**.  sEMG channels are zero-padded/truncated to
    8 and NaN/Inf is sanitized to ``0.0`` up front.

    Raises:
        ValueError: On malformed fields, non-finite timestamps, or fewer
            than 7 fields.
    """
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data)
    fields = [f.strip() for f in text.strip().split(",")]
    if len(fields) < 1 + _IMU_PER_WRIST:
        raise ValueError(
            f"CSV packet needs >= {1 + _IMU_PER_WRIST} fields "
            f"(timestamp_ms + 6 imu), got {len(fields)}"
        )
    ts_ms = _finite_ts_ms(fields[0])
    imu = _sanitize_vec(np.asarray(fields[1 : 1 + _IMU_PER_WRIST], dtype=np.float32),
                        _IMU_PER_WRIST)
    emg: np.ndarray | None = None
    emg_fields = fields[1 + _IMU_PER_WRIST : 1 + _IMU_PER_WRIST + VEC_SEMG_DIM]
    if emg_fields:
        emg = np.zeros(VEC_SEMG_DIM, dtype=np.float32)
        emg[: len(emg_fields)] = _sanitize_vec(
            np.asarray(emg_fields, dtype=np.float32), len(emg_fields)
        )
    return ts_ms / 1000.0, imu, emg


def decode_binary_packet(data: bytes) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Parse the :data:`PACKET_MAGIC` packed-binary datagram.

    Layout: ``magic(4) | flags(1) | reserved(1) | ts_ms f32 | imu 6xf32 |
    [emg 8xf32 if bit 0 of flags]`` (little-endian).  Extra trailing bytes
    are tolerated so senders may pad to a fixed frame size.

    Raises:
        ValueError: On a bad magic, truncation, or non-finite timestamp.
    """
    if data[:4] != PACKET_MAGIC:
        raise ValueError(f"bad binary magic: {data[:4]!r}")
    try:
        _, flags, _ = _BIN_HEAD.unpack_from(data, 0)
        off = _BIN_HEAD.size
        (ts_ms,) = _BIN_TS.unpack_from(data, off)
        off += _BIN_TS.size
        imu = _sanitize_vec(_BIN_IMU.unpack_from(data, off), _IMU_PER_WRIST)
        off += _BIN_IMU.size
        emg: np.ndarray | None = None
        if flags & _BIN_FLAG_HAS_EMG:
            emg = _sanitize_vec(_BIN_EMG.unpack_from(data, off), VEC_SEMG_DIM)
    except struct.error as exc:  # truncation / offset overrun
        raise ValueError(f"truncated binary packet: {exc}") from exc
    if not np.isfinite(ts_ms):
        raise ValueError(f"non-finite binary timestamp: {ts_ms}")
    return _finite_ts_ms(ts_ms) / 1000.0, imu, emg


def encode_binary_packet(ts_ms: float, imu, emg=None, *, validate: bool = True) -> bytes:
    """Build a :data:`PACKET_MAGIC` binary datagram (inverse of
    :func:`decode_binary_packet`).

    Args:
        ts_ms (float): Sensor timestamp in milliseconds.
        imu (sequence): 6 values ``(ax, ay, az, gx, gy, gz)``.
        emg (sequence | None): Optional 8 sEMG envelope values.

    Returns:
        bytes: Ready-to-send packed datagram.
    """
    imu_vec = np.asarray(imu, dtype=np.float32).reshape(-1)
    if imu_vec.shape[0] != _IMU_PER_WRIST:
        raise ValueError(f"imu must have {_IMU_PER_WRIST} values, got {imu_vec.shape}")
    flags = _BIN_FLAG_HAS_EMG if emg is not None else 0
    payload = _BIN_HEAD.pack(PACKET_MAGIC, flags, 0)
    payload += _BIN_TS.pack(_finite_ts_ms(ts_ms))
    payload += _BIN_IMU.pack(*imu_vec.tolist())
    if emg is not None:
        emg_vec = np.asarray(emg, dtype=np.float32).reshape(-1)
        if emg_vec.shape[0] != VEC_SEMG_DIM:
            raise ValueError(f"emg must have {VEC_SEMG_DIM} values, got {emg_vec.shape}")
        payload += _BIN_EMG.pack(*emg_vec.tolist())
    if validate:
        # Round-trip so callers (and tests) always ship decodable packets.
        decode_binary_packet(payload)
    return payload


# ---------------------------------------------------------------------------
# Thread-safe ring buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorSample:
    """One parsed telemetry sample stored in a :class:`SensorRingBuffer`."""

    #: Sample timestamp in seconds (sensor timebase; ``timestamp_ms / 1000``).
    ts_s: float
    #: ``(6,)`` float32 IMU ``(ax, ay, az, gx, gy, gz)`` — always finite.
    imu: np.ndarray | None
    #: ``(8,)`` float32 sEMG envelope — always finite, or ``None`` when the
    #: datagram carried no sEMG payload.
    emg: np.ndarray | None
    #: ``time.monotonic()`` when the datagram landed (introspection only).
    received_s: float


class SensorRingBuffer:
    """Thread-safe fixed-retention ring of :class:`SensorSample`s.

    Holds at most ``capacity`` samples and additionally evicts anything
    older than ``retention_s`` relative to the newest stored timestamp, so
    the buffer always represents the *last ~2 seconds* of telemetry
    regardless of the sensor's clock base.  Samples are expected to arrive
    in approximately timestamp order (per-wrist UDP streams are monotonic
    in practice); non-monotonic packets are kept but alignment uses the
    plain timestamp distance.
    """

    def __init__(self, capacity: int, retention_s: float = DEFAULT_RETENTION_S) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.retention_s = float(retention_s)
        self._lock = threading.Lock()
        self._samples: deque[SensorSample] = deque(maxlen=self.capacity)
        self._dropped_oldest = 0
        self._latest_ts: float | None = None

    # -- producer ---------------------------------------------------------

    def store(self, ts_s: float, imu=None, emg=None) -> None:
        """Insert one sample, evicting anything outside the retention."""
        sample = SensorSample(float(ts_s), imu, emg, time.monotonic())
        with self._lock:
            if len(self._samples) >= self.capacity:
                self._dropped_oldest += 1  # deque will evict the oldest
            self._samples.append(sample)
            self._latest_ts = (
                sample.ts_s
                if self._latest_ts is None
                else max(self._latest_ts, sample.ts_s)
            )
            self._evict_locked()

    # -- consumer ---------------------------------------------------------

    def nearest(self, target_ts: float, max_age_s: float) -> SensorSample | None:
        """Return the sample closest to ``target_ts`` within ``max_age_s``.

        ``None`` when the ring is empty or every sample is stale
        (``abs(ts - target_ts) > max_age_s``).
        """
        with self._lock:
            self._evict_locked()
            best: tuple[float, SensorSample] | None = None
            for s in self._samples:
                dt = abs(s.ts_s - target_ts)
                if dt <= max_age_s and (best is None or dt < best[0]):
                    best = (dt, s)
            return best[1] if best is not None else None

    def snapshot(self) -> list[SensorSample]:
        """Copy of the buffered samples (newest last) under the lock."""
        with self._lock:
            return list(self._samples)

    def oldest_ts(self) -> float | None:
        with self._lock:
            return self._samples[0].ts_s if self._samples else None

    # -- introspection ----------------------------------------------------

    def _evict_locked(self) -> None:
        """Drop samples older than ``newest - retention_s`` (assumes lock)."""
        if self._latest_ts is None:
            return
        floor = self._latest_ts - self.retention_s
        while self._samples and self._samples[0].ts_s < floor:
            self._samples.popleft()

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    @property
    def dropped_oldest(self) -> int:
        return self._dropped_oldest

    @property
    def latest_ts(self) -> float | None:
        with self._lock:
            return self._latest_ts

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._latest_ts = None


# ---------------------------------------------------------------------------
# UDP receiver (listener thread pool)
# ---------------------------------------------------------------------------


@dataclass
class _RoleStats:
    """Per-wrist listener counters (guarded by ``UdpReceiver._stats_lock``)."""

    packets: int = 0
    bytes: int = 0
    parse_errors: int = 0
    io_errors: int = 0
    last_ts_s: float | None = None


class UdpReceiver:
    """Background UDP listener pool feeding per-wrist ring buffers.

    One blocking ``recvfrom`` loop per sensor port runs on a
    ``ThreadPoolExecutor``; datagrams are auto-decoded (CSV or packed
    binary) and stored into the left/right :class:`SensorRingBuffer`s.
    The consumer-facing :meth:`get_latest_vector` is non-blocking and reads
    only the rings.

    Args:
        left_port (int): Left wrist listen port (default 5001). ``0``
            binds an ephemeral port (handy for tests).
        right_port (int): Right wrist listen port (default 5002).
        host (str): Bind address; default ``0.0.0.0`` (Jetson deployment),
            pass ``127.0.0.1`` for localhost-only testing.
        retention_s (float): Ring retention in seconds (default 2.0).
        max_age_s (float): Nearest-sample staleness gate used by
            :meth:`get_latest_vector` (default 0.1).
        max_hz (float): Assumed worst-case per-wrist stream rate used to
            size the ring when ``capacity`` is not given.
        capacity (int | None): Explicit per-wrist ring capacity; defaults
            to ``round(retention_s * max_hz)``.
        listen_interval_s (float): ``recvfrom`` timeout — bounds how long
            :meth:`stop` can take to join the listener threads.
    """

    def __init__(
        self,
        left_port: int = DEFAULT_LEFT_PORT,
        right_port: int = DEFAULT_RIGHT_PORT,
        host: str = DEFAULT_HOST,
        retention_s: float = DEFAULT_RETENTION_S,
        max_age_s: float = DEFAULT_MAX_AGE_S,
        max_hz: float = DEFAULT_MAX_HZ,
        capacity: int | None = None,
        listen_interval_s: float = 0.25,
        name: str = "udp-sensors",
    ) -> None:
        self.left_port = left_port
        self.right_port = right_port
        self.host = host
        self.retention_s = retention_s
        self.max_age_s = max_age_s
        self.listen_interval_s = listen_interval_s
        self.name = name
        self.capacity = (
            max(1, round(self.retention_s * max_hz))
            if capacity is None
            else int(capacity)
        )

        self._rings = {
            role: SensorRingBuffer(self.capacity, self.retention_s)
            for role in ("left", "right")
        }
        self._stop = threading.Event()
        self._socks: dict[str, socket.socket] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future[None]] = []
        self._stats_lock = threading.Lock()
        self._stats: dict[str, _RoleStats] = {
            "left": _RoleStats(),
            "right": _RoleStats(),
        }

    # -- lifecycle --------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._executor is not None and not self._stop.is_set()

    @property
    def ports(self) -> dict[str, int]:
        """Actual bound ports (useful after ``port=0`` in tests)."""
        return {"left": self.left_port, "right": self.right_port}

    def start(self) -> UdpReceiver:
        """Bind the sockets and launch the listener threads (idempotent)."""
        if self._executor is not None:
            return self
        opened: list[socket.socket] = []
        try:
            for role, port in (("left", self.left_port), ("right", self.right_port)):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, port))
                opened.append(sock)
                self._socks[role] = sock
                if role == "left":
                    self.left_port = int(sock.getsockname()[1])
                else:
                    self.right_port = int(sock.getsockname()[1])
        except OSError:
            for sock in opened:
                try:
                    sock.close()
                except OSError:
                    pass
            self._socks.clear()
            raise

        self._stop.clear()
        self._executor = ThreadPoolExecutor(
            max_workers=len(self._socks), thread_name_prefix="udp-listener"
        )
        for role, sock in self._socks.items():
            self._futures.append(self._executor.submit(self._listen_loop, role, sock))
        _log.debug("%s listening on left=%s:%d right=%s:%d retention=%.2fs",
                   self.name, self.host, self.left_port,
                   self.host, self.right_port, self.retention_s)
        return self

    def stop(self, join_timeout: float = 2.0) -> None:
        """Signal shutdown, close the sockets, and join the listeners."""
        self._stop.set()
        for sock in self._socks.values():
            try:
                sock.close()
            except OSError:
                pass
        executor = self._executor
        if executor is not None:
            deadline = time.monotonic() + join_timeout
            for fut in self._futures:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    _ = fut.result(timeout=remaining)
                except TimeoutError:
                    break  # give remaining workers a beat, then detach
            executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None
        self._futures = []
        self._socks = {}

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # -- listener internals -----------------------------------------------

    def _listen_loop(self, role: str, sock: socket.socket) -> None:
        """Blocking ``recvfrom`` loop for one wrist socket (daemon worker)."""
        sock.settimeout(self.listen_interval_s)
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(65535)
            except TimeoutError:
                continue  # wake up and re-check the stop flag
            except OSError:
                if self._stop.is_set():
                    break  # socket closed by stop()
                with self._stats_lock:
                    self._stats[role].io_errors += 1
                continue
            self._handle_datagram(role, data, addr)

    def _handle_datagram(self, role: str, data: bytes, addr) -> None:
        """Decode one datagram and park it into the role's ring buffer."""
        try:
            ts_s, imu, emg = self._decode(data)
        except ValueError as exc:
            with self._stats_lock:
                self._stats[role].parse_errors += 1
            if _log.isEnabledFor(logging.DEBUG):
                _log.debug("%s bad datagram from %s: %s", role, addr, exc)
            return
        self._rings[role].store(ts_s, imu, emg)
        with self._stats_lock:
            stats = self._stats[role]
            stats.packets += 1
            stats.bytes += len(data)
            stats.last_ts_s = ts_s

    def _decode(self, data: bytes) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Auto-detect CSV vs packed binary from the magic prefix."""
        if data[:4] == PACKET_MAGIC:
            return decode_binary_packet(data)
        return decode_csv_packet(data)

    # -- consumer API -----------------------------------------------------

    def get_latest_vector(
        self, target_ts: float, max_age_s: float | None = None
    ) -> np.ndarray:
        """Nearest-sample aligned ``(20,)`` float32 sensor vector.

        Returns ``[left_imu(6), right_imu(6), semg(8)]``:
        ``[0:12]`` maps to frame columns ``[84:96]`` and ``[12:20]`` to
        ``[96:104]``.  Each channel independently picks its nearest sample
        to ``target_ts``; channels with no sample within ``max_age_s``
        (or with a non-finite payload) contribute zeros.  The result is
        always finite and C-contiguous.

        Args:
            target_ts (float): Camera frame timestamp in seconds (same
                timebase as the sensor ``timestamp_ms``), e.g. for 30 Hz
                frames ``frame_idx / 30.0``.
            max_age_s (float | None): Staleness gate; defaults to the
                receiver's ``max_age_s``.

        Returns:
            np.ndarray: ``(20,)`` float32 vector.
        """
        max_age = self.max_age_s if max_age_s is None else float(max_age_s)
        vec = np.zeros(VEC_DIM, dtype=np.float32)

        left = self._rings["left"].nearest(target_ts, max_age)
        right = self._rings["right"].nearest(target_ts, max_age)
        if left is not None and left.imu is not None:
            vec[0:_IMU_PER_WRIST] = left.imu
        if right is not None and right.imu is not None:
            vec[_IMU_PER_WRIST:VEC_IMU_DIM] = right.imu

        emg = self._nearest_emg(target_ts, max_age)
        if emg is not None:
            vec[VEC_IMU_DIM:] = emg

        return np.ascontiguousarray(
            np.where(np.isfinite(vec), vec, 0.0).astype(np.float32)
        )

    def _nearest_emg(self, target_ts: float, max_age_s: float) -> np.ndarray | None:
        """Nearest sEMG envelope across both wrists (either port may carry it)."""
        best_dt = float("inf")
        best: np.ndarray | None = None
        for role in ("left", "right"):
            for s in self._rings[role].snapshot():
                if s.emg is None:
                    continue
                dt = abs(s.ts_s - target_ts)
                if dt <= max_age_s and dt < best_dt:
                    best_dt = dt
                    best = s.emg
        return best

    # -- reporting --------------------------------------------------------

    def stats(self) -> dict:
        """Per-wrist counters, ring fill, and drop counts."""
        with self._stats_lock:
            out = {
                "running": self.is_running,
                "retention_s": self.retention_s,
                "max_age_s": self.max_age_s,
                "capacity": self.capacity,
            }
            for role in ("left", "right"):
                st = self._stats[role]
                ring = self._rings[role]
                out[role] = {
                    "packets": st.packets,
                    "bytes": st.bytes,
                    "parse_errors": st.parse_errors,
                    "io_errors": st.io_errors,
                    "last_ts_s": st.last_ts_s,
                    "samples": len(ring),
                    "dropped_oldest": int(ring.dropped_oldest),
                }
        return out


def overlay_frame(frame, sensor_vec: np.ndarray) -> np.ndarray:
    """Overlay a ``(20,)`` sensor vector onto a ``(104,)`` feature frame.

    Writes ``[84:96]`` from ``sensor_vec[0:12]`` (left+right IMU) and
    ``[96:104]`` from ``sensor_vec[12:20]`` (sEMG), leaving the pose block
    ``[0:84]`` untouched.  Returns a fresh finite float32 copy.

    Args:
        frame: ``(FRAME_FEATURES,)`` frame (e.g. from
            ``vision_producer.detections_to_frame``).
        sensor_vec: ``(VEC_DIM,)`` vector from
            :meth:`UdpReceiver.get_latest_vector`.

    Returns:
        np.ndarray: ``(104,)`` float32 frame, fully finite.
    """
    base = np.asarray(frame, dtype=np.float32).reshape(-1)
    if base.shape[0] != FRAME_FEATURES:
        raise ValueError(
            f"frame must be ({FRAME_FEATURES},), got {base.shape}"
        )
    vec = np.asarray(sensor_vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] != VEC_DIM:
        raise ValueError(f"sensor_vec must be ({VEC_DIM},), got {vec.shape}")
    out = base.copy()
    out[_POSE_END : _POSE_END + VEC_IMU_DIM] = vec[:VEC_IMU_DIM]
    out[_POSE_END + VEC_IMU_DIM : _POSE_END + VEC_DIM] = vec[VEC_IMU_DIM:]
    return np.ascontiguousarray(
        np.where(np.isfinite(out), out, 0.0).astype(np.float32)
    )


# ---------------------------------------------------------------------------
# Simulated sender (localhost testing without hardware)
# ---------------------------------------------------------------------------


def send_simulated_packet(
    port: int,
    host: str = "127.0.0.1",
    ts_ms: float | None = None,
    imu=None,
    emg=None,
    fmt: str = "csv",
) -> bool:
    """Send one simulated wrist datagram over UDP (no hardware needed).

    Args:
        port (int): Destination port (``receiver.left_port`` / ``.right_port``).
        host (str): Destination host (default loopback).
        ts_ms (float | None): Sensor timestamp in milliseconds; defaults
            to ``time.time() * 1000`` so simulated streams advance in
            wall-clock time.
        imu (sequence | None): 6 values ``(ax, ay, az, gx, gy, gz)``;
            defaults to an all-zero reading.
        emg (sequence | None): Optional 8 sEMG values.
        fmt (str): ``"csv"`` (default) or ``"binary"``.

    Returns:
        bool: True when the datagram was handed to the OS socket, False
        on an ``OSError`` (e.g. nothing listening).
    """
    imu_vec = np.asarray(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if imu is None else imu,
        dtype=np.float32,
    ).reshape(-1)
    if imu_vec.shape[0] != _IMU_PER_WRIST:
        raise ValueError(
            f"imu must have {_IMU_PER_WRIST} values, got {imu_vec.shape[0]}"
        )
    if emg is not None:
        emg_vec = np.asarray(emg, dtype=np.float32).reshape(-1)
        if emg_vec.shape[0] != VEC_SEMG_DIM:
            raise ValueError(
                f"emg must have {VEC_SEMG_DIM} values, got {emg_vec.shape[0]}"
            )
        emg = emg_vec.tolist()
    ts_ms = time.time() * 1000.0 if ts_ms is None else _finite_ts_ms(ts_ms)

    if fmt == "binary":
        payload = encode_binary_packet(ts_ms, imu_vec.tolist(), emg)
    elif fmt == "csv":
        fields = [repr(float(ts_ms))] + [repr(float(v)) for v in imu_vec.tolist()]
        if emg is not None:
            fields += [repr(float(v)) for v in emg]
        payload = ",".join(fields).encode("utf-8")
    else:
        raise ValueError(f"fmt must be 'csv' or 'binary', got {fmt!r}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(payload, (host, port))
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# CLI / headless smoke check
# ---------------------------------------------------------------------------


def _run_smoke() -> dict:
    """Headless smoke: layout summary, parsers, and a live localhost loop.

    Uses only NumPy + the standard library — no cameras, no model weights,
    no hardware, and it writes no files.
    """

    def check(name: str, cond: object) -> None:
        assert cond, name
        print(f"  PASS {name}")

    print("[smoke] import ok: model_a.udp_receiver")
    print("[layout] [84:96] = left_imu(6: ax,ay,az,gx,gy,gz) + "
          "right_imu(6) -> sensor vec [0:12]")
    print("[layout] [96:104] = semg(8, zero-filled when absent/stale) -> "
          "sensor vec [12:20]")
    print("[layout] get_latest_vector = (20,) float32 nearest-sample join; "
          "stale if age > 0.10 s; ring retention 2.00 s")

    # -- parsers (no sockets needed) --------------------------------------
    ts, imu, emg = decode_csv_packet(
        b"1000.0,1,2,3,4,5,6,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8\n"
    )
    check("csv: ts_s == 1.000", abs(ts - 1.000) < 1e-9)
    check("csv: imu(6) acc=xyz gyro=xyz", bool(np.allclose(imu, [1, 2, 3, 4, 5, 6])))
    assert emg is not None
    check("csv: emg(8) round-trip", bool(np.allclose(emg, np.arange(8) * 0.1 + 0.1)))
    ts, imu, emg = decode_csv_packet(b"2000,1,2,3,4,5,6")  # IMU-only
    check("csv: imu-only -> emg None", emg is None and abs(ts - 2.0) < 1e-9)
    try:
        decode_csv_packet(b"1,2,3")
        raise AssertionError("short csv did not raise")
    except ValueError:
        check("csv: too few fields raises", True)
    try:
        decode_csv_packet(b"nan,1,2,3,4,5,6")
        raise AssertionError("nan ts did not raise")
    except ValueError:
        check("csv: non-finite timestamp raises", True)

    blob = encode_binary_packet(1234.5, [1, 2, 3, 4, 5, 6], list(np.arange(8)))
    ts, imu, emg = decode_binary_packet(blob)
    assert emg is not None
    check("binary: round-trip ts/imu/emg",
          abs(ts - 1.2345) < 1e-6 and bool(np.allclose(imu, [1, 2, 3, 4, 5, 6]))
          and bool(np.allclose(emg, np.arange(8))))
    check("binary: magically detected by sniff", blob[:4] == PACKET_MAGIC)
    try:
        decode_binary_packet(b"NOPE" + b"\x00" * 32)
        raise AssertionError("bad magic did not raise")
    except ValueError:
        check("binary: bad magic raises", True)

    # -- live localhost loop (ephemeral ports, no temp files) -------------
    rx = UdpReceiver(host="127.0.0.1", left_port=0, right_port=0,
                     max_age_s=0.1, retention_s=2.0)
    rx.start()
    try:
        check("empty ring -> all-zero (20,)",
              rx.get_latest_vector(0.5).shape == (VEC_DIM,)
              and np.all(rx.get_latest_vector(0.5) == 0.0))

        ok_l = send_simulated_packet(
            rx.left_port, host="127.0.0.1", ts_ms=1000.0,
            imu=(1, 2, 3, 4, 5, 6), emg=list(np.arange(8) * 0.1 + 0.1),
            fmt="csv",
        )
        ok_r = send_simulated_packet(
            rx.right_port, host="127.0.0.1", ts_ms=1016.0,
            imu=(10, 11, 12, 13, 14, 15), fmt="binary",
        )
        check("simulated csv+binary sent", ok_l and ok_r)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            st = rx.stats()
            if st["left"]["packets"] >= 1 and st["right"]["packets"] >= 1:
                break
            time.sleep(0.005)

        v = rx.get_latest_vector(1.016)
        check("vector shape/dtype/finite",
              v.shape == (VEC_DIM,) and v.dtype == np.float32
              and np.isfinite(v).all() and v.flags["C_CONTIGUOUS"])
        check("nearest join: left imu [0:6]",
              bool(np.allclose(v[0:6], [1, 2, 3, 4, 5, 6])))
        check("nearest join: right imu [6:12]",
              bool(np.allclose(v[6:12], [10, 11, 12, 13, 14, 15])))
        check("nearest join: emg [12:20]",
              bool(np.allclose(v[12:20], np.arange(8) * 0.1 + 0.1)))

        stale = rx.get_latest_vector(5.0)
        check("stale target -> clean zeros",
              bool(np.all(stale == 0.0)) and bool(np.isfinite(stale).all()))

        # NaN/Inf payload sanitized before it can reach the model.
        send_simulated_packet(
            rx.left_port, host="127.0.0.1", ts_ms=2000.0,
            imu=(float("nan"), 2, 3, 4, 5, float("inf")), fmt="csv",
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if rx.stats()["left"]["packets"] >= 2:
                break
            time.sleep(0.005)
        v2 = rx.get_latest_vector(2.0)
        check("nan/inf sanitized to 0 and finite",
              v2[0] == 0.0 and v2[5] == 0.0 and bool(v2[1] == 2.0)
              and bool(np.isfinite(v2).all()))

        # overlay_frame wiring matches the [84:96]/[96:104] contract.
        pose = np.zeros(FRAME_FEATURES, dtype=np.float32)
        pose[:BOTH_HANDS_FEATURES] = 1.0  # pretend hands are present
        full = overlay_frame(pose, v)
        check("overlay keeps [0:84] pose", bool(np.all(full[:BOTH_HANDS_FEATURES] == 1.0)))
        check("overlay writes [84:96] imu", bool(np.allclose(full[84:96], v[:12])))
        check("overlay writes [96:104] semg", bool(np.allclose(full[96:104], v[12:])))
        check("overlay output finite (104,) float32",
              full.shape == (104,) and full.dtype == np.float32
              and bool(np.isfinite(full).all()))
    finally:
        rx.stop()

    st = rx.stats()
    print(f"[smoke] live loop: {int(st['left']['packets'])} left, "
          f"{int(st['right']['packets'])} right packet(s), "
          f"parse_errors={int(st['left']['parse_errors']) + int(st['right']['parse_errors'])}")
    print("[smoke] PASS — no temp files written")
    return {
        "import_ok": True,
        "vec_shape": list(v.shape),
        "frame_shape": list(full.shape),
        "left_packets": int(st["left"]["packets"]),
        "right_packets": int(st["right"]["packets"]),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 3 (Model A) IMU/sEMG UDP bridge: wrist telemetry "
                    "-> [84:96] IMU + [96:104] sEMG for the Sign Spotter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Print the features.py [84:96]/[96:104] layout summary and run "
             "the headless localhost smoke check — no hardware, no temp files.",
    )
    parser.add_argument("--left-port", type=int, default=DEFAULT_LEFT_PORT,
                        help="Left wrist UDP listen port (0 = ephemeral).")
    parser.add_argument("--right-port", type=int, default=DEFAULT_RIGHT_PORT,
                        help="Right wrist UDP listen port (0 = ephemeral).")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST,
                        help="Bind address; use 127.0.0.1 for localhost only.")
    parser.add_argument("--retention-s", type=float, default=DEFAULT_RETENTION_S,
                        help="Ring buffer retention in seconds.")
    parser.add_argument("--max-age-s", type=float, default=DEFAULT_MAX_AGE_S,
                        help="Nearest-sample staleness gate in seconds.")
    parser.add_argument("--max-hz", type=float, default=DEFAULT_MAX_HZ,
                        help="Worst-case per-wrist rate used to size the ring.")
    parser.add_argument("--watch-s", type=float, default=1.0,
                        help="Live-mode stats print interval in seconds.")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _run_live(args) -> dict:
    """Listen on the configured ports and print per-wrist stats."""
    rx = UdpReceiver(
        left_port=args.left_port,
        right_port=args.right_port,
        host=args.host,
        retention_s=args.retention_s,
        max_age_s=args.max_age_s,
        max_hz=args.max_hz,
    )
    rx.start()
    print(f"[udp      ] left={rx.host}:{rx.left_port} "
          f"right={rx.host}:{rx.right_port} "
          f"retention={rx.retention_s:.2f}s max_age={rx.max_age_s:.2f}s")
    try:
        while rx.is_running:
            st = rx.stats()
            l, r = st["left"], st["right"]
            print(
                f"[udp      ] packets L={int(l['packets']):5d} "
                f"R={int(r['packets']):5d} errs={int(l['parse_errors']) + int(r['parse_errors']):3d} "
                f"last_ts L={l['last_ts_s']!s:>8} R={r['last_ts_s']!s:>8} "
                f"samples L={int(l['samples']):3d} R={int(r['samples']):3d}"
            )
            time.sleep(args.watch_s)
    except KeyboardInterrupt:
        print("[udp      ] interrupted")
    finally:
        rx.stop()
    return rx.stats()


def main(argv=None) -> dict:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if args.smoke:
        return _run_smoke()
    return _run_live(args)


if __name__ == "__main__":
    main()
