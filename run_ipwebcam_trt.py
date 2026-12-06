from __future__ import annotations
import subprocess

import argparse
import ctypes
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

from live_pipeline import assemble_104_frame, sensor_available
from model_a.live_spotter import LiveSpotter, SpotterConfig
from model_a.udp_receiver import UdpReceiver, decode_csv_packet
from model_a.vision_producer import FrameCapture, HandDetection, VisionProducer
from model_b.asr_context import (
    ASRContextBuffer,
    DEFAULT_SAMPLE_RATE,
    SpeechStreamSegmenter,
    WhisperCppConfig,
    WhisperCppRunner,
)
from model_b.tts_output import TTSOutput

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMalloc.restype = ctypes.c_int
cudart.cudaFree.argtypes = [ctypes.c_void_p]
cudart.cudaFree.restype = ctypes.c_int
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
cudart.cudaMemcpy.restype = ctypes.c_int
cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
cudart.cudaStreamCreate.restype = ctypes.c_int
cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
cudart.cudaStreamSynchronize.restype = ctypes.c_int
cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
cudart.cudaStreamDestroy.restype = ctypes.c_int

H2D, D2H = 1, 2


def _check_cuda(err: int, msg: str) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA error {err}: {msg}")


class TrtPoseDetector:
    """Direct TensorRT FP16 detector using libcudart via ctypes (no torch.cuda required)."""

    def __init__(self, engine_path: str | Path, conf_thres: float = 0.25) -> None:
        self.conf_thres = float(conf_thres)
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.engine = engine
        self.ctx = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.in_shape = tuple(int(x) for x in self.engine.get_tensor_shape(self.in_name))
        self.out_shape = tuple(int(x) for x in self.engine.get_tensor_shape(self.out_name))
        self.in_nbytes = int(np.prod(self.in_shape)) * 4
        self.out_nbytes = int(np.prod(self.out_shape)) * 4

        self.d_in = ctypes.c_void_p()
        self.d_out = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()
        _check_cuda(cudart.cudaMalloc(ctypes.byref(self.d_in), self.in_nbytes), "cudaMalloc input")
        _check_cuda(cudart.cudaMalloc(ctypes.byref(self.d_out), self.out_nbytes), "cudaMalloc output")
        _check_cuda(cudart.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")

        self.ctx.set_tensor_address(self.in_name, self.d_in.value)
        self.ctx.set_tensor_address(self.out_name, self.d_out.value)
        self.out_host = np.empty(self.out_shape, dtype=np.float32)

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        h, w = frame_bgr.shape[:2]
        in_h, in_w = self.in_shape[2], self.in_shape[3]
        resized = cv2.resize(frame_bgr, (in_w, in_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)

        _check_cuda(
            cudart.cudaMemcpy(self.d_in, inp.ctypes.data_as(ctypes.c_void_p), self.in_nbytes, H2D),
            "H2D copy",
        )
        self.ctx.execute_async_v3(self.stream.value)
        _check_cuda(
            cudart.cudaMemcpy(self.out_host.ctypes.data_as(ctypes.c_void_p), self.d_out, self.out_nbytes, D2H),
            "D2H copy",
        )
        _check_cuda(cudart.cudaStreamSynchronize(self.stream.value), "stream sync")

        pred = self.out_host[0]  # (68, 2100): [cx, cy, bw, bh, score, 21*3 kpts]
        num_channels, num_anchors = pred.shape
        if num_channels < 68 or num_anchors == 0:
            return []

        scores = pred[4]
        keep_mask = scores >= self.conf_thres
        if not np.any(keep_mask):
            return []

        cand_indices = np.flatnonzero(keep_mask)
        cand_scores = scores[cand_indices]
        order = np.argsort(-cand_scores)
        cand_indices = cand_indices[order]
        cand_scores = cand_scores[order]

        cx = pred[0, cand_indices]
        cy = pred[1, cand_indices]
        bw = pred[2, cand_indices]
        bh = pred[3, cand_indices]
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh
        x2 = cx + 0.5 * bw
        y2 = cy + 0.5 * bh
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        iou_thres = 0.45
        max_hands = 2
        selected: list[int] = []
        suppressed = np.zeros(len(cand_indices), dtype=bool)
        for i in range(len(cand_indices)):
            if suppressed[i]:
                continue
            selected.append(i)
            if len(selected) >= max_hands:
                break
            xx1 = np.maximum(x1[i], x1[i + 1 :])
            yy1 = np.maximum(y1[i], y1[i + 1 :])
            xx2 = np.minimum(x2[i], x2[i + 1 :])
            yy2 = np.minimum(y2[i], y2[i + 1 :])
            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h
            union = np.maximum(areas[i] + areas[i + 1 :] - inter, 1e-6)
            iou = inter / union
            suppressed[i + 1 :][iou > iou_thres] = True

        sx = float(w) / float(in_w)
        sy = float(h) / float(in_h)
        detections: list[HandDetection] = []
        for idx_pos in selected:
            anchor_idx = int(cand_indices[idx_pos])
            kpts21 = pred[5:68, anchor_idx].reshape(21, 3).astype(np.float32, copy=True)
            kpts21[:, 0] = kpts21[:, 0] * sx
            kpts21[:, 1] = kpts21[:, 1] * sy
            bbox = (
                float(x1[idx_pos] * sx),
                float(y1[idx_pos] * sy),
                float(x2[idx_pos] * sx),
                float(y2[idx_pos] * sy),
            )
            detections.append(
                HandDetection(
                    keypoints_xyv=kpts21,
                    conf=float(cand_scores[idx_pos]),
                    handedness="unknown",
                    bbox_xyxy=bbox,
                    cls=0,
                )
            )
        return detections

    def close(self) -> None:
        cudart.cudaStreamDestroy(self.stream)
        cudart.cudaFree(self.d_in)
        cudart.cudaFree(self.d_out)



def wait_for_demo_ready(
    vp: VisionProducer,
    rx_aligned: UdpReceiver,
    *,
    llm_url: str = "",
    require_imu: bool = False,
    timeout_s: float = 5.0,
) -> dict[str, bool]:
    """Block briefly until camera (and optional dependencies) respond, with a hard timeout."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    cam_ready = False
    imu_ready = False

    while time.monotonic() < deadline:
        now_s = time.monotonic()
        if not cam_ready:
            pose104 = vp.produce_once(timeout=0.25)
            if pose104 is not None:
                cam_ready = True
        if not imu_ready and sensor_available(rx_aligned, now_s):
            imu_ready = True
        if cam_ready and (imu_ready or not require_imu):
            break
        time.sleep(0.05)

    llm_ready = False
    if llm_url:
        for check_path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{llm_url.rstrip('/')}{check_path}", method="GET")
                with urllib.request.urlopen(req, timeout=0.5) as resp:
                    if 200 <= resp.status < 300:
                        llm_ready = True
                        break
            except Exception:
                continue

    status = {"camera": cam_ready, "imu": imu_ready, "llm": llm_ready}
    print(f"[ready] camera={cam_ready} imu={imu_ready} llm={llm_ready}")
    return status


def translate_glosses(url: str, glosses: list[str]) -> str:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "model_b",
                "messages": [
                    {
                        "role": "system",
                        "content": "Convert sign glosses into a short natural spoken English sentence. Output only the spoken sentence.",
                    },
                    {"role": "user", "content": f"Glosses: {' '.join(glosses)}"},
                ],
                "max_tokens": 48,
                "temperature": 0.0,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode())
        return (data["choices"][0]["message"].get("content") or "").strip()




class IpWebcamAudioStream:
    """Streams IP Webcam WAV audio via ffmpeg into 16kHz mono s16le chunks for ASRContextBuffer."""

    def __init__(
        self,
        audio_url: str,
        asr_buffer: ASRContextBuffer,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_samples: int = 512,
    ) -> None:
        self.audio_url = audio_url
        self.asr_buffer = asr_buffer
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self._chunk_bytes = self.chunk_samples * 2
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self.bytes_read = 0
        self.chunks_fed = 0

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def start(self) -> "IpWebcamAudioStream":
        if self._proc is not None:
            return self
        self._stop.clear()
        self._proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                self.audio_url,
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return self

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        while not self._stop.is_set():
            data = proc.stdout.read(self._chunk_bytes)
            if not data:
                break
            self.bytes_read += len(data)
            if self._paused.is_set():
                continue
            self.chunks_fed += 1
            try:
                self.asr_buffer.feed_audio(data, sample_rate=self.sample_rate)
            except Exception as exc:
                print(f"[audio] feed error: {exc}")

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            self.asr_buffer.flush_audio(sample_rate=self.sample_rate)
        except Exception:
            pass




def send_tts_to_ipwebcam(
    pcm_16k: bytes,
    base_url: str,
    audio_stream: IpWebcamAudioStream | None = None,
    in_sample_rate: int = 16000,
    out_sample_rate: int = 44100,
    tail_guard_s: float = 0.35,
) -> bool:
    """Resample 16kHz mono s16le PCM to 44.1kHz and POST to IP Webcam two-way audio."""
    if not pcm_16k:
        return False
    res = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(in_sample_rate),
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(out_sample_rate),
            "pipe:1",
        ],
        input=pcm_16k,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    pcm_44k = res.stdout
    if not pcm_44k:
        return False

    duration_s = len(pcm_44k) / float(out_sample_rate * 2)
    root = base_url.rstrip("/")
    if audio_stream is not None:
        audio_stream.pause()
    try:
        for route, ctype, payload in (
            ("/audio/upload", "application/octet-stream", pcm_44k),
            ("/audioin.wav", "audio/wav", _wrap_wav(pcm_44k, out_sample_rate)),
        ):
            req = urllib.request.Request(
                f"{root}{route}",
                data=payload,
                headers={"Content-Type": ctype},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if 200 <= resp.status < 300:
                        time.sleep(min(duration_s + tail_guard_s, 8.0))
                        return True
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    continue
                print(f"[tts-out] {route} HTTP {err.code}")
                return False
            except Exception as exc:
                print(f"[tts-out] {route} failed: {exc}")
                return False
        return False
    finally:
        if audio_stream is not None:
            audio_stream.resume()


def _wrap_wav(pcm_s16le: bytes, sample_rate: int) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def open_ipwebcam_capture(url: str) -> FrameCapture:
    raw_cap = cv2.VideoCapture(url)
    if not raw_cap.isOpened():
        raw_cap.release()
        raise RuntimeError(f"Could not open IP Webcam URL: {url}")
    cap = FrameCapture(source=url)
    cap._cap = raw_cap
    cap._width = int(raw_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap._height = int(raw_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap._fps = float(raw_cap.get(cv2.CAP_PROP_FPS) or 30.0)
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description="Live IP Webcam + TensorRT FP16 + Spotter + UDP + SLM runner.")
    parser.add_argument("--camera-url", default="http://127.0.0.1:8081/video")
    parser.add_argument("--audio-url", default="http://127.0.0.1:8081/audio.wav")
    parser.add_argument("--audio-out-url", default="http://127.0.0.1:8081")
    parser.add_argument("--piper-cmd", default="")
    parser.add_argument("--piper-model", default="")
    parser.add_argument("--utterance-pause-s", type=float, default=0.9)
    parser.add_argument("--max-utterance-glosses", type=int, default=4)
    parser.add_argument("--startup-timeout-s", type=float, default=5.0)
    parser.add_argument("--require-imu", action="store_true")
    parser.add_argument("--wait-enter", action="store_true")
    parser.add_argument("--whisper-bin", default="")
    parser.add_argument("--whisper-model", default="")
    parser.add_argument("--whisper-url", default="")
    parser.add_argument("--engine", default="deploy/assets/hand_pose21_fp16.engine")
    parser.add_argument("--spotter-onnx", default="model_a/model_a.onnx")
    parser.add_argument("--conf-thres", type=float, default=0.12)
    parser.add_argument("--spotter-conf", type=float, default=0.40)
    parser.add_argument("--min-streak", type=int, default=2)
    parser.add_argument("--rearm-conf", type=float, default=0.30)
    parser.add_argument("--cooldown-frames", type=int, default=10)
    parser.add_argument("--left-port", type=int, default=5001)
    parser.add_argument("--right-port", type=int, default=5002)
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=450)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    args = parser.parse_args()

    offsets: dict[str, float | None] = {"L": None, "R": None}

    def normalize_line(raw: str, side: str) -> bytes | None:
        parts = [p.strip() for p in raw.strip().split(",")]
        kv, pos = {}, []
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                kv[k.strip()] = v.strip()
            elif p != "imu":
                pos.append(p)
        if kv:
            t = kv.get("t") or kv.get("timestamp_ms")
            keys = ["ax", "ay", "az", "gx", "gy", "gz"]
            if t is not None and all(k in kv for k in keys):
                raw_csv = f"{t},{','.join(kv[k] for k in keys)}"
            else:
                return None
        elif len(pos) >= 7:
            raw_csv = ",".join(pos[:7])
        else:
            return None
        dev_ts_s, imu6, emg8 = decode_csv_packet(raw_csv)
        now_s = time.monotonic()
        if offsets[side] is None:
            offsets[side] = now_s - dev_ts_s
        aligned_ms = int(round((dev_ts_s + offsets[side]) * 1000.0))
        tail = ("," + ",".join(f"{x:.6g}" for x in emg8)) if emg8 is not None else ""
        vals = ",".join(f"{x:.6g}" for x in imu6)
        return f"{aligned_ms},{vals}{tail}".encode()

    stop_ev = threading.Event()

    def relay(src_port: int, dst_port: int, side: str) -> None:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("0.0.0.0", src_port))
        rx.settimeout(0.2)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        while not stop_ev.is_set():
            try:
                data, _ = rx.recvfrom(2048)
            except socket.timeout:
                continue
            out = normalize_line(data.decode(errors="ignore"), side)
            if out is not None:
                tx.sendto(out, ("127.0.0.1", dst_port))
        rx.close()
        tx.close()

    threading.Thread(target=relay, args=(args.left_port, 15001, "L"), daemon=True).start()
    threading.Thread(target=relay, args=(args.right_port, 15002, "R"), daemon=True).start()

    rx_aligned = UdpReceiver(left_port=15001, right_port=15002, max_age_s=0.1).start()
    detector = TrtPoseDetector(args.engine, conf_thres=args.conf_thres)
    cap = open_ipwebcam_capture(args.camera_url).start()
    vp = VisionProducer(detector, cap)
    spotter_cfg = SpotterConfig(
        conf_threshold=args.spotter_conf,
        min_streak=args.min_streak,
        rearm_conf_threshold=args.rearm_conf,
        cooldown_frames=args.cooldown_frames,
    )
    spotter = LiveSpotter(args.spotter_onnx, config=spotter_cfg)
    whisper_runner = None
    if args.whisper_bin or args.whisper_url:
        whisper_runner = WhisperCppRunner(
            WhisperCppConfig(
                binary=args.whisper_bin or None,
                model=args.whisper_model or None,
                server_url=args.whisper_url or None,
            )
        )
    asr_buf = ASRContextBuffer(
        stream_segmenter=SpeechStreamSegmenter(),
        whisper_runner=whisper_runner,
        sample_rate=DEFAULT_SAMPLE_RATE,
    )
    audio_stream = (
        IpWebcamAudioStream(args.audio_url, asr_buf, sample_rate=DEFAULT_SAMPLE_RATE).start()
        if args.audio_url
        else None
    )

    use_piper = bool(getattr(args, "piper_model", ""))
    tts_sr = 22050 if use_piper else DEFAULT_SAMPLE_RATE
    tts_engine = (
        TTSOutput(
            piper_cmd=(getattr(args, "piper_cmd", "") or "piper") if use_piper else None,
            piper_model=getattr(args, "piper_model", "") or None,
            sample_rate=tts_sr,
        )
        if getattr(args, "audio_out_url", "")
        else None
    )
    speak_lock = threading.Lock()
    utterances_spoken = 0

    def emit_utterance(gloss_batch: list[str], tag: str = "live") -> None:
        nonlocal utterances_spoken
        if not gloss_batch or not args.llm_url:
            return
        with speak_lock:
            try:
                spoken = translate_glosses(args.llm_url, gloss_batch)
                print(f"[llm:{tag}] {gloss_batch} -> {spoken!r}")
                utterances_spoken += 1
                if spoken and tts_engine is not None and getattr(args, "audio_out_url", ""):
                    pcm_out = b"".join(tts_engine.synthesize_stream(spoken))
                    if pcm_out:
                        ok = send_tts_to_ipwebcam(
                            pcm_out,
                            args.audio_out_url,
                            audio_stream=audio_stream,
                            in_sample_rate=tts_sr,
                        )
                        print(f"[tts-out:{tag}] sent={ok} bytes={len(pcm_out)} sr={tts_sr}")
            except Exception as exc:
                print(f"[llm:{tag}] skipped/error: {exc}")

    print(f"[live] camera={args.camera_url} engine={args.engine} udp=({args.left_port},{args.right_port}) max_s={args.max_seconds}")
    frames_done = 0
    imu_active = 0
    pose_nonzero = 0
    lat_ms: list[float] = []
    events: list[str] = []
    pending_glosses: list[str] = []
    last_event_s = 0.0
    worker_threads: list[threading.Thread] = []
    deadline = time.monotonic() + args.max_seconds

    try:
        while frames_done < args.max_frames and time.monotonic() < deadline:
            t0 = time.perf_counter()
            pose104 = vp.produce_once(timeout=0.5)
            if pose104 is None:
                time.sleep(0.01)
                continue
            now_s = time.monotonic()
            s_vec = rx_aligned.get_latest_vector(now_s)
            has_imu = sensor_available(rx_aligned, now_s)
            if has_imu:
                imu_active += 1
            if np.any(pose104[:84] != 0.0):
                pose_nonzero += 1
            frame104 = assemble_104_frame(pose104[:84], s_vec)
            ev = spotter.process_frame(frame104, timestamp_s=now_s)
            if ev is not None:
                items = ev if isinstance(ev, (list, tuple)) else [ev]
                for item in items:
                    gloss = getattr(item, "gloss", str(item))
                    events.append(gloss)
                    pending_glosses.append(gloss)
                    last_event_s = now_s
                    print(f"[event] frame={frames_done} gloss={gloss}")

            if pending_glosses and (
                len(pending_glosses) >= args.max_utterance_glosses
                or (now_s - last_event_s) >= args.utterance_pause_s
            ):
                batch = list(pending_glosses)
                pending_glosses.clear()
                th = threading.Thread(target=emit_utterance, args=(batch, "live"), daemon=True)
                th.start()
                worker_threads.append(th)

            dt = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(dt)
            frames_done += 1

            if frames_done % 60 == 0:
                print(
                    f"[tick] frame={frames_done} dt_mean={np.mean(lat_ms[-60:]):.2f}ms "
                    f"pose_active={pose_nonzero}/{frames_done} imu_active={imu_active}/{frames_done}"
                )

            sleep_s = max(0.0, (1.0 / args.fps) - (dt / 1000.0))
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[live] stopped by user")
    finally:
        if pending_glosses:
            emit_utterance(list(pending_glosses), "flush")
            pending_glosses.clear()
        for th in worker_threads:
            if th.is_alive():
                th.join(timeout=6.0)
        if audio_stream is not None:
            audio_stream.stop()
        vp.stop()
        cap.stop()
        rx_aligned.stop()
        detector.close()
        stop_ev.set()

    arr = np.asarray(lat_ms) if lat_ms else np.array([0.0])
    if audio_stream is not None:
        print(
            f"[audio] chunks={audio_stream.chunks_fed} bytes={audio_stream.bytes_read} "
            f"turns={len(asr_buf.turns())}"
        )
    print(
        f"[summary] frames={frames_done} mean={arr.mean():.2f}ms p95={np.percentile(arr,95):.2f}ms "
        f"max={arr.max():.2f}ms pose_active={pose_nonzero} imu_active={imu_active} events={events}"
    )
    if args.llm_url and utterances_spoken == 0:
        emit_utterance(["HELLO", "WATER"], "demo")


if __name__ == "__main__":
    main()
