"""Isolated YOLOv8n candidate Flask server (port 5001) for offline & staged testing."""

import ctypes
import json
import os
import signal
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string
from werkzeug.serving import make_server

from srd_runtime import acquire_process_lock, resolve_project_path

app = Flask(__name__)

HOST = os.environ.get("SRD_CANDIDATE_HOST", "0.0.0.0")
PORT = int(os.environ.get("SRD_CANDIDATE_PORT", "5001"))
JPEG_QUALITY = int(os.environ.get("SRD_JPEG_QUALITY", "80"))
CONF_THRESHOLD = float(os.environ.get("SRD_CONF_THRESHOLD", "0.35"))
IOU_THRESHOLD = float(os.environ.get("SRD_IOU_THRESHOLD", "0.7"))
INPUT_SIZE = 640
MODEL_NAME = "YOLOv8n"
DEFAULT_NAMES = {0: "Crop", 1: "weed"}
OFFLINE_FPS = float(os.environ.get("SRD_CANDIDATE_OFFLINE_FPS", "10.0"))


def letterbox_preprocess(
    bgr_image: np.ndarray,
    buf: np.ndarray,
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox BGR image to 640x640 RGB float32 NCHW blob matching YOLOv8."""
    h, w = bgr_image.shape[:2]
    if h == 480 and w == 640:
        buf[80:560, :, :] = bgr_image
        scale = 1.0
        pad_x, pad_y = 0, 80
    else:
        scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (INPUT_SIZE - nw) // 2
        pad_y = (INPUT_SIZE - nh) // 2
        buf.fill(114)
        resized = cv2.resize(bgr_image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        buf[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    blob = cv2.dnn.blobFromImage(
        buf,
        scalefactor=1.0 / 255.0,
        size=(INPUT_SIZE, INPUT_SIZE),
        swapRB=True,
        crop=False,
    )
    return np.ascontiguousarray(blob), scale, pad_x, pad_y


def decode_yolo_output(
    raw_output: np.ndarray,
    img_shape: tuple[int, ...],
    scale: float,
    pad_x: int,
    pad_y: int,
    conf: float,
    iou: float,
) -> list[tuple[int, int, int, int, float, int]]:
    """Decode (1, 4+nc, 8400) YOLOv8 detection tensor with class-aware NMS."""
    preds = raw_output[0].T
    scores = preds[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(preds.shape[0]), cls_ids]

    mask = confs >= conf
    if not np.any(mask):
        return []

    boxes_xywh = preds[mask, :4]
    confs_m = confs[mask]
    cls_m = cls_ids[mask]

    xywh_tl = boxes_xywh.copy()
    xywh_tl[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
    xywh_tl[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5

    # Class-agnostic NMS prevents counting the same physical object twice across classes.
    keep = cv2.dnn.NMSBoxes(xywh_tl.tolist(), confs_m.tolist(), conf, iou)
    if len(keep) == 0:
        return []

    h, w = img_shape[:2]
    results = []
    for idx in np.asarray(keep).ravel():
        bx, by, bw, bh = xywh_tl[idx]
        x1 = int(max(0, min(w, (bx - pad_x) / scale)))
        y1 = int(max(0, min(h, (by - pad_y) / scale)))
        x2 = int(max(0, min(w, (bx + bw - pad_x) / scale)))
        y2 = int(max(0, min(h, (by + bh - pad_y) / scale)))
        results.append((x1, y1, x2, y2, float(confs_m[idx]), int(cls_m[idx])))
    results.sort(key=lambda item: (-item[4], item[0], item[1]))
    return results


class TensorRTDetector:
    """TensorRT FP16 YOLOv8 detector using libcudart."""

    def __init__(self, engine_path: str):
        import tensorrt as trt

        self.cudart = ctypes.CDLL("libcudart.so")
        self.cudart.cudaMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        self.cudart.cudaFree.argtypes = [ctypes.c_void_p]
        self.cudart.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self._H2D = 1
        self._D2H = 2

        with open(engine_path, "rb") as file:
            raw_head = file.read(4)
            meta_len = struct.unpack("<I", raw_head)[0]
            if 0 < meta_len < 1024 * 1024:
                meta = json.loads(file.read(meta_len).decode("utf-8"))
                engine_bytes = file.read()
            else:
                file.seek(0)
                meta = {"names": {str(k): v for k, v in DEFAULT_NAMES.items()}}
                engine_bytes = file.read()

        self.names = {int(k): v for k, v in meta["names"].items()}
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(self.engine.get_tensor_shape(self.output_name))

        self.host_in = np.empty(self.input_shape, dtype=np.float32)
        self.host_out = np.empty(self.output_shape, dtype=np.float32)
        self.letterbox_buf = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)

        self.d_in = ctypes.c_void_p()
        self.d_out = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()
        if self.cudart.cudaMalloc(ctypes.byref(self.d_in), self.host_in.nbytes) != 0:
            raise RuntimeError("cudaMalloc failed for input tensor")
        if self.cudart.cudaMalloc(ctypes.byref(self.d_out), self.host_out.nbytes) != 0:
            self.cudart.cudaFree(self.d_in)
            raise RuntimeError("cudaMalloc failed for output tensor")
        if self.cudart.cudaStreamCreate(ctypes.byref(self.stream)) != 0:
            self.cudart.cudaFree(self.d_in)
            self.cudart.cudaFree(self.d_out)
            raise RuntimeError("cudaStreamCreate failed")

        self.context.set_tensor_address(self.input_name, self.d_in.value)
        self.context.set_tensor_address(self.output_name, self.d_out.value)

    def predict(
        self,
        bgr_image: np.ndarray,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD,
    ) -> list[tuple[int, int, int, int, float, int]]:
        blob, scale, pad_x, pad_y = letterbox_preprocess(bgr_image, self.letterbox_buf)

        if self.cudart.cudaMemcpyAsync(
            self.d_in, blob.ctypes.data, blob.nbytes, self._H2D, self.stream
        ) != 0:
            raise RuntimeError("cudaMemcpyAsync H2D failed")
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        if self.cudart.cudaMemcpyAsync(
            self.host_out.ctypes.data, self.d_out, self.host_out.nbytes, self._D2H, self.stream
        ) != 0:
            raise RuntimeError("cudaMemcpyAsync D2H failed")
        if self.cudart.cudaStreamSynchronize(self.stream) != 0:
            raise RuntimeError("cudaStreamSynchronize failed")

        return decode_yolo_output(
            self.host_out, bgr_image.shape, scale, pad_x, pad_y, conf, iou
        )

    def close(self):
        if getattr(self, "stream", None) and self.stream.value:
            self.cudart.cudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()
        if getattr(self, "d_in", None) and self.d_in.value:
            self.cudart.cudaFree(self.d_in)
            self.d_in = ctypes.c_void_p()
        if getattr(self, "d_out", None) and self.d_out.value:
            self.cudart.cudaFree(self.d_out)
            self.d_out = ctypes.c_void_p()


class OnnxRuntimeDetector:
    """ONNX Runtime YOLOv8 detector (supports CPU-only offline or CUDA/TRT)."""

    def __init__(self, onnx_path: str, providers: list[str] | None = None):
        import ast
        import onnxruntime as ort

        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.letterbox_buf = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            parsed = ast.literal_eval(meta["names"])
            self.names = {int(k): str(v) for k, v in parsed.items()}
        else:
            self.names = dict(DEFAULT_NAMES)

    def predict(
        self,
        bgr_image: np.ndarray,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD,
    ) -> list[tuple[int, int, int, int, float, int]]:
        blob, scale, pad_x, pad_y = letterbox_preprocess(bgr_image, self.letterbox_buf)
        raw_out = self.session.run([self.output_name], {self.input_name: blob})[0]
        return decode_yolo_output(
            raw_out, bgr_image.shape, scale, pad_x, pad_y, conf, iou
        )

    def close(self):
        self.session = None


class PyTorchDetector:
    """Ultralytics PyTorch YOLOv8 detector (CPU or CUDA)."""

    def __init__(self, weights_path: str, device: str = "cpu"):
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.device = device
        self.names = {int(k): str(v) for k, v in self.model.names.items()}

    def predict(
        self,
        bgr_image: np.ndarray,
        conf: float = CONF_THRESHOLD,
        iou: float = IOU_THRESHOLD,
    ) -> list[tuple[int, int, int, int, float, int]]:
        res = self.model.predict(
            bgr_image,
            imgsz=INPUT_SIZE,
            device=self.device,
            conf=conf,
            iou=iou,
            verbose=False,
        )[0]
        out = []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append((x1, y1, x2, y2, float(box.conf[0]), int(box.cls[0])))
        return out

    def close(self):
        pass


def load_detector():
    """Load the configured YOLOv8n candidate backend without touching production weights."""
    backend = os.environ.get("SRD_CANDIDATE_BACKEND", "auto").lower()
    device = os.environ.get("SRD_CANDIDATE_DEVICE", "cpu")

    # YOLOv8 uses its own isolated model directory.
    yolo8_weights = Path(__file__).resolve().parent / "weights"
    engine_path = yolo8_weights / "yolov8n_best_fp16.engine"
    onnx_path = yolo8_weights / "yolov8n_best.onnx"
    pt_path = yolo8_weights / "yolov8n_best.pt"

    if backend == "tensorrt" or (backend == "auto" and engine_path.exists()):
        det = TensorRTDetector(str(engine_path))
        return det, f"{MODEL_NAME} (TensorRT FP16)"

    if backend == "onnx_cpu" or (backend == "auto" and onnx_path.exists() and device == "cpu"):
        det = OnnxRuntimeDetector(str(onnx_path), providers=["CPUExecutionProvider"])
        return det, f"{MODEL_NAME} (ONNX Runtime CPU)"

    if backend == "onnx_cuda":
        det = OnnxRuntimeDetector(
            str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        return det, f"{MODEL_NAME} (ONNX Runtime CUDA)"

    if backend in ("pytorch", "auto") and pt_path.exists():
        det = PyTorchDetector(str(pt_path), device=device)
        return det, f"{MODEL_NAME} (PyTorch {device})"

    raise FileNotFoundError(
        f"No YOLOv8n candidate model available for backend={backend}"
    )


def compute_box_distance_m(
    depth_u16: np.ndarray | None,
    depth_scale: float,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> float | None:
    """Compute reliable median depth (m) near box center, returning None if unavailable."""
    if depth_u16 is None or depth_scale <= 0:
        return None
    h, w = depth_u16.shape
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    def _valid_depths(patch: np.ndarray) -> np.ndarray:
        nonzero = patch[patch > 0]
        if nonzero.size == 0:
            return np.empty(0, dtype=np.float64)
        meters = nonzero.astype(np.float64) * depth_scale
        return meters[(meters >= 0.05) & (meters <= 15.0)]

    rx1, rx2 = max(0, x1, cx - 5), min(w, x2, cx + 6)
    ry1, ry2 = max(0, y1, cy - 5), min(h, y2, cy + 6)
    if rx2 > rx1 and ry2 > ry1:
        valid = _valid_depths(depth_u16[ry1:ry2, rx1:rx2])
        if valid.size > 0:
            return round(float(np.median(valid)), 2)

    # Fallback to inner 50% core of the bounding box if center patch lacks valid depth.
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    ix1, ix2 = max(0, x1 + bw // 4), min(w, x2 - bw // 4)
    iy1, iy2 = max(0, y1 + bh // 4), min(h, y2 - bh // 4)
    if ix2 > ix1 and iy2 > iy1:
        valid = _valid_depths(depth_u16[iy1:iy2, ix1:ix2])
        if valid.size > 0:
            return round(float(np.median(valid)), 2)

    return None


def load_offline_frames() -> list[tuple[str, np.ndarray]]:
    """Load test image(s) for non-disruptive offline inference without claiming D435."""
    target = os.environ.get("SRD_CANDIDATE_IMAGE", "").strip()
    candidates: list[Path] = []
    if target:
        p = Path(target)
        if not p.is_absolute():
            p = resolve_project_path(target)
        if p.is_dir():
            candidates.extend(sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")))
        elif p.exists():
            candidates.append(p)
    else:
        default_img = resolve_project_path("bus.jpg")
        if default_img.exists():
            candidates.append(default_img)

    frames: list[tuple[str, np.ndarray]] = []
    for path in candidates:
        img = cv2.imread(str(path))
        if img is not None:
            frames.append((path.name, img))

    if not frames:
        synthetic = np.full((480, 640, 3), 64, dtype=np.uint8)
        cv2.putText(
            synthetic,
            "SRD YOLOv8n OFFLINE TEST",
            (90, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 180),
            2,
        )
        frames.append(("synthetic", synthetic))
    return frames


detector, detector_label = load_detector()
source_mode = os.environ.get("SRD_CANDIDATE_SOURCE", "offline").lower()
if source_mode not in ("offline", "realsense"):
    raise ValueError(f"Unsupported SRD_CANDIDATE_SOURCE: {source_mode}")

latest_frame = None
latest_metrics = {
    "fps": 0.0,
    "latency_ms": 0.0,
    "crop_count": 0,
    "weed_count": 0,
    "total_detections": 0,
    "avg_confidence": 0.0,
    "avg_confidence_pct": 0.0,
    "camera_status": "OFFLINE_TEST" if source_mode == "offline" else "STARTING",
    "model": MODEL_NAME,
    "backend": detector_label,
    "detections": [],
    "capture_fps": 0.0,
    "compute_ms": 0.0,
    "dropped_frames": 0,
    "frame_age_ms": 0.0,
    "active_stream_clients": 0,
    "source_mode": source_mode,
    "class_names": detector.names,
    "capture_seq": 0,
    "frame_seq": 0,
}

lock = threading.Lock()
frame_cond = threading.Condition(lock)
frame_seq = 0
active_stream_clients = 0

capture_lock = threading.Lock()
capture_cond = threading.Condition(capture_lock)
latest_capture = None
capture_seq = 0
capture_fps_ema = 0.0

encode_lock = threading.Lock()
encode_cond = threading.Condition(encode_lock)
latest_encode_job = None
encode_seq = 0

started_mono = time.monotonic()
last_frame_mono = None
stop_event = threading.Event()
capture_thread = None
inference_thread = None
encode_thread = None


def capture_loop():
    """Produce offline test frames (or RealSense D435 frames only when explicitly enabled)."""
    global latest_capture, capture_seq, capture_fps_ema

    if source_mode == "offline":
        frames = load_offline_frames()
        idx = 0
        period = 1.0 / max(OFFLINE_FPS, 0.5)
        prev_mono = None
        while not stop_event.is_set():
            _, img = frames[idx % len(frames)]
            idx += 1
            now_mono = time.monotonic()
            if prev_mono is not None:
                inst = 1.0 / max(now_mono - prev_mono, 0.001)
                capture_fps_ema = inst if capture_fps_ema == 0.0 else (0.8 * capture_fps_ema + 0.2 * inst)
            prev_mono = now_mono
            with capture_cond:
                capture_seq += 1
                latest_capture = (capture_seq, now_mono, img.copy(), None, 0.0)
                capture_cond.notify_all()
            stop_event.wait(period)
        return

    # RealSense mode is only used in Step 2 after explicit user approval.
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    align = rs.align(rs.stream.color)
    profile = pipeline.start(config)
    depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
    prev_mono = None
    try:
        while not stop_event.is_set():
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            now_mono = time.monotonic()
            color_img = np.asanyarray(color_frame.get_data()).copy()
            depth_u16 = np.asanyarray(depth_frame.get_data()).copy()
            if prev_mono is not None:
                inst = 1.0 / max(now_mono - prev_mono, 0.001)
                capture_fps_ema = inst if capture_fps_ema == 0.0 else (0.8 * capture_fps_ema + 0.2 * inst)
            prev_mono = now_mono
            with capture_cond:
                capture_seq += 1
                latest_capture = (capture_seq, now_mono, color_img, depth_u16, depth_scale)
                capture_cond.notify_all()
    finally:
        pipeline.stop()


def stream_encode_loop():
    """Draw detections and encode MJPEG frames off the inference path."""
    global latest_frame, frame_seq

    last_enc_seq = 0
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    while not stop_event.is_set():
        with encode_cond:
            encode_cond.wait_for(
                lambda: stop_event.is_set()
                or (latest_encode_job is not None and latest_encode_job[0] != last_enc_seq),
                timeout=1.0,
            )
            if stop_event.is_set():
                break
            if latest_encode_job is None or latest_encode_job[0] == last_enc_seq:
                continue
            job_seq, image, draw_boxes, fps_val = latest_encode_job
            last_enc_seq = job_seq

        for x1, y1, x2, y2, label, is_crop in draw_boxes:
            color = (0, 255, 0) if is_crop else (0, 165, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        cv2.putText(
            image,
            f"{MODEL_NAME} FPS: {fps_val:.1f} ({source_mode})",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        ok, encoded = cv2.imencode(".jpg", image, jpeg_params)
        if ok:
            with frame_cond:
                latest_frame = encoded.tobytes()
                frame_seq += 1
                frame_cond.notify_all()


def inference_loop():
    """Run YOLOv8n inference on captured frames and update Flask metrics."""
    global latest_metrics, last_frame_mono, latest_encode_job, encode_seq

    last_processed_seq = 0
    dropped_frames = 0
    prev_done_mono = None

    while not stop_event.is_set():
        with capture_cond:
            capture_cond.wait_for(
                lambda: stop_event.is_set()
                or (latest_capture is not None and latest_capture[0] != last_processed_seq),
                timeout=1.0,
            )
            if stop_event.is_set():
                break
            if latest_capture is None or latest_capture[0] == last_processed_seq:
                continue
            cap_seq, cap_mono, image, depth_u16, depth_scale = latest_capture
            cap_fps = capture_fps_ema

        if last_processed_seq > 0 and cap_seq > last_processed_seq + 1:
            dropped_frames += cap_seq - last_processed_seq - 1
        last_processed_seq = cap_seq

        compute_start = time.perf_counter()
        raw_dets = detector.predict(image, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)
        inference_latency_ms = (time.perf_counter() - compute_start) * 1000.0

        crop_count = 0
        weed_count = 0
        detections = []
        draw_boxes = []

        with lock:
            should_encode = active_stream_clients > 0 or latest_frame is None
            stream_clients_now = active_stream_clients

        for obj_id, (x1, y1, x2, y2, confidence, class_id) in enumerate(raw_dets, start=1):
            name = detector.names.get(class_id, f"class_{class_id}")
            is_crop = name.lower() == "crop"
            if is_crop:
                crop_count += 1
            else:
                weed_count += 1

            distance = compute_box_distance_m(depth_u16, depth_scale, x1, y1, x2, y2)
            dist_text = f"{distance:.2f}m" if distance is not None else "N/A"
            conf_pct = round(confidence * 100.0, 1)
            if should_encode:
                draw_boxes.append(
                    (x1, y1, x2, y2, f"#{obj_id} {name} {conf_pct:.1f}% | {dist_text}", is_crop)
                )
            detections.append(
                {
                    "id": obj_id,
                    "class": name,
                    "confidence": round(confidence, 4),
                    "confidence_pct": conf_pct,
                    "distance_m": distance,
                }
            )

        total_detections = len(detections)
        avg_confidence = (
            float(np.mean([d["confidence"] for d in detections])) if detections else 0.0
        )
        avg_confidence_pct = round(avg_confidence * 100.0, 1)

        done_mono = time.monotonic()
        fps = (
            (cap_fps if cap_fps > 0 else OFFLINE_FPS)
            if prev_done_mono is None
            else 1.0 / max(done_mono - prev_done_mono, 0.001)
        )
        prev_done_mono = done_mono

        if should_encode:
            with encode_cond:
                encode_seq += 1
                latest_encode_job = (encode_seq, image, draw_boxes, fps)
                encode_cond.notify()

        compute_ms = (time.perf_counter() - compute_start) * 1000.0
        frame_age_ms = (done_mono - cap_mono) * 1000.0

        with lock:
            last_frame_mono = done_mono
            latest_metrics = {
                "fps": round(fps, 1),
                "latency_ms": round(inference_latency_ms, 2),
                "crop_count": crop_count,
                "weed_count": weed_count,
                "total_detections": total_detections,
                "avg_confidence": round(avg_confidence, 4),
                "avg_confidence_pct": avg_confidence_pct,
                "camera_status": "OFFLINE_TEST" if source_mode == "offline" else "ONLINE",
                "model": MODEL_NAME,
                "backend": detector_label,
                "detections": detections,
                "capture_fps": round(cap_fps, 1),
                "compute_ms": round(compute_ms, 2),
                "dropped_frames": dropped_frames,
                "frame_age_ms": round(frame_age_ms, 2),
                "active_stream_clients": stream_clients_now,
                "source_mode": source_mode,
                "class_names": detector.names,
                "capture_seq": cap_seq,
                "frame_seq": frame_seq,
            }


def generate_frames():
    """Stream encoded JPEG frames per client."""
    global active_stream_clients
    last_seq = -1
    with lock:
        active_stream_clients += 1
    try:
        while not stop_event.is_set():
            with frame_cond:
                frame_cond.wait_for(
                    lambda: stop_event.is_set()
                    or (frame_seq != last_seq and latest_frame is not None),
                    timeout=1.0,
                )
                if stop_event.is_set():
                    break
                if frame_seq == last_seq or latest_frame is None:
                    continue
                frame = latest_frame
                last_seq = frame_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
    finally:
        with lock:
            active_stream_clients = max(0, active_stream_clients - 1)


@app.route("/")
def index():
    return render_template_string(
        """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>SRD — YOLOv8n Live Monitoring</title>
            <style>
                :root {
                    --bg: #0b1220;
                    --surface: #131e33;
                    --card: #1a2842;
                    --border: #263a5e;
                    --text: #e6edf7;
                    --muted: #93a6c8;
                    --crop: #37d67a;
                    --weed: #ff9830;
                    --accent: #38bdf8;
                    --danger: #f87171;
                }
                * { box-sizing: border-box; }
                body {
                    margin: 0;
                    padding: 20px;
                    background: var(--bg);
                    color: var(--text);
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                }
                .header {
                    display: flex;
                    flex-wrap: wrap;
                    justify-content: space-between;
                    align-items: center;
                    gap: 12px;
                    margin-bottom: 18px;
                }
                .header h1 {
                    margin: 0;
                    font-size: 22px;
                    color: var(--crop);
                }
                .subtitle {
                    margin: 4px 0 0;
                    font-size: 13px;
                    color: var(--muted);
                }
                .status-pill {
                    display: inline-flex;
                    align-items: center;
                    gap: 8px;
                    padding: 8px 14px;
                    border-radius: 999px;
                    background: var(--surface);
                    border: 1px solid var(--border);
                    font-size: 13px;
                    font-weight: 600;
                }
                .dot {
                    width: 10px;
                    height: 10px;
                    border-radius: 50%;
                    background: var(--weed);
                }
                .dot.online { background: var(--crop); }
                .dot.offline { background: var(--danger); }
                .layout {
                    display: grid;
                    grid-template-columns: minmax(0, 1.65fr) minmax(320px, 1fr);
                    gap: 18px;
                    align-items: start;
                }
                .panel {
                    background: var(--surface);
                    border: 1px solid var(--border);
                    border-radius: 12px;
                    padding: 16px;
                }
                .panel h2 {
                    margin: 0 0 12px;
                    font-size: 16px;
                    color: var(--text);
                }
                .video-wrap {
                    position: relative;
                    background: #060b14;
                    border-radius: 10px;
                    overflow: hidden;
                    border: 1px solid var(--border);
                }
                .video-wrap img {
                    display: block;
                    width: 100%;
                    height: auto;
                }
                .legend {
                    display: flex;
                    justify-content: space-between;
                    flex-wrap: wrap;
                    gap: 8px;
                    margin-top: 10px;
                    font-size: 12px;
                    color: var(--muted);
                }
                .stats-grid {
                    display: grid;
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                    gap: 10px;
                    margin-bottom: 16px;
                }
                .stat-card {
                    background: var(--card);
                    border: 1px solid var(--border);
                    border-radius: 10px;
                    padding: 12px 14px;
                }
                .stat-label {
                    font-size: 12px;
                    color: var(--muted);
                    margin-bottom: 4px;
                }
                .stat-value {
                    font-size: 26px;
                    font-weight: 700;
                    line-height: 1.15;
                }
                .stat-sub {
                    margin-top: 4px;
                    font-size: 11px;
                    color: var(--muted);
                }
                .crop-color { color: var(--crop); }
                .weed-color { color: var(--weed); }
                .accent-color { color: var(--accent); }
                .table-wrap {
                    overflow-x: auto;
                    border: 1px solid var(--border);
                    border-radius: 10px;
                    background: var(--card);
                }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    font-size: 13px;
                }
                th, td {
                    padding: 9px 10px;
                    text-align: left;
                    border-bottom: 1px solid var(--border);
                }
                th {
                    background: #152238;
                    color: var(--muted);
                    font-weight: 600;
                    font-size: 12px;
                    text-transform: uppercase;
                    letter-spacing: 0.03em;
                }
                tr:last-child td { border-bottom: none; }
                .badge {
                    display: inline-block;
                    padding: 2px 8px;
                    border-radius: 999px;
                    font-size: 12px;
                    font-weight: 600;
                }
                .badge-crop {
                    background: rgba(55, 214, 122, 0.16);
                    color: var(--crop);
                }
                .badge-weed {
                    background: rgba(255, 152, 48, 0.16);
                    color: var(--weed);
                }
                .empty-row {
                    text-align: center;
                    color: var(--muted);
                    padding: 18px 10px;
                }
                @media (max-width: 960px) {
                    body { padding: 12px; }
                    .layout { grid-template-columns: 1fr; }
                }
                @media (max-width: 480px) {
                    .stats-grid { grid-template-columns: 1fr; }
                }
            </style>
        </head>
        <body>
            <div class="header">
                <div>
                    <h1>SRD — YOLOv8n Live Crop &amp; Weed Detection</h1>
                    <p class="subtitle">Intel RealSense D435 RGB-D · {{ backend }} ({{ mode }})</p>
                </div>
                <div class="status-pill">
                    <span class="dot" id="cam-dot"></span>
                    <span>Camera: <strong id="cam-status">STARTING</strong></span>
                </div>
            </div>

            <div class="layout">
                <div class="panel">
                    <h2>Live D435 RGB Detection Feed</h2>
                    <div class="video-wrap">
                        <img src="/video_feed" alt="Live YOLOv8n RealSense D435 feed">
                    </div>
                    <div class="legend">
                        <span><strong class="crop-color">■ Crop</strong> · <strong class="weed-color">■ weed</strong></span>
                        <span id="sync-info">Frame: --</span>
                    </div>
                </div>

                <div class="panel">
                    <h2>Live Detection Metrics</h2>
                    <div class="stats-grid">
                        <div class="stat-card">
                            <div class="stat-label">Total Crops Detected</div>
                            <div class="stat-value crop-color" id="crop-count">0</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Total Weeds Detected</div>
                            <div class="stat-value weed-color" id="weed-count">0</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Average Confidence</div>
                            <div class="stat-value accent-color" id="avg-conf">0.0%</div>
                            <div class="stat-sub" id="total-dets">0 objects in frame</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Inference FPS</div>
                            <div class="stat-value" id="fps">0.0</div>
                            <div class="stat-sub" id="latency">Latency: -- ms</div>
                        </div>
                    </div>

                    <h2>Per-Object Detections</h2>
                    <div class="table-wrap">
                        <table>
                            <thead>
                                <tr>
                                    <th>Object ID</th>
                                    <th>Class</th>
                                    <th>Confidence</th>
                                    <th>Distance</th>
                                </tr>
                            </thead>
                            <tbody id="det-body">
                                <tr><td colspan="4" class="empty-row">Waiting for inference...</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <script>
                let polling = false;

                function escapeHtml(text) {
                    const div = document.createElement("div");
                    div.textContent = String(text);
                    return div.innerHTML;
                }

                function updateStatusBadge(status) {
                    const el = document.getElementById("cam-status");
                    const dot = document.getElementById("cam-dot");
                    el.textContent = status || "UNKNOWN";
                    dot.classList.remove("online", "offline");
                    if (status === "ONLINE") {
                        dot.classList.add("online");
                    } else if (status === "OFFLINE" || status === "DISCONNECTED") {
                        dot.classList.add("offline");
                    }
                }

                async function refreshMetrics() {
                    if (polling) return;
                    polling = true;
                    try {
                        const res = await fetch("/metrics", { cache: "no-store" });
                        if (!res.ok) return;
                        const data = await res.json();

                        updateStatusBadge(data.camera_status);
                        document.getElementById("crop-count").textContent = data.crop_count ?? 0;
                        document.getElementById("weed-count").textContent = data.weed_count ?? 0;

                        const dets = Array.isArray(data.detections) ? data.detections : [];
                        const avgPct = data.avg_confidence_pct !== undefined
                            ? Number(data.avg_confidence_pct).toFixed(1)
                            : ((Number(data.avg_confidence || 0) * 100).toFixed(1));
                        document.getElementById("avg-conf").textContent =
                            dets.length > 0 ? `${avgPct}%` : "0.0%";
                        document.getElementById("total-dets").textContent =
                            `${data.total_detections ?? dets.length} object(s) in frame`;

                        document.getElementById("fps").textContent =
                            Number(data.fps ?? 0).toFixed(1);
                        document.getElementById("latency").textContent =
                            `Latency: ${Number(data.latency_ms ?? 0).toFixed(1)} ms`;
                        document.getElementById("sync-info").textContent =
                            `Capture #${data.capture_seq ?? "--"} · Age: ${Number(data.frame_age_ms ?? 0).toFixed(1)} ms`;

                        const tbody = document.getElementById("det-body");
                        if (dets.length === 0) {
                            tbody.innerHTML =
                                '<tr><td colspan="4" class="empty-row">No objects detected in current frame</td></tr>';
                        } else {
                            tbody.innerHTML = dets.map((d, idx) => {
                                const objId = d.id ?? (idx + 1);
                                const clsName = String(d.class ?? "unknown");
                                const isCrop = clsName.toLowerCase() === "crop";
                                const badgeCls = isCrop ? "badge badge-crop" : "badge badge-weed";
                                const confPct = d.confidence_pct !== undefined
                                    ? Number(d.confidence_pct).toFixed(1)
                                    : (Number(d.confidence || 0) * 100).toFixed(1);
                                const distText = (d.distance_m !== null && d.distance_m !== undefined)
                                    ? `${Number(d.distance_m).toFixed(2)} m`
                                    : "N/A";
                                return `<tr>
                                    <td>#${escapeHtml(objId)}</td>
                                    <td><span class="${badgeCls}">${escapeHtml(clsName)}</span></td>
                                    <td>${escapeHtml(confPct)}%</td>
                                    <td>${escapeHtml(distText)}</td>
                                </tr>`;
                            }).join("");
                        }
                    } catch (err) {
                        updateStatusBadge("DISCONNECTED");
                    } finally {
                        polling = false;
                    }
                }

                refreshMetrics();
                setInterval(refreshMetrics, 250);
            </script>
        </body>
        </html>
        """,
        mode=source_mode,
        backend=detector_label,
    )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/metrics")
def metrics():
    with lock:
        return jsonify(latest_metrics)


@app.route("/health")
def health():
    now_mono = time.monotonic()
    uptime_s = round(now_mono - started_mono, 1)
    cap_alive = capture_thread is not None and capture_thread.is_alive()
    inf_alive = inference_thread is not None and inference_thread.is_alive()
    enc_alive = encode_thread is not None and encode_thread.is_alive()

    with lock:
        status_snapshot = latest_metrics["camera_status"]
        seq_snapshot = frame_seq
        frame_ts = last_frame_mono

    frame_age_s = round(now_mono - frame_ts, 2) if frame_ts is not None else None
    healthy = (
        not stop_event.is_set()
        and cap_alive
        and inf_alive
        and enc_alive
        and frame_age_s is not None
        and frame_age_s <= 10.0
    )
    state = "ok" if healthy else ("starting" if uptime_s <= 15.0 else "degraded")
    code = 200 if state in ("ok", "starting") else 503

    return jsonify(
        {
            "status": state,
            "camera_status": status_snapshot,
            "source_mode": source_mode,
            "camera_thread_alive": cap_alive and inf_alive and enc_alive,
            "frame_seq": seq_snapshot,
            "last_frame_age_s": frame_age_s,
            "uptime_s": uptime_s,
            "influx_enabled": False,
            "model": MODEL_NAME,
            "backend": detector_label,
            "class_names": detector.names,
        }
    ), code


def main():
    global capture_thread, inference_thread, encode_thread

    process_lock = acquire_process_lock("srd_web_yolov8_candidate")
    server = None
    http_thread = None

    def handle_signal(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        capture_thread = threading.Thread(target=capture_loop, daemon=True)
        inference_thread = threading.Thread(target=inference_loop, daemon=True)
        encode_thread = threading.Thread(target=stream_encode_loop, daemon=True)
        capture_thread.start()
        inference_thread.start()
        encode_thread.start()

        server = make_server(HOST, PORT, app, threaded=True)
        http_thread = threading.Thread(target=server.serve_forever, daemon=True)
        http_thread.start()
        print(
            f"SRD YOLOv8n candidate listening on {HOST}:{PORT} "
            f"(mode={source_mode}, backend={detector_label})",
            flush=True,
        )

        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        stop_event.set()
        with capture_cond:
            capture_cond.notify_all()
        with encode_cond:
            encode_cond.notify_all()
        with frame_cond:
            frame_cond.notify_all()
        if server is not None:
            server.shutdown()
            server.server_close()
        if http_thread is not None:
            http_thread.join(timeout=3.0)
        if capture_thread is not None:
            capture_thread.join(timeout=5.0)
        if inference_thread is not None:
            inference_thread.join(timeout=5.0)
        if encode_thread is not None:
            encode_thread.join(timeout=5.0)
        detector.close()
        process_lock.close()
        print("SRD YOLOv8n candidate stopped cleanly", flush=True)


if __name__ == "__main__":
    main()
