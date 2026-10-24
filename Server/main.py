"""
This file implements the Python FastAPI server used by the Unity and HoloLens project.
It loads one YOLO segmentation model, exposes image and video detection endpoints, accepts
live HoloLens frames over a WebSocket, returns compact detections to Unity for live overlays,
and writes all run outputs into runs_server for later review.

The file contains four main areas:
- Configuration and model setup for YOLO, output folders, confidence thresholds, and locks.
- Shared helpers for filenames, JSON files, image decoding, drawing labels, geometry, depth,
  camera intrinsics, camera pose, and 2D-to-3D backprojection.
- HTTP endpoints for one-image detection, video detection, scene upload, and offline 3D work.
- The /ws WebSocket pipeline that receives frames from HoloLens, processes the latest frame,
  saves annotated results, stores Unity placement feedback, and sends detections back to Unity.

Endpoints:
- GET  /
- GET  /health
- POST /detect_square          : bbox only (2D)
- POST /detect_shape           : bbox + segmentation outline (2D), outline and label by default
- POST /detect_shape_video     : segmentation overlay on video (2D), outline and label by default
- POST /scene                  : upload scene raw/meta/image and store it
- POST /detect_square_3d       : detect objects in a photo and backproject box corners into 3D
- POST /detect_square_3d_video : detect objects in a video and backproject box corners into 3D
- POST /outline_3d             : segment objects in a photo and backproject outlines into 3D
- POST /outline_3d_video       : segment objects in a video and backproject outlines into 3D
- WS   /ws                     : real-time RGB streaming with optional depth, pose, and intrinsics
- GET  /runs/<file>            : serve saved output files from runs_server
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, List, Dict, Tuple

import numpy as np
import cv2
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.websockets import WebSocketDisconnect


# Small live frames are slower when OpenCV and PyTorch each create a full CPU worker pool.
# Keep the defaults bounded; deployment PCs can override them after benchmarking.
CPU_THREAD_COUNT = max(1, int(os.getenv("YOLO_CPU_THREADS", str(min(4, os.cpu_count() or 4)))))
OPENCV_THREAD_COUNT = max(1, int(os.getenv("OPENCV_THREADS", "1")))
cv2.setNumThreads(OPENCV_THREAD_COUNT)

try:
    import torch

    torch.set_num_threads(CPU_THREAD_COUNT)
    torch.set_num_interop_threads(1)
except Exception as e:
    print(f"CPU thread tuning skipped: {e}")


# -------------------------
# Config
# -------------------------
# Resolve the default model beside this file so startup works from either the project root
# or the Server folder. An explicit YOLO_MODEL path still takes priority.
MODEL_PATH = os.getenv(
    "YOLO_MODEL",
    str(Path(__file__).resolve().parent / "yolov8n-seg.pt"),
)

# Default inference thresholds shared by HTTP endpoints and the WebSocket path.
CONF_THRESHOLD_DEFAULT = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_DEFAULT = float(os.getenv("IOU_THRESHOLD", "0.5"))
IMGSZ_DEFAULT = int(os.getenv("IMGSZ", "0"))

# Output folder where summaries, frames, object logs, and videos are written.
SAVE_DIR_NAME = os.getenv("SAVE_DIR", "runs_server")
SAVE_DIR = str((Path(__file__).resolve().parent / SAVE_DIR_NAME).resolve())
os.makedirs(SAVE_DIR, exist_ok=True)
print("SAVE_DIR:", SAVE_DIR)

# Default detection limits and polygon simplification settings.
TOPK_DEFAULT = int(os.getenv("TOPK_DEFAULT", "10"))
SIMPLIFY_EPS_PX_DEFAULT = float(os.getenv("SIMPLIFY_EPS_PX", "3.0"))
MAX_OUTLINE_POINTS_DEFAULT = int(os.getenv("MAX_OUTLINE_POINTS", "900"))
CONTOUR_SAMPLE_EVERY_DEFAULT = int(os.getenv("CONTOUR_SAMPLE_EVERY", "6"))

# Default live streaming cadence and output video frame rate.
WS_PROCESS_EVERY_DEFAULT = int(os.getenv("WS_PROCESS_EVERY", "2"))
WS_OUTPUT_FPS_DEFAULT = float(os.getenv("WS_OUTPUT_FPS", "30.0"))

# YOLO inference is serialized so multiple requests do not fight over the same model object.
INFER_LOCK = asyncio.Lock()


# -------------------------
# Model loading
# -------------------------
def _load_model() -> Any:
    """Load the YOLO model once so all routes share the same inference object."""
    from ultralytics import YOLO  # type: ignore
    return YOLO(MODEL_PATH)

try:
    model = _load_model()
except Exception as e:
    raise RuntimeError(
        f"Failed to load YOLO model at '{MODEL_PATH}'. "
        f"Put the .pt file next to main.py or set YOLO_MODEL env var. Error: {e}"
    )

try:
    # Initialize the tracker and inference graph before the first HoloLens frame arrives.
    model.track(
        np.zeros((216, 384, 3), dtype=np.uint8),
        imgsz=256,
        persist=False,
        tracker="bytetrack.yaml",
        verbose=False,
    )
except Exception as e:
    print(f"YOLO warm-up skipped: {e}")

print("\n=== YOLO MODEL LOADED ===")
print("MODEL_PATH:", MODEL_PATH)
print("========================\n")


# -------------------------
# App
# -------------------------
app = FastAPI(title="HoloLens Segmentation Server", version="3.4-WS-SHAPE-3D-FIXED")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/runs", StaticFiles(directory=SAVE_DIR), name="runs")


# -------------------------
# Helpers (general)
# -------------------------
def _safe_id(s: str) -> str:
    """Keep request identifiers safe for filenames and URLs."""
    return "".join(c for c in s if c.isalnum() or c in ("-", "_"))[:64]

def _safe_filename(name: str) -> str:
    """Convert uploaded names into short filesystem-safe names."""
    name = name.strip().replace(" ", "_")
    return "".join(c for c in name if c.isalnum() or c in ("_", "-", "."))[:80]

def _append_jsonl(path: str, obj: Any) -> None:
    """Append one JSON object as a single line for frame-by-frame logs."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _timestamp_base(request_id: Optional[str]) -> str:
    """Build a unique output filename prefix from the current time and request id."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    rid = _safe_id(request_id) if request_id else "noid"
    return f"{ts}_{rid}"

def _save_json_file(path: str, obj: Any) -> None:
    """Write a pretty JSON file used by saved route responses and summaries."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def _write_bytes(path: str, data: bytes) -> None:
    """Write raw binary data such as uploaded images or videos."""
    with open(path, "wb") as f:
        f.write(data)

def _write_text(path: str, text: str) -> None:
    """Write text data such as metadata JSON submitted by Unity."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def _get_label(model_obj: Any, cls_id: int) -> str:
    """Resolve a YOLO class id into a human-readable label."""
    try:
        names = model_obj.names
        if isinstance(names, dict):
            return names.get(cls_id, str(cls_id))
        if isinstance(names, list) and 0 <= cls_id < len(names):
            return names[cls_id]
    except Exception:
        pass
    return str(cls_id)

def _parse_conf(conf: Optional[float], conf_threshold: Optional[float]) -> float:
    """Accept either API parameter name and fall back to the configured confidence."""
    if conf is not None:
        return float(conf)
    if conf_threshold is not None:
        return float(conf_threshold)
    return float(CONF_THRESHOLD_DEFAULT)

def _decode_rgb_bytes_to_bgr(img_bytes: bytes) -> np.ndarray:
    """Decode uploaded RGB image bytes into OpenCV's BGR array format."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode RGB bytes (expected JPG/PNG)")
    return frame


def _decode_live_rgb_packet(meta: Dict[str, Any], image_bytes: bytes) -> np.ndarray:
    """Decode a WebSocket image, including the low-latency raw HoloLens BGRA8 path."""
    image_format = str(
        meta.get("imageFormat", meta.get("image_format", meta.get("rgbFormat", "jpeg")))
        or "jpeg"
    ).strip().lower()

    if image_format not in ("bgra8", "raw_bgra8"):
        return _decode_rgb_bytes_to_bgr(image_bytes)

    width = int(meta.get("width", 0) or 0)
    height = int(meta.get("height", 0) or 0)
    row_stride = int(meta.get("rowStride", meta.get("row_stride", 0)) or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Raw BGRA8 frame is missing width or height")

    packed_stride = width * 4
    if row_stride <= 0:
        row_stride = packed_stride
    if row_stride < packed_stride:
        raise ValueError(f"Raw BGRA8 row stride {row_stride} is smaller than {packed_stride}")

    required = row_stride * height
    if len(image_bytes) < required:
        raise ValueError(f"Raw BGRA8 payload is {len(image_bytes)} bytes; expected at least {required}")

    rows = np.frombuffer(image_bytes, dtype=np.uint8, count=required).reshape(height, row_stride)
    bgra = rows[:, :packed_stride].reshape(height, width, 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

def _decode_depth_png_bytes(depth_bytes: bytes) -> np.ndarray:
    """Decode a depth PNG into a single-channel array."""
    depth = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError("Failed to decode depth PNG bytes")
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    return depth

def _encode_live_annotated_jpeg_b64(
    frame_bgr: np.ndarray,
    max_width: int = 960,
    quality: int = 70,
) -> str:
    """Downscale and encode an annotated frame for optional live WebSocket preview."""
    if frame_bgr is None:
        return ""

    img = frame_bgr
    try:
        h, w = img.shape[:2]
        if max_width > 0 and w > max_width:
            scale = float(max_width) / float(max(1, w))
            new_size = (int(round(w * scale)), int(round(h * scale)))
            img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

        q = int(np.clip(int(quality), 20, 95))
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return ""
        return base64.b64encode(enc.tobytes()).decode("ascii")
    except Exception:
        return ""

async def _recv_text_json(ws: WebSocket) -> Dict[str, Any]:
    """Read a WebSocket text message and require it to be a JSON object."""
    txt = await ws.receive_text()
    obj = json.loads(txt) if txt else {}
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object (dict)")
    return obj


# -------------------------
# Geometry helpers
# -------------------------
def _bbox_xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """Convert center-width-height box coordinates to corner coordinates."""
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return x1, y1, x2, y2

def _bbox_center_xywh_to_tlwh(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """Convert center-width-height box coordinates to top-left-width-height."""
    x = cx - w / 2.0
    y = cy - h / 2.0
    return x, y, w, h

def _bbox_tlwh_to_corners_px(x: float, y: float, w: float, h: float) -> List[Dict[str, float]]:
    """Return the four pixel corners of a top-left-width-height box."""
    return [
        {"x": float(x),     "y": float(y)},
        {"x": float(x + w), "y": float(y)},
        {"x": float(x),     "y": float(y + h)},
        {"x": float(x + w), "y": float(y + h)},
    ]


# -------------------------
# Polygon helpers
# -------------------------
def _to_xy_dicts(poly: Optional[List[List[float]]]) -> Optional[List[Dict[str, float]]]:
    """Convert raw polygon point arrays into dictionaries used in JSON responses."""
    if not poly:
        return None
    out: List[Dict[str, float]] = []
    for p in poly:
        if not p or len(p) < 2:
            continue
        out.append({"x": float(p[0]), "y": float(p[1])})
    return out if out else None

def _simplify_poly_px(
    outline_px: Optional[List[Dict[str, float]]],
    epsilon_px: float,
    max_points: int
) -> Optional[List[Dict[str, float]]]:
    """Simplify a pixel polygon so Unity receives fewer outline points."""
    if not outline_px or len(outline_px) < 10:
        return outline_px

    # OpenCV expects contours as an Nx1x2 float array.
    pts = np.array([[p["x"], p["y"]] for p in outline_px], dtype=np.float32).reshape(-1, 1, 2)
    eps = float(max(0.5, epsilon_px))
    approx = cv2.approxPolyDP(pts, epsilon=eps, closed=True).reshape(-1, 2)

    # Keep a hard point limit because WebSocket payload size affects live latency.
    if max_points > 0 and approx.shape[0] > max_points:
        step = int(np.ceil(approx.shape[0] / max_points))
        approx = approx[::step]

    return [{"x": float(x), "y": float(y)} for (x, y) in approx]

def _outline_px_to_norm(outline_px: List[Dict[str, float]], w: int, h: int) -> List[Dict[str, float]]:
    """Convert pixel outline points into normalized image coordinates."""
    return [{"x": float(p["x"]) / max(1.0, w), "y": float(p["y"]) / max(1.0, h)} for p in outline_px]

def _decimate_poly_norm(outline_norm: List[Dict[str, float]], max_points: int) -> List[Dict[str, float]]:
    """Reduce a normalized polygon by regularly sampling points."""
    if max_points <= 0 or len(outline_norm) <= max_points:
        return outline_norm
    step = int(np.ceil(len(outline_norm) / max_points))
    return outline_norm[::max(1, step)]


# -------------------------
# Colors + drawing
# -------------------------
_PALETTE_BGR = [
    (255, 255, 255),
    (0, 255, 0),
    (0, 255, 255),
    (255, 0, 0),
    (255, 0, 255),
    (255, 128, 0),
    (128, 255, 0),
    (0, 128, 255),
    (128, 0, 255),
    (0, 0, 255),
]

def _color_for(cls_id: int, idx: int) -> Tuple[int, int, int]:
    """Pick a stable display color for a class and detection index."""
    k = (int(cls_id) * 7 + int(idx)) % len(_PALETTE_BGR)
    return _PALETTE_BGR[k]

def _color_for_track(track_id: int, cls_id: int) -> Tuple[int, int, int]:
    """Pick a stable display color for tracked detections across frames."""
    k = (int(track_id) * 17 + int(cls_id) * 7) % len(_PALETTE_BGR)
    return _PALETTE_BGR[k]

def _draw_polyline_cv(frame_bgr: np.ndarray, pts_px: List[Dict[str, float]], color_bgr=(255, 255, 255), thickness: int = 4):
    """Draw a closed segmentation outline on an OpenCV BGR frame."""
    if not pts_px or len(pts_px) < 3:
        return
    arr = np.array([[int(round(p["x"])), int(round(p["y"]))] for p in pts_px], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame_bgr, [arr], isClosed=True, color=color_bgr, thickness=int(thickness), lineType=cv2.LINE_AA)

def _draw_label_cv(frame_bgr: np.ndarray, x: int, y: int, text: str, color_bgr: Tuple[int, int, int]):
    """Draw a readable label box near the detected object."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    x0 = max(0, x)
    y0 = max(0, y - th - baseline - 2 * pad)
    x1 = min(frame_bgr.shape[1] - 1, x0 + tw + 2 * pad)
    y1 = min(frame_bgr.shape[0] - 1, y0 + th + baseline + 2 * pad)
    cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), color_bgr, thickness=-1)
    cv2.putText(frame_bgr, text, (x0 + pad, y1 - pad - baseline), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame_bgr, text, (x0 + pad, y1 - pad - baseline), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

def _draw_bbox_cv(frame_bgr: np.ndarray, bbox_px_xywh: Dict[str, float], color_bgr: Tuple[int, int, int], thickness: int = 2):
    """Draw a center-format bounding box on an OpenCV frame."""
    cx = float(bbox_px_xywh["cx"]); cy = float(bbox_px_xywh["cy"])
    w = float(bbox_px_xywh["w"]);  h = float(bbox_px_xywh["h"])
    x1, y1, x2, y2 = _bbox_xywh_to_xyxy(cx, cy, w, h)
    cv2.rectangle(frame_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color_bgr, int(thickness))

def _draw_bbox_tlwh(frame_bgr: np.ndarray, x: float, y: float, w: float, h: float, color_bgr: Tuple[int, int, int], thickness: int = 2):
    """Draw a top-left-format bounding box on an OpenCV frame."""
    cv2.rectangle(frame_bgr, (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h))), color_bgr, int(thickness))

def _label_xy_from_outline(outline_px: List[Dict[str, float]], img_w: int, img_h: int) -> Tuple[int, int]:
    """Choose a safe label anchor at the top-left of an outline."""
    if not outline_px:
        return 0, 0
    xs = [float(p["x"]) for p in outline_px if "x" in p]
    ys = [float(p["y"]) for p in outline_px if "y" in p]
    if not xs or not ys:
        return 0, 0
    x = int(max(0, min(img_w - 1, round(min(xs)))))
    y = int(max(0, min(img_h - 1, round(min(ys)))))
    return x, y


# -------------------------
# 3D helpers (intrinsics + pose)
# -------------------------
def _parse_intrinsics(meta: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Read camera intrinsics from scene metadata."""
    intr = meta.get("intrinsics") or {}
    fx = float(intr["fx"]); fy = float(intr["fy"])
    cx = float(intr["cx"]); cy = float(intr["cy"])
    return fx, fy, cx, cy

def _mat4_from_any(m: Any) -> np.ndarray:
    """Normalize a flat or nested 4x4 matrix into a NumPy matrix."""
    arr = np.array(m, dtype=np.float64)
    if arr.size == 16:
        arr = arr.reshape(4, 4)
    if arr.shape != (4, 4):
        raise ValueError("camera_to_world must be 4x4 (flat 16 or nested 4x4)")
    return arr

def _decode_depth_png_to_meters(depth_bytes: bytes) -> np.ndarray:
    """Decode a depth PNG and return depth values in meters."""
    data = np.frombuffer(depth_bytes, dtype=np.uint8)
    depth = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError("Could not decode depth image")
    if depth.ndim != 2:
        raise ValueError(f"Depth must be single-channel, got shape {depth.shape}")
    if depth.dtype == np.uint16:
        return depth.astype(np.float32) / 1000.0
    if depth.dtype == np.float32:
        return depth
    raise ValueError(f"Unsupported depth dtype: {depth.dtype}")

def _median_depth_in_window(depth: np.ndarray, x: int, y: int, r: int = 2) -> float:
    """Sample robust depth around a pixel to reduce single-pixel noise."""
    H, W = depth.shape[:2]
    x0 = max(0, x - r); x1 = min(W, x + r + 1)
    y0 = max(0, y - r); y1 = min(H, y + r + 1)
    patch = depth[y0:y1, x0:x1].astype(np.float32)
    vals = patch[patch > 0]
    if vals.size == 0:
        return 0.0
    return float(np.median(vals))

def _depth_raw_to_meters(d_raw: float, depth_is_mm: bool, depth_scale: float) -> float:
    """Convert a raw depth value to meters using client metadata."""
    if d_raw <= 0:
        return 0.0
    d_m = (d_raw / 1000.0) if depth_is_mm else d_raw
    return float(d_m) * float(depth_scale)

def _quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert a Unity-style quaternion into a rotation matrix."""
    n = float(np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw))
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n

    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz

    return np.array([
        [1.0 - 2.0*(yy + zz), 2.0*(xy - wz),       2.0*(xz + wy)],
        [2.0*(xy + wz),       1.0 - 2.0*(xx + zz), 2.0*(yz - wx)],
        [2.0*(xz - wy),       2.0*(yz + wx),       1.0 - 2.0*(xx + yy)],
    ], dtype=np.float64)

def _try_parse_ws_pose(meta: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract camera pose from WebSocket metadata using matrix data when available."""

    # Prefer the full camera-to-world matrix because it preserves Unity's exact pose.
    for key in ("camera_to_world", "cameraToWorld", "camToWorld", "c2w"):
        m = meta.get(key, None)
        if m is not None:
            try:
                M = _mat4_from_any(m).astype(np.float64)
                R = M[:3, :3]
                t = M[:3, 3]
                return R, t
            except Exception:
                pass

    # Fall back to position and quaternion when the matrix is not present.
    pose = meta.get("cameraPose") or meta.get("camera_pose")
    if not isinstance(pose, dict):
        return None

    pos = pose.get("position")
    rot = pose.get("rotation")
    if not isinstance(pos, dict) or not isinstance(rot, dict):
        return None

    try:
        tx = float(pos.get("x", 0.0))
        ty = float(pos.get("y", 0.0))
        tz = float(pos.get("z", 0.0))
        qx = float(rot.get("x", 0.0))
        qy = float(rot.get("y", 0.0))
        qz = float(rot.get("z", 0.0))
        qw = float(rot.get("w", 1.0))
    except Exception:
        return None

    R = _quat_to_rotmat(qx, qy, qz, qw)
    t = np.array([tx, ty, tz], dtype=np.float64)
    return R, t

def _try_parse_ws_intrinsics(meta: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    """Extract focal length and principal point values from frame metadata."""
    def _get(d: Dict[str, Any], k: str) -> Optional[float]:
        """Read a numeric metadata field without throwing on malformed values."""
        try:
            v = d.get(k, None)
            return None if v is None else float(v)
        except Exception:
            return None

    # Unity normally sends intrinsics as flat fields in the frame header.
    fx = _get(meta, "fx"); fy = _get(meta, "fy"); cx = _get(meta, "cx"); cy = _get(meta, "cy")
    if fx and fy and fx > 1e-6 and fy > 1e-6:
        return fx, fy, float(cx or 0.0), float(cy or 0.0)

    # Some clients nest intrinsics under an "intrinsics" object.
    intr = meta.get("intrinsics")
    if isinstance(intr, dict):
        fx = _get(intr, "fx"); fy = _get(intr, "fy"); cx = _get(intr, "cx"); cy = _get(intr, "cy")
        if fx and fy and fx > 1e-6 and fy > 1e-6:
            return fx, fy, float(cx or 0.0), float(cy or 0.0)

    return None

def build_detection_dict(track_id: int, label: str, cls_id: int, conf: float) -> dict:
    """
    Create a detection dict with both nested ray fields and flat compatibility ray fields.
    Unity scripts can read either shape depending on which parser is active in the scene.
    """
    det = {
        # Main fields identify the detection and its class.
        "trackId": track_id,
        "label": label,
        "classId": cls_id,
        "score": float(conf),

        # Depth and world fields start empty until a later placement step fills them.
        "hasDepth": False,
        "depthMeters": None,
        "hasWorld": False,
        "wx": None, "wy": None, "wz": None,

        # Nested ray format is the preferred shape for current Unity code.
        "ray": None,

        # Flat aliases keep compatibility with Unity scripts that read simple fields.
        "track_id": track_id,
        "lab": label,
        "class_id": cls_id,
        "conf": float(conf),

        "has_depth": False,
        "depth_meters": None,
        "has_world": False,

        # Flat ray aliases mirror the nested ray fields for compatibility.
        "ray_ox": 0.0, "ray_oy": 0.0, "ray_oz": 0.0,
        "ray_dx": 0.0, "ray_dy": 0.0, "ray_dz": 0.0,

        "missing3dReason": "",
    }
    return det


def _pixel_ray_cam_imYdown(x_px: float, y_px: float, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Build a camera-space ray from image pixels where image Y points downward."""
    dx = (x_px - cx) / fx
    dy = (y_px - cy) / fy
    return np.array([dx, dy, 1.0], dtype=np.float64)

def _ray_to_unity_cam_local(ray_imYdown: np.ndarray) -> np.ndarray:
    """Convert image-down camera coordinates into Unity camera-local coordinates."""
    return np.array([ray_imYdown[0], -ray_imYdown[1], ray_imYdown[2]], dtype=np.float64)


def _pixel_ray_cam_local_unity(
    meta: Dict[str, Any],
    x_px: float,
    y_px: float,
    image_width: int,
    image_height: int,
    intr: Tuple[float, float, float, float],
) -> np.ndarray:
    """Build a Unity-local camera ray, preferring HoloLens' calibrated unprojection grid."""
    try:
        cols = int(meta.get("unprojectionGridCols", meta.get("unprojection_grid_cols", 0)) or 0)
        rows = int(meta.get("unprojectionGridRows", meta.get("unprojection_grid_rows", 0)) or 0)
        values = meta.get("unprojectionGridXY", meta.get("unprojection_grid_xy"))
        grid = np.asarray(values, dtype=np.float64)

        if cols >= 2 and rows >= 2 and grid.size == cols * rows * 2 and np.all(np.isfinite(grid)):
            grid = grid.reshape(rows, cols, 2)
            gx = float(np.clip(x_px / max(1.0, image_width - 1.0), 0.0, 1.0)) * (cols - 1)
            gy = float(np.clip(y_px / max(1.0, image_height - 1.0), 0.0, 1.0)) * (rows - 1)
            x0 = min(cols - 1, int(np.floor(gx)))
            y0 = min(rows - 1, int(np.floor(gy)))
            x1 = min(cols - 1, x0 + 1)
            y1 = min(rows - 1, y0 + 1)
            tx = gx - x0
            ty = gy - y0

            top = grid[y0, x0] * (1.0 - tx) + grid[y0, x1] * tx
            bottom = grid[y1, x0] * (1.0 - tx) + grid[y1, x1] * tx
            xy = top * (1.0 - ty) + bottom * ty
            return np.array([float(xy[0]), float(xy[1]), 1.0], dtype=np.float64)
    except Exception:
        pass

    fx, fy, cx, cy = intr
    return _ray_to_unity_cam_local(_pixel_ray_cam_imYdown(x_px, y_px, fx, fy, cx, cy))


def _world_from_local_camera_ray(
    ray_u: np.ndarray,
    depth_m: float,
    depth_mode: str,
    rotation_world_from_camera: np.ndarray,
    camera_origin_world: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project a calibrated Unity-local camera ray into world space using range or forward-Z depth."""
    ray_u = np.asarray(ray_u, dtype=np.float64)
    ray_norm = ray_u / max(1e-12, float(np.linalg.norm(ray_u)))
    world_dir = rotation_world_from_camera @ ray_norm
    world_dir = world_dir / max(1e-12, float(np.linalg.norm(world_dir)))

    if depth_mode == "z":
        local_point = ray_u * (float(depth_m) / max(1e-12, float(ray_u[2])))
        world_point = camera_origin_world + rotation_world_from_camera @ local_point
    else:
        world_point = camera_origin_world + world_dir * float(depth_m)
    return world_point, world_dir

def _world_from_range(x_px: float, y_px: float, range_m: float,
                      fx: float, fy: float, cx: float, cy: float,
                      R_world_from_camLocalUnity: np.ndarray, t_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project an image pixel into world space when depth is distance along the ray."""
    ray = _pixel_ray_cam_imYdown(x_px, y_px, fx, fy, cx, cy)
    ray_u = _ray_to_unity_cam_local(ray)
    n = float(np.linalg.norm(ray_u))
    if n <= 1e-12:
        world_dir = R_world_from_camLocalUnity @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        world_dir = R_world_from_camLocalUnity @ (ray_u / n)

    world_dir_n = world_dir / max(1e-12, float(np.linalg.norm(world_dir)))
    world_pt = t_world + world_dir_n * float(range_m)
    return world_pt, world_dir_n

def _world_from_z(x_px: float, y_px: float, z_m: float,
                  fx: float, fy: float, cx: float, cy: float,
                  R_world_from_camLocalUnity: np.ndarray, t_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project an image pixel into world space when depth is camera forward Z."""
    ray = _pixel_ray_cam_imYdown(x_px, y_px, fx, fy, cx, cy)
    X = ray[0] * z_m
    Y = ray[1] * z_m
    Z = z_m
    local_u = np.array([X, -Y, Z], dtype=np.float64)
    world_pt = t_world + (R_world_from_camLocalUnity @ local_u)

    dir_u = _ray_to_unity_cam_local(ray)
    dir_u = dir_u / max(1e-12, float(np.linalg.norm(dir_u)))
    world_dir = R_world_from_camLocalUnity @ dir_u
    world_dir = world_dir / max(1e-12, float(np.linalg.norm(world_dir)))
    return world_pt, world_dir

def _backproject_points_px_to_world(
    points_px_xy: List[Dict[str, float]],
    depth_frame: np.ndarray,
    rgb_size: Tuple[int, int],
    fx: float, fy: float, cx: float, cy: float,
    cam_to_world: np.ndarray,
    depth_is_mm: bool,
    depth_scale: float,
    sample_radius: int = 2,
    depth_mode: str = "range",
    cam_to_world_is_unity: bool = True
) -> List[Dict[str, float]]:
    """Backproject individual 2D points into world space using the depth image."""
    w_rgb, h_rgb = rgb_size
    H, W = depth_frame.shape[:2]
    out: List[Dict[str, float]] = []

    c2w = cam_to_world.astype(np.float64)

    for p in points_px_xy:
        # Scale RGB pixel coordinates into the depth image resolution.
        x_rgb = float(p["x"])
        y_rgb = float(p["y"])

        xd = int(np.clip(round(x_rgb * (W / max(1.0, w_rgb))), 0, W - 1))
        yd = int(np.clip(round(y_rgb * (H / max(1.0, h_rgb))), 0, H - 1))

        d_raw = _median_depth_in_window(depth_frame, xd, yd, r=int(sample_radius))
        d_m = _depth_raw_to_meters(d_raw, bool(depth_is_mm), float(depth_scale))
        if d_m <= 0:
            out.append({"x": float("nan"), "y": float("nan"), "z": float("nan")})
            continue

        ray = _pixel_ray_cam_imYdown(x_rgb, y_rgb, fx, fy, cx, cy)

        # Range mode walks along the camera ray; Z mode treats depth as forward distance.
        if depth_mode.lower() == "z":
            X = ray[0] * d_m
            Y = ray[1] * d_m
            Z = d_m
            local = np.array([X, -Y, Z, 1.0], dtype=np.float64) if cam_to_world_is_unity else np.array([X, Y, Z, 1.0], dtype=np.float64)
        else:
            if cam_to_world_is_unity:
                dir_u = _ray_to_unity_cam_local(ray)
                dir_u = dir_u / max(1e-12, float(np.linalg.norm(dir_u)))
                local = np.array([dir_u[0]*d_m, dir_u[1]*d_m, dir_u[2]*d_m, 1.0], dtype=np.float64)
            else:
                dir_d = ray / max(1e-12, float(np.linalg.norm(ray)))
                local = np.array([dir_d[0]*d_m, dir_d[1]*d_m, dir_d[2]*d_m, 1.0], dtype=np.float64)

        world = c2w @ local
        out.append({"x": float(world[0]), "y": float(world[1]), "z": float(world[2])})

    return out

def _backproject_outline_px_to_world(
    outline_px_xy: List[Dict[str, float]],
    depth_frame: np.ndarray,
    rgb_size: Tuple[int, int],
    fx: float, fy: float, cx: float, cy: float,
    cam_to_world: np.ndarray,
    depth_is_mm: bool = True,
    depth_scale: float = 1.0,
    depth_mode: str = "range",
    cam_to_world_is_unity: bool = True
) -> List[Dict[str, float]]:
    """Backproject a segmentation outline into world-space points."""
    w_rgb, h_rgb = rgb_size
    H, W = depth_frame.shape[:2]
    out: List[Dict[str, float]] = []
    c2w = cam_to_world.astype(np.float64)

    for p in outline_px_xy:
        # Each outline point samples depth at the matching depth-map coordinate.
        x_rgb = float(p["x"])
        y_rgb = float(p["y"])

        xd = int(np.clip(round(x_rgb * (W / max(1.0, w_rgb))), 0, W - 1))
        yd = int(np.clip(round(y_rgb * (H / max(1.0, h_rgb))), 0, H - 1))

        d_raw = float(depth_frame[yd, xd])
        d_m = _depth_raw_to_meters(d_raw, bool(depth_is_mm), float(depth_scale))
        if d_m <= 0:
            continue

        ray = _pixel_ray_cam_imYdown(x_rgb, y_rgb, fx, fy, cx, cy)

        # Support both depth conventions because HoloLens depth sources can differ.
        if depth_mode.lower() == "z":
            X = ray[0] * d_m
            Y = ray[1] * d_m
            Z = d_m
            local = np.array([X, -Y, Z, 1.0], dtype=np.float64) if cam_to_world_is_unity else np.array([X, Y, Z, 1.0], dtype=np.float64)
        else:
            if cam_to_world_is_unity:
                dir_u = _ray_to_unity_cam_local(ray)
                dir_u = dir_u / max(1e-12, float(np.linalg.norm(dir_u)))
                local = np.array([dir_u[0]*d_m, dir_u[1]*d_m, dir_u[2]*d_m, 1.0], dtype=np.float64)
            else:
                dir_d = ray / max(1e-12, float(np.linalg.norm(ray)))
                local = np.array([dir_d[0]*d_m, dir_d[1]*d_m, dir_d[2]*d_m, 1.0], dtype=np.float64)

        world = c2w @ local
        if np.isfinite(world[:3]).all():
            out.append({"x": float(world[0]), "y": float(world[1]), "z": float(world[2])})

    return out


# -------------------------
# Detection helpers
# -------------------------
def _detect_boxes_from_bgr(frame_bgr: np.ndarray, conf_thr: float, topk: int, iou: float = 0.5, imgsz: int = 0) -> List[Dict[str, Any]]:
    """Run YOLO box detection and return normalized and pixel boxes."""
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    kwargs: Dict[str, Any] = {"verbose": False, "conf": float(conf_thr), "iou": float(iou)}
    if int(imgsz) > 0:
        kwargs["imgsz"] = int(imgsz)

    results = model(frame_rgb, **kwargs)
    if not results:
        return []

    # Ultralytics stores detections in the first result for a single image.
    r0 = results[0]
    boxes = getattr(r0, "boxes", None)
    if boxes is None:
        return []

    dets: List[Dict[str, Any]] = []
    for box in boxes:
        # Convert each YOLO box into the JSON shape expected by Unity.
        conf_val = float(box.conf[0].item())
        if conf_val < conf_thr:
            continue

        cls_id = int(box.cls[0].item())
        label = _get_label(model, cls_id)

        cx, cy, bw, bh = box.xywh[0].tolist()
        bbox_px = {"cx": float(cx), "cy": float(cy), "w": float(bw), "h": float(bh)}
        bbox_norm = {"cx": float(cx) / w, "cy": float(cy) / h, "w": float(bw) / w, "h": float(bh) / h}

        dets.append({
            "label": label,
            "class_id": cls_id,
            "confidence": conf_val,
            "bbox_px_xywh": bbox_px,
            "bbox_norm_xywh": bbox_norm,
        })

    dets.sort(key=lambda d: float(d["confidence"]), reverse=True)
    if topk > 0 and len(dets) > topk:
        dets = dets[:topk]
    return dets

def _segment_frame_outlines_from_bgr(
    frame_bgr: np.ndarray,
    conf_thr: float,
    topk: int,
    simplify_eps_px: float,
    max_outline_points: int,
    iou: float = 0.5,
    imgsz: int = 0,
) -> List[Dict[str, Any]]:
    """Run YOLO segmentation and return simplified outlines for Unity and saved videos."""
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    kwargs: Dict[str, Any] = {"verbose": False, "conf": float(conf_thr), "iou": float(iou)}
    if int(imgsz) > 0:
        kwargs["imgsz"] = int(imgsz)

    results = model(frame_rgb, **kwargs)
    if not results:
        return []

    r0 = results[0]
    boxes = getattr(r0, "boxes", None)
    masks = getattr(r0, "masks", None)
    if boxes is None or masks is None:
        return []

    masks_xy = getattr(masks, "xy", None)
    masks_xyn = getattr(masks, "xyn", None)

    dets: List[Dict[str, Any]] = []
    for i, box in enumerate(boxes):
        # Use the box score and matching mask index for each segmented object.
        conf_val = float(box.conf[0].item())
        if conf_val < conf_thr:
            continue

        cls_id = int(box.cls[0].item())
        label = _get_label(model, cls_id)

        cx, cy, bw, bh = box.xywh[0].tolist()
        bbox_px = {"cx": float(cx), "cy": float(cy), "w": float(bw), "h": float(bh)}
        bbox_norm = {"cx": float(cx) / w, "cy": float(cy) / h, "w": float(bw) / w, "h": float(bh) / h}

        outline_px = None
        outline_norm = None

        # Ultralytics can provide both pixel and normalized mask polygons.
        if masks_xy is not None and i < len(masks_xy) and masks_xy[i] is not None:
            outline_px = _to_xy_dicts(masks_xy[i].tolist())
        if masks_xyn is not None and i < len(masks_xyn) and masks_xyn[i] is not None:
            outline_norm = _to_xy_dicts(masks_xyn[i].tolist())

        if outline_px is not None:
            outline_px = _simplify_poly_px(outline_px, simplify_eps_px, max_outline_points)

        if outline_px is None or len(outline_px) < 3:
            continue

        # If normalized data is absent, derive it from the simplified pixel outline.
        if outline_norm is None:
            outline_norm = _outline_px_to_norm(outline_px, w, h)

        dets.append({
            "label": label,
            "class_id": cls_id,
            "confidence": conf_val,
            "bbox_px_xywh": bbox_px,
            "bbox_norm_xywh": bbox_norm,
            "outline_px_xy": outline_px,
            "outline_norm_xy": outline_norm,
        })

    dets.sort(key=lambda d: float(d["confidence"]), reverse=True)
    if topk > 0 and len(dets) > topk:
        dets = dets[:topk]
    return dets


# -------------------------
# Depth loaders (video)
# -------------------------
def _natural_key(s: str):
    """Sort filenames with embedded numbers in human frame order."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def _load_depth_npz_bytes(npz_bytes: bytes) -> np.ndarray:
    """Load a depth video stored as a NumPy archive with a depth array."""
    try:
        with np.load(io.BytesIO(npz_bytes)) as data:
            if "depth" not in data:
                raise HTTPException(status_code=400, detail="depth_npz must contain array named 'depth'")
            depth = data["depth"]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed reading depth_npz: {e}")

    if depth.ndim != 3:
        raise HTTPException(status_code=400, detail=f"depth array must be (T,H,W). Got shape={depth.shape}")
    return depth

def _load_depth_zip_pngs(zip_bytes: bytes) -> np.ndarray:
    """Load a sequence of depth PNG frames from a zip file."""
    with tempfile.TemporaryDirectory() as td:
        zpath = Path(td) / "depth.zip"
        zpath.write_bytes(zip_bytes)
        outdir = Path(td) / "unz"
        outdir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(outdir)

        # Read frames in natural filename order so depth stays aligned with video time.
        pngs = [p for p in outdir.rglob("*") if p.suffix.lower() == ".png"]
        if not pngs:
            raise HTTPException(status_code=400, detail="depth_zip must contain PNG depth frames")

        pngs = sorted(pngs, key=lambda p: _natural_key(p.name))

        frames = []
        for p in pngs:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3:
                img = img[:, :, 0]
            frames.append(img)

        if not frames:
            raise HTTPException(status_code=400, detail="No readable depth frames found in depth_zip")

        return np.stack(frames, axis=0)


# -------------------------
# Basic routes
# -------------------------
@app.get("/")
def root() -> Dict[str, Any]:
    """Return a small API description and the WebSocket protocol shape."""
    return {
        "ok": True,
        "model": MODEL_PATH,
        "conf_threshold_default": CONF_THRESHOLD_DEFAULT,
        "topk_default": TOPK_DEFAULT,
        "save_dir": SAVE_DIR,
        "files_url_prefix": "/runs/",
        "endpoints": [
            "/detect_square",
            "/detect_shape",
            "/detect_shape_video",
            "/scene",
            "/detect_square_3d",
            "/detect_square_3d_video",
            "/outline_3d",
            "/outline_3d_video",
            "/ws (websocket)",
        ],
        "ws_protocol": {
            "hello": {"type": "hello", "cfg": {"task": "shape", "process_every": 2, "conf": 0.25, "topk": 10, "want_annotated_video": True, "depth_mode": "range"}},
            "frame_header": {"type": "frame", "frameId": 0, "jpegBytesLen": 12345, "hasDepth": False},
            "then": "send RGB bytes (jpg/png) as a binary message; if hasDepth==true send depth PNG as another binary message",
            "server_reply": {"type": "result", "frameId": 0, "processed": True, "objects": []}
        }
    }

@app.get("/health")
def health() -> Dict[str, Any]:
    """Return a simple liveness response for local setup checks."""
    return {"ok": True, "time": datetime.now().isoformat()}


# =========================================================
# 2D: detect_square (bbox only)
# =========================================================
@app.post("/detect_square")
async def detect_square(
    file: UploadFile = File(...),
    request_id: Optional[str] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    conf_threshold: Optional[float] = Form(default=None),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    topk: int = Form(default=0),
) -> Dict[str, Any]:
    """Detect objects in one image and save a bounding-box result."""
    try:
        img_bytes = await file.read()
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty file upload")

        conf_thr = _parse_conf(conf, conf_threshold)

        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        rgb_bgr = np.array(pil)[:, :, ::-1].copy()
        h, w = rgb_bgr.shape[:2]

        async with INFER_LOCK:
            dets = _detect_boxes_from_bgr(rgb_bgr, float(conf_thr), int(topk), float(iou), int(imgsz))

        # Flatten each detection into fields used by the Unity compatibility scripts.
        detections = []
        for d in dets:
            bn = d["bbox_norm_xywh"]
            detections.append({
                "label": d["label"],
                "class_id": int(d["class_id"]),
                "confidence": float(d["confidence"]),
                "bbox_norm_xywh": bn,
                "cx": float(bn["cx"]), "cy": float(bn["cy"]), "w": float(bn["w"]), "h": float(bn["h"]),
            })

        base = _timestamp_base(request_id)
        out_orig = os.path.join(SAVE_DIR, f"{base}_orig.jpg")
        out_anno = os.path.join(SAVE_DIR, f"{base}_bbox.jpg")
        out_json = os.path.join(SAVE_DIR, f"{base}_square.json")

        pil.save(out_orig, quality=95)

        anno = rgb_bgr.copy()
        for idx, d in enumerate(dets):
            color = _color_for(d["class_id"], idx)
            _draw_bbox_cv(anno, d["bbox_px_xywh"], color_bgr=color, thickness=2)
            x1, y1, _, _ = _bbox_xywh_to_xyxy(d["bbox_px_xywh"]["cx"], d["bbox_px_xywh"]["cy"], d["bbox_px_xywh"]["w"], d["bbox_px_xywh"]["h"])
            _draw_label_cv(anno, int(x1), int(y1), f'{d["label"]} {d["confidence"]:.2f}', color)
        cv2.imwrite(out_anno, anno)

        # The response mirrors the saved JSON file so browser links and local files match.
        payload = {
            "ok": True,
            "request_id": request_id,
            "image": {"width": int(w), "height": int(h)},
            "conf_threshold": float(conf_thr),
            "detections": detections,
            "saved": {
                "orig_url": f"/runs/{os.path.basename(out_orig)}",
                "bbox_url": f"/runs/{os.path.basename(out_anno)}",
                "json_url": f"/runs/{os.path.basename(out_json)}",
            },
        }
        _save_json_file(out_json, payload)
        return payload

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# 2D: detect_shape (outline+label default; bbox optional)
# =========================================================
@app.post("/detect_shape")
async def detect_shape(
    file: UploadFile = File(...),
    request_id: Optional[str] = Form(default=None),
    conf: Optional[float] = Form(default=None),
    conf_threshold: Optional[float] = Form(default=None),
    topk: int = Form(default=1),
    simplify_eps_px: float = Form(default=SIMPLIFY_EPS_PX_DEFAULT),
    max_outline_points: int = Form(default=MAX_OUTLINE_POINTS_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    overlay_thickness: int = Form(default=6),
    draw_bbox: bool = Form(default=False),
) -> Dict[str, Any]:
    """Detect segmented objects in one image and save outline overlays."""
    try:
        img_bytes = await file.read()
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty file upload")

        conf_thr = _parse_conf(conf, conf_threshold)

        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        rgb_bgr = np.array(pil)[:, :, ::-1].copy()
        h, w = rgb_bgr.shape[:2]

        async with INFER_LOCK:
            dets = _segment_frame_outlines_from_bgr(
                rgb_bgr, float(conf_thr), int(topk),
                float(simplify_eps_px), int(max_outline_points),
                float(iou), int(imgsz)
            )

        anno = rgb_bgr.copy()
        detections_out = []
        for idx, d in enumerate(dets):
            # Draw only the outline and label unless the caller asks for boxes.
            color = _color_for(d["class_id"], idx)
            _draw_polyline_cv(anno, d["outline_px_xy"], color_bgr=color, thickness=int(overlay_thickness))
            if bool(draw_bbox):
                _draw_bbox_cv(anno, d["bbox_px_xywh"], color_bgr=color, thickness=2)
            x_lab, y_lab = _label_xy_from_outline(d["outline_px_xy"], w, h)
            _draw_label_cv(anno, x_lab, y_lab, f'{d["label"]} {d["confidence"]:.2f}', color)

            detections_out.append({
                "label": d["label"],
                "class_id": int(d["class_id"]),
                "confidence": float(d["confidence"]),
                "bbox_norm_xywh": d["bbox_norm_xywh"],
                "outline_norm_xy": d["outline_norm_xy"],
                "outline_px_xy": d["outline_px_xy"],
            })

        base = _timestamp_base(request_id)
        out_orig = os.path.join(SAVE_DIR, f"{base}_orig.jpg")
        out_anno = os.path.join(SAVE_DIR, f"{base}_anno_shape.jpg")
        out_json = os.path.join(SAVE_DIR, f"{base}_shape.json")

        pil.save(out_orig, quality=95)
        cv2.imwrite(out_anno, anno)

        payload = {
            "ok": True,
            "request_id": request_id,
            "image": {"width": int(w), "height": int(h)},
            "conf_threshold": float(conf_thr),
            "detections": detections_out,
            "saved": {
                "orig_url": f"/runs/{os.path.basename(out_orig)}",
                "anno_url": f"/runs/{os.path.basename(out_anno)}",
                "json_url": f"/runs/{os.path.basename(out_json)}",
            },
        }
        _save_json_file(out_json, payload)
        return payload

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# 2D: detect_shape_video
# =========================================================
@app.post("/detect_shape_video")
async def detect_shape_video(
    file: UploadFile = File(...),
    request_id: Optional[str] = Form(default=None),
    conf: float = Form(default=CONF_THRESHOLD_DEFAULT),
    topk: int = Form(default=TOPK_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    simplify_eps_px: float = Form(default=SIMPLIFY_EPS_PX_DEFAULT),
    max_outline_points: int = Form(default=MAX_OUTLINE_POINTS_DEFAULT),
    max_frames: int = Form(default=0),
    every_n: int = Form(default=1),
    overlay_thickness: int = Form(default=4),
    draw_bbox: bool = Form(default=False),
) -> Dict[str, Any]:
    """Process a video file frame by frame and save a 2D segmentation video."""
    try:
        vid_bytes = await file.read()
        if not vid_bytes:
            raise HTTPException(400, "Empty video upload")

        base = _timestamp_base(request_id)

        out_mp4 = os.path.join(SAVE_DIR, f"{base}_shape_video_anno.mp4")

        with tempfile.TemporaryDirectory() as td:
            suffix = Path(file.filename or "in.mp4").suffix or ".mp4"
            in_path = Path(td) / f"in{suffix}"
            in_path.write_bytes(vid_bytes)

            cap = cv2.VideoCapture(str(in_path))
            if not cap.isOpened():
                raise HTTPException(400, "Could not open input video")

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_mp4, fourcc, fps, (w, h))
            if not writer.isOpened():
                cap.release()
                raise HTTPException(500, "Could not create output mp4")

            frames_out: List[Dict[str, Any]] = []
            processed = 0
            frame_i = 0

            while True:
                # Read frames sequentially and optionally skip frames for faster offline tests.
                ok, frame = cap.read()
                if not ok:
                    break

                if every_n > 1 and (frame_i % every_n) != 0:
                    writer.write(frame)
                    frame_i += 1
                    continue

                processed += 1
                if max_frames > 0 and processed > max_frames:
                    break

                async with INFER_LOCK:
                    dets = _segment_frame_outlines_from_bgr(
                        frame, float(conf), int(topk),
                        float(simplify_eps_px), int(max_outline_points),
                        float(iou), int(imgsz)
                    )

                objs = []
                for idx, d in enumerate(dets):
                    # Store compact per-frame metadata while drawing the saved overlay video.
                    color = _color_for(d["class_id"], idx)
                    _draw_polyline_cv(frame, d["outline_px_xy"], color_bgr=color, thickness=int(overlay_thickness))
                    if bool(draw_bbox):
                        _draw_bbox_cv(frame, d["bbox_px_xywh"], color_bgr=color, thickness=2)
                    x_lab, y_lab = _label_xy_from_outline(d["outline_px_xy"], w, h)
                    _draw_label_cv(frame, x_lab, y_lab, f'{d["label"]} {d["confidence"]:.2f}', color)

                    bn = d["bbox_norm_xywh"]
                    objs.append({
                        "object_index": idx,
                        "label": d["label"],
                        "class_id": int(d["class_id"]),
                        "confidence": float(d["confidence"]),
                        "bbox_norm_xywh": bn,
                        "cx": float(bn["cx"]), "cy": float(bn["cy"]), "w": float(bn["w"]), "h": float(bn["h"]),
                    })

                writer.write(frame)
                frames_out.append({"frame_index": int(frame_i), "objects": objs})
                frame_i += 1

            cap.release()
            writer.release()

        out_json = os.path.join(SAVE_DIR, f"{base}_shape_video.json")
        payload = {
            "ok": True,
            "request_id": request_id,
            "video": {"width": int(w), "height": int(h), "fps": float(fps)},
            "processed_frames": int(len(frames_out)),
            "every_n": int(every_n),
            "max_frames": int(max_frames),
            "frames": frames_out,
            "saved": {
                "annotated_video_url": f"/runs/{os.path.basename(out_mp4)}",
                "json_url": f"/runs/{os.path.basename(out_json)}",
            },
        }
        _save_json_file(out_json, payload)
        return payload

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


# =========================================================
# Scene upload (store only)
# =========================================================
@app.post("/scene")
async def upload_scene(
    scene_raw: Optional[UploadFile] = File(default=None),
    scene_meta: Optional[str] = Form(default=None),
    scene_image: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    """Store scene-understanding files sent by Unity without running detection."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out: Dict[str, Any] = {"ok": True, "saved": {}}

    if scene_raw is not None:
        # Save the raw spatial scene file when Unity provides it.
        raw = await scene_raw.read()
        p = os.path.join(SAVE_DIR, f"scene_{ts}.su")
        _write_bytes(p, raw)
        out["saved"]["scene_raw_url"] = f"/runs/{os.path.basename(p)}"

    if scene_image is not None:
        # Save a scene screenshot alongside the raw scene for debugging.
        img_bytes = await scene_image.read()
        p = os.path.join(SAVE_DIR, f"scene_{ts}.jpg")
        _write_bytes(p, img_bytes)
        out["saved"]["scene_image_url"] = f"/runs/{os.path.basename(p)}"

    if scene_meta is not None:
        # Preserve JSON formatting when possible, otherwise store the text as received.
        p = os.path.join(SAVE_DIR, f"scene_{ts}.json")
        try:
            obj = json.loads(scene_meta)
            text = json.dumps(obj, ensure_ascii=False, indent=2)
        except Exception:
            text = scene_meta
        _write_text(p, text)
        out["saved"]["scene_meta_url"] = f"/runs/{os.path.basename(p)}"

    return out


# =========================================================
# 3D endpoints (offline)
# =========================================================
@app.post("/detect_square_3d")
async def detect_square_3d(
    scene_meta: str = Form(...),
    depth_image: UploadFile = File(...),
    rgb_image: UploadFile = File(...),
    conf: Optional[float] = Form(default=None),
    conf_threshold: Optional[float] = Form(default=None),
    topk: int = Form(default=TOPK_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    depth_is_mm: bool = Form(default=True),
    depth_scale: float = Form(default=1.0),
    sample_radius: int = Form(default=2),
    depth_mode: str = Form(default="range"),
    cam_to_world_is_unity: bool = Form(default=True),
    overlay_thickness: int = Form(default=2),
    request_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Detect boxes in an RGB image and backproject box corners into 3D."""
    try:
        meta = json.loads(scene_meta)
        fx, fy, cx, cy = _parse_intrinsics(meta)
        c2w = meta.get("camera_to_world")
        if c2w is None:
            raise ValueError("scene_meta missing camera_to_world")
        cam_to_world = _mat4_from_any(c2w)

        depth_bytes = await depth_image.read()
        if not depth_bytes:
            raise ValueError("depth_image is empty")
        depth_frame = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if depth_frame is None:
            raise ValueError("Could not decode depth_image")
        if depth_frame.ndim != 2:
            depth_frame = depth_frame[:, :, 0]

        rgb_bytes = await rgb_image.read()
        if not rgb_bytes:
            raise ValueError("rgb_image is empty")
        rgb_bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(rgb_bytes)).convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = rgb_bgr.shape[:2]

        conf_thr = _parse_conf(conf, conf_threshold)

        async with INFER_LOCK:
            dets = _detect_boxes_from_bgr(rgb_bgr, float(conf_thr), int(topk), float(iou), int(imgsz))

        objects_out: List[Dict[str, Any]] = []
        anno = rgb_bgr.copy()

        for idx, d in enumerate(dets):
            # Backproject each box corner with the matching depth sample.
            color = _color_for(d["class_id"], idx)
            cx0 = float(d["bbox_px_xywh"]["cx"])
            cy0 = float(d["bbox_px_xywh"]["cy"])
            bw0 = float(d["bbox_px_xywh"]["w"])
            bh0 = float(d["bbox_px_xywh"]["h"])
            x, y, bw, bh = _bbox_center_xywh_to_tlwh(cx0, cy0, bw0, bh0)

            corners_px = _bbox_tlwh_to_corners_px(x, y, bw, bh)
            corners_3d = _backproject_points_px_to_world(
                corners_px, depth_frame, (w, h),
                fx, fy, cx, cy, cam_to_world,
                bool(depth_is_mm), float(depth_scale), int(sample_radius),
                depth_mode=str(depth_mode),
                cam_to_world_is_unity=bool(cam_to_world_is_unity)
            )

            _draw_bbox_tlwh(anno, x, y, bw, bh, color, thickness=int(overlay_thickness))
            _draw_label_cv(anno, int(round(x)), int(round(y)), f'{d["label"]} {d["confidence"]:.2f}', color)

            objects_out.append({
                "object_index": int(idx),
                "label": d["label"],
                "class_id": int(d["class_id"]),
                "confidence": float(d["confidence"]),
                "bbox_tlwh_px": {"x": float(x), "y": float(y), "w": float(bw), "h": float(bh)},
                "bbox_norm_xywh_center": d["bbox_norm_xywh"],
                "bbox_corners_px": corners_px,
                "bbox_corners_3d": corners_3d,
            })

        base = _timestamp_base(request_id)
        out_json = os.path.join(SAVE_DIR, f"{base}_square3d.json")
        out_img  = os.path.join(SAVE_DIR, f"{base}_square3d_anno.jpg")
        cv2.imwrite(out_img, anno)

        payload = {
            "ok": True,
            "request_id": request_id,
            "rgb_size": {"width": int(w), "height": int(h)},
            "objects": objects_out,
            "saved": {
                "anno_image_url": f"/runs/{os.path.basename(out_img)}",
                "json_url": f"/runs/{os.path.basename(out_json)}",
            },
        }
        _save_json_file(out_json, payload)
        return payload

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/detect_square_3d_video")
async def detect_square_3d_video(
    scene_meta: str = Form(...),
    depth_npz: Optional[UploadFile] = File(default=None),
    depth_zip: Optional[UploadFile] = File(default=None),
    rgb_video: UploadFile = File(...),
    conf: float = Form(default=CONF_THRESHOLD_DEFAULT),
    topk: int = Form(default=TOPK_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    max_frames: int = Form(default=270),
    every_n: int = Form(default=1),
    depth_is_mm: bool = Form(default=True),
    depth_scale: float = Form(default=1.0),
    sample_radius: int = Form(default=2),
    depth_mode: str = Form(default="range"),
    cam_to_world_is_unity: bool = Form(default=True),
    overlay_thickness: int = Form(default=2),
    request_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Detect boxes in a video and backproject box corners using per-frame depth."""
    meta = json.loads(scene_meta)
    fx, fy, cx, cy = _parse_intrinsics(meta)

    c2w_list = meta.get("camera_to_world_per_frame", None)
    c2w_single = meta.get("camera_to_world", None)

    if depth_npz is None and depth_zip is None:
        raise HTTPException(status_code=400, detail="Provide either depth_npz or depth_zip")

    if depth_npz is not None:
        depth_frames = _load_depth_npz_bytes(await depth_npz.read())
    else:
        depth_frames = _load_depth_zip_pngs(await depth_zip.read())  # type: ignore

    T, H, W = int(depth_frames.shape[0]), int(depth_frames.shape[1]), int(depth_frames.shape[2])

    rgb_bytes = await rgb_video.read()
    if not rgb_bytes:
        raise HTTPException(400, "Empty rgb_video upload")

    base = _timestamp_base(request_id)

    with tempfile.TemporaryDirectory() as td:
        suffix = Path(rgb_video.filename or "rgb.mp4").suffix or ".mp4"
        vpath = Path(td) / f"rgb{suffix}"
        vpath.write_bytes(rgb_bytes)

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise HTTPException(400, "Could not open rgb_video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        rgb_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rgb_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_mp4 = os.path.join(SAVE_DIR, f"{base}_square3d_anno.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_mp4, fourcc, fps, (rgb_w, rgb_h))
        if not writer.isOpened():
            cap.release()
            raise HTTPException(500, "Could not create output mp4")

        frames_out: List[Dict[str, Any]] = []
        processed = 0
        frame_i = 0

        while True:
            # Stop when either the RGB video or depth sequence runs out.
            ok, frame = cap.read()
            if not ok:
                break
            if frame_i >= T:
                break

            if every_n > 1 and (frame_i % every_n) != 0:
                writer.write(frame)
                frame_i += 1
                continue

            processed += 1
            if max_frames > 0 and processed > max_frames:
                break

            if c2w_list is not None:
                # Prefer a per-frame camera pose when the client recorded one.
                if frame_i >= len(c2w_list):
                    break
                cam_to_world = _mat4_from_any(c2w_list[frame_i]).astype(np.float64)
            elif c2w_single is not None:
                cam_to_world = _mat4_from_any(c2w_single).astype(np.float64)
            else:
                cam_to_world = np.eye(4, dtype=np.float64)

            depth_frame = depth_frames[frame_i]
            if depth_frame.ndim == 3:
                depth_frame = depth_frame[:, :, 0]

            async with INFER_LOCK:
                dets = _detect_boxes_from_bgr(frame, float(conf), int(topk), float(iou), int(imgsz))

            objects_out: List[Dict[str, Any]] = []
            for idx, d in enumerate(dets):
                # Convert each 2D box into 3D corners and draw the saved video overlay.
                color = _color_for(d["class_id"], idx)

                cx0 = float(d["bbox_px_xywh"]["cx"])
                cy0 = float(d["bbox_px_xywh"]["cy"])
                bw0 = float(d["bbox_px_xywh"]["w"])
                bh0 = float(d["bbox_px_xywh"]["h"])
                x, y, bw, bh = _bbox_center_xywh_to_tlwh(cx0, cy0, bw0, bh0)

                corners_px = _bbox_tlwh_to_corners_px(x, y, bw, bh)
                corners_3d = _backproject_points_px_to_world(
                    corners_px, depth_frame, (rgb_w, rgb_h),
                    fx, fy, cx, cy, cam_to_world,
                    bool(depth_is_mm), float(depth_scale), int(sample_radius),
                    depth_mode=str(depth_mode),
                    cam_to_world_is_unity=bool(cam_to_world_is_unity)
                )

                _draw_bbox_tlwh(frame, x, y, bw, bh, color, thickness=int(overlay_thickness))
                _draw_label_cv(frame, int(round(x)), int(round(y)), f'{d["label"]} {d["confidence"]:.2f}', color)

                objects_out.append({
                    "object_index": int(idx),
                    "label": d["label"],
                    "class_id": int(d["class_id"]),
                    "confidence": float(d["confidence"]),
                    "bbox_tlwh_px": {"x": float(x), "y": float(y), "w": float(bw), "h": float(bh)},
                    "bbox_norm_xywh_center": d["bbox_norm_xywh"],
                    "bbox_corners_px": corners_px,
                    "bbox_corners_3d": corners_3d,
                })

            writer.write(frame)
            frames_out.append({"frame_index": int(frame_i), "objects": objects_out})
            frame_i += 1

        cap.release()
        writer.release()

    out_json = os.path.join(SAVE_DIR, f"{base}_square3d_video.json")
    payload = {
        "ok": True,
        "request_id": request_id,
        "rgb_size": {"width": int(rgb_w), "height": int(rgb_h)},
        "depth_size": {"width": int(W), "height": int(H)},
        "depth_frames_total": int(T),
        "processed_frames": int(len(frames_out)),
        "every_n": int(every_n),
        "max_frames": int(max_frames),
        "frames": frames_out,
        "saved": {
            "annotated_video_url": f"/runs/{os.path.basename(out_mp4)}",
            "json_url": f"/runs/{os.path.basename(out_json)}",
        },
    }
    _save_json_file(out_json, payload)
    return payload


@app.post("/outline_3d")
async def outline_3d(
    scene_meta: str = Form(...),
    depth_image: UploadFile = File(...),
    rgb_image: UploadFile = File(...),
    conf: Optional[float] = Form(default=None),
    conf_threshold: Optional[float] = Form(default=None),
    topk: int = Form(default=TOPK_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    simplify_eps_px: float = Form(default=SIMPLIFY_EPS_PX_DEFAULT),
    max_outline_points: int = Form(default=MAX_OUTLINE_POINTS_DEFAULT),
    contour_sample_every: int = Form(default=CONTOUR_SAMPLE_EVERY_DEFAULT),
    depth_scale: float = Form(default=1.0),
    depth_mode: str = Form(default="range"),
    cam_to_world_is_unity: bool = Form(default=True),
    overlay_thickness: int = Form(default=6),
    request_id: Optional[str] = Form(default=None),
    draw_bbox: bool = Form(default=False),
) -> Dict[str, Any]:
    """Segment one RGB image and backproject its outlines into 3D."""
    try:
        meta = json.loads(scene_meta)
        fx, fy, cx, cy = _parse_intrinsics(meta)

        c2w = meta.get("camera_to_world")
        if c2w is None:
            raise ValueError("scene_meta missing camera_to_world")
        cam_to_world = _mat4_from_any(c2w)

        depth_bytes = await depth_image.read()
        if not depth_bytes:
            raise ValueError("depth_image is empty")

        depth_m = _decode_depth_png_to_meters(depth_bytes) * float(depth_scale)

        rgb_bytes = await rgb_image.read()
        if not rgb_bytes:
            raise ValueError("rgb_image is empty")
        rgb_bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(rgb_bytes)).convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = rgb_bgr.shape[:2]

        conf_thr = _parse_conf(conf, conf_threshold)

        async with INFER_LOCK:
            dets = _segment_frame_outlines_from_bgr(
                rgb_bgr, float(conf_thr), int(topk),
                float(simplify_eps_px), int(max_outline_points),
                float(iou), int(imgsz)
            )
        if not dets:
            raise ValueError("No segmentation found. Try lower conf or different image.")

        objects_out: List[Dict[str, Any]] = []
        for idx, det in enumerate(dets):
            # Use a sampled outline for 3D work while drawing the full outline in 2D.
            color = _color_for(det["class_id"], idx)
            outline_full = det["outline_px_xy"]
            outline_for_3d = outline_full[::max(1, int(contour_sample_every))]

            outline3d = _backproject_outline_px_to_world(
                outline_for_3d, depth_m, (w, h),
                fx, fy, cx, cy, cam_to_world,
                depth_is_mm=False, depth_scale=1.0,
                depth_mode=str(depth_mode),
                cam_to_world_is_unity=bool(cam_to_world_is_unity)
            )

            _draw_polyline_cv(rgb_bgr, outline_full, color_bgr=color, thickness=int(overlay_thickness))
            if bool(draw_bbox):
                _draw_bbox_cv(rgb_bgr, det["bbox_px_xywh"], color_bgr=color, thickness=2)

            x_lab, y_lab = _label_xy_from_outline(outline_full, w, h)
            _draw_label_cv(rgb_bgr, x_lab, y_lab, f'{det["label"]} {det["confidence"]:.2f}', color)

            objects_out.append({
                "object_index": idx,
                "label": det["label"],
                "class_id": int(det["class_id"]),
                "confidence": float(det["confidence"]),
                "bbox_norm_xywh": det["bbox_norm_xywh"],
                "outline_3d": outline3d,
                "outline_3d_point_count": int(len(outline3d)),
            })

        base = _timestamp_base(request_id)
        out_json = os.path.join(SAVE_DIR, f"{base}_outline3d.json")
        out_img  = os.path.join(SAVE_DIR, f"{base}_outline3d_anno.jpg")
        cv2.imwrite(out_img, rgb_bgr)

        payload = {
            "ok": True,
            "request_id": request_id,
            "rgb_size": {"width": int(w), "height": int(h)},
            "objects": objects_out,
            "saved": {
                "anno_image_url": f"/runs/{os.path.basename(out_img)}",
                "json_url": f"/runs/{os.path.basename(out_json)}",
            },
        }
        _save_json_file(out_json, payload)
        return payload

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/outline_3d_video")
async def outline_3d_video(
    scene_meta: str = Form(...),
    depth_npz: Optional[UploadFile] = File(default=None),
    depth_zip: Optional[UploadFile] = File(default=None),
    rgb_video: UploadFile = File(...),
    conf: float = Form(default=CONF_THRESHOLD_DEFAULT),
    topk: int = Form(default=TOPK_DEFAULT),
    iou: float = Form(default=IOU_DEFAULT),
    imgsz: int = Form(default=IMGSZ_DEFAULT),
    simplify_eps_px: float = Form(default=SIMPLIFY_EPS_PX_DEFAULT),
    max_outline_points: int = Form(default=MAX_OUTLINE_POINTS_DEFAULT),
    contour_sample_every: int = Form(default=CONTOUR_SAMPLE_EVERY_DEFAULT),
    max_frames: int = Form(default=270),
    every_n: int = Form(default=1),
    depth_is_mm: bool = Form(default=True),
    depth_scale: float = Form(default=1.0),
    depth_mode: str = Form(default="range"),
    cam_to_world_is_unity: bool = Form(default=True),
    overlay_thickness: int = Form(default=4),
    request_id: Optional[str] = Form(default=None),
    draw_bbox: bool = Form(default=False),
) -> Dict[str, Any]:
    """Segment a video and backproject each processed outline into 3D."""
    meta = json.loads(scene_meta)
    fx, fy, cx, cy = _parse_intrinsics(meta)

    c2w_list = meta.get("camera_to_world_per_frame", None)
    c2w_single = meta.get("camera_to_world", None)

    if depth_npz is None and depth_zip is None:
        raise HTTPException(status_code=400, detail="Provide either depth_npz or depth_zip")

    if depth_npz is not None:
        depth_frames = _load_depth_npz_bytes(await depth_npz.read())
    else:
        depth_frames = _load_depth_zip_pngs(await depth_zip.read())  # type: ignore

    T, H, W = int(depth_frames.shape[0]), int(depth_frames.shape[1]), int(depth_frames.shape[2])

    rgb_bytes = await rgb_video.read()
    if not rgb_bytes:
        raise HTTPException(400, "Empty rgb_video upload")

    base = _timestamp_base(request_id)

    with tempfile.TemporaryDirectory() as td:
        suffix = Path(rgb_video.filename or "rgb.mp4").suffix or ".mp4"
        vpath = Path(td) / f"rgb{suffix}"
        vpath.write_bytes(rgb_bytes)

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise HTTPException(400, "Could not open rgb_video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        rgb_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rgb_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_mp4 = os.path.join(SAVE_DIR, f"{base}_outline3d_anno.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_mp4, fourcc, fps, (rgb_w, rgb_h))
        if not writer.isOpened():
            cap.release()
            raise HTTPException(500, "Could not create output mp4")

        frames_out: List[Dict[str, Any]] = []
        processed = 0
        frame_i = 0

        while True:
            # Keep RGB, depth, and camera-pose frames aligned by frame index.
            ok, frame = cap.read()
            if not ok:
                break
            if frame_i >= T:
                break

            if every_n > 1 and (frame_i % every_n) != 0:
                writer.write(frame)
                frame_i += 1
                continue

            processed += 1
            if max_frames > 0 and processed > max_frames:
                break

            if c2w_list is not None:
                # A per-frame matrix gives the most accurate offline reconstruction.
                if frame_i >= len(c2w_list):
                    break
                cam_to_world = _mat4_from_any(c2w_list[frame_i]).astype(np.float64)
            elif c2w_single is not None:
                cam_to_world = _mat4_from_any(c2w_single).astype(np.float64)
            else:
                cam_to_world = np.eye(4, dtype=np.float64)

            depth_frame = depth_frames[frame_i]
            if depth_frame.ndim == 3:
                depth_frame = depth_frame[:, :, 0]

            async with INFER_LOCK:
                dets = _segment_frame_outlines_from_bgr(
                    frame, float(conf), int(topk),
                    float(simplify_eps_px), int(max_outline_points),
                    float(iou), int(imgsz)
                )

            objects_out: List[Dict[str, Any]] = []
            for idx, det in enumerate(dets):
                # Backproject a reduced outline to keep JSON manageable.
                color = _color_for(det["class_id"], idx)
                outline_full = det["outline_px_xy"]
                outline_for_3d = outline_full[::max(1, int(contour_sample_every))]

                outline3d = _backproject_outline_px_to_world(
                    outline_for_3d, depth_frame, (rgb_w, rgb_h),
                    fx, fy, cx, cy, cam_to_world,
                    depth_is_mm=bool(depth_is_mm), depth_scale=float(depth_scale),
                    depth_mode=str(depth_mode),
                    cam_to_world_is_unity=bool(cam_to_world_is_unity)
                )

                _draw_polyline_cv(frame, outline_full, color_bgr=color, thickness=int(overlay_thickness))
                if bool(draw_bbox):
                    _draw_bbox_cv(frame, det["bbox_px_xywh"], color_bgr=color, thickness=2)

                x_lab, y_lab = _label_xy_from_outline(outline_full, rgb_w, rgb_h)
                _draw_label_cv(frame, x_lab, y_lab, f'{det["label"]} {det["confidence"]:.2f}', color)

                objects_out.append({
                    "object_index": idx,
                    "label": det["label"],
                    "class_id": int(det["class_id"]),
                    "confidence": float(det["confidence"]),
                    "bbox_norm_xywh": det["bbox_norm_xywh"],
                    "outline_3d": outline3d,
                    "outline_3d_point_count": int(len(outline3d)),
                })

            writer.write(frame)
            frames_out.append({"frame_index": int(frame_i), "objects": objects_out})
            frame_i += 1

        cap.release()
        writer.release()

    out_json = os.path.join(SAVE_DIR, f"{base}_outline3d_video.json")
    payload = {
        "ok": True,
        "request_id": request_id,
        "rgb_size": {"width": int(rgb_w), "height": int(rgb_h)},
        "depth_size": {"width": int(W), "height": int(H)},
        "depth_frames_total": int(T),
        "processed_frames": int(len(frames_out)),
        "every_n": int(every_n),
        "max_frames": int(max_frames),
        "frames": frames_out,
        "saved": {
            "annotated_video_url": f"/runs/{os.path.basename(out_mp4)}",
            "json_url": f"/runs/{os.path.basename(out_json)}",
        },
    }
    _save_json_file(out_json, payload)
    return payload


# =========================================================
# REALTIME WebSocket: /ws  (supports square/shape + optional 3D)
# =========================================================
@dataclass
class FramePacket:
    """Container for one received WebSocket frame and its optional depth payload."""
    frame_id: int
    meta: Dict[str, Any]
    rgb_bytes: bytes
    depth_bytes: Optional[bytes]
    received_time: float

class LatestQueue:
    def __init__(self):
        """Create a one-item queue that keeps only the newest frame."""
        self._item: Optional[FramePacket] = None
        self._event = asyncio.Event()
        self._closed = False

    def put_latest(self, item: FramePacket) -> None:
        """Replace any queued frame so processing stays close to live time."""
        self._item = item
        self._event.set()

    async def get_latest(self) -> Optional[FramePacket]:
        """Wait for the newest frame and clear the slot once it is consumed."""
        while not self._closed:
            await self._event.wait()
            self._event.clear()
            item = self._item
            self._item = None
            if item is not None:
                return item
        return None

    def close(self) -> None:
        """Wake waiting tasks and prevent more frame consumption."""
        self._closed = True
        self._event.set()

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect
from datetime import datetime
import asyncio, os, json, time, uuid
import numpy as np
import cv2

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """Handle live HoloLens streaming, save outputs, and return detections to Unity."""
    await ws.accept()

    # Every WebSocket connection receives its own output folder names and summary file.
    session_id = f"ws_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}"
    out_mp4_path = os.path.join(SAVE_DIR, f"{session_id}_annotated.mp4")
    out_summary_path = os.path.join(SAVE_DIR, f"{session_id}_summary.json")

    
    frames_dir = os.path.join(SAVE_DIR, f"{session_id}_frames")
    objects_dir = os.path.join(SAVE_DIR, f"{session_id}_objects")
    frames_ndjson_path = os.path.join(SAVE_DIR, f"{session_id}_frames.ndjson")
    placements_ndjson_path = os.path.join(SAVE_DIR, f"{session_id}_unity_placements.ndjson")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(objects_dir, exist_ok=True)

    def _parse_intrinsics_from_meta(meta):
        """Read intrinsics from the live frame header in any supported shape."""
        def _f(d, k):
            """Convert a metadata field to float and return None when missing."""
            try:
                v = d.get(k, None)
                return None if v is None else float(v)
            except Exception:
                return None

        fx = _f(meta, "fx"); fy = _f(meta, "fy"); cx = _f(meta, "cx"); cy = _f(meta, "cy")
        if fx and fy and fx > 1e-6 and fy > 1e-6:
            return fx, fy, float(cx or 0.0), float(cy or 0.0)

        intr = meta.get("intrinsics")
        if isinstance(intr, dict):
            fx = _f(intr, "fx"); fy = _f(intr, "fy"); cx = _f(intr, "cx"); cy = _f(intr, "cy")
            if fx and fy and fx > 1e-6 and fy > 1e-6:
                return fx, fy, float(cx or 0.0), float(cy or 0.0)

        # Some clients send equivalent projection values under projection keys.
        proj = meta.get("projection") or meta.get("proj")
        if isinstance(proj, dict):
            fx = _f(proj, "fx"); fy = _f(proj, "fy"); cx = _f(proj, "cx"); cy = _f(proj, "cy")
            if fx and fy and fx > 1e-6 and fy > 1e-6:
                return fx, fy, float(cx or 0.0), float(cy or 0.0)

        return None

    def _parse_pose_from_meta(meta):
        """Read camera pose from the live frame header."""
        # Prefer an explicit matrix because it avoids quaternion convention drift.
        for key in ("camera_to_world", "cameraToWorld", "camToWorld", "c2w"):
            m = meta.get(key, None)
            if m is not None:
                try:
                    M = _mat4_from_any(m).astype(np.float64)
                    return M[:3, :3], M[:3, 3]
                except Exception:
                    pass

        # Fall back to pose fields when matrix data is unavailable.
        pose = meta.get("cameraPose") or meta.get("camera_pose")
        if not isinstance(pose, dict):
            return None

        pos = pose.get("position")
        rot = pose.get("rotation")
        if not isinstance(pos, dict) or not isinstance(rot, dict):
            return None

        try:
            tx = float(pos.get("x", 0.0)); ty = float(pos.get("y", 0.0)); tz = float(pos.get("z", 0.0))
            qx = float(rot.get("x", 0.0)); qy = float(rot.get("y", 0.0)); qz = float(rot.get("z", 0.0)); qw = float(rot.get("w", 1.0))
        except Exception:
            return None

        R = _quat_to_rotmat(qx, qy, qz, qw)
        t = np.array([tx, ty, tz], dtype=np.float64)
        return R, t

    cfg = {
        "task": "shape",
        "process_every": WS_PROCESS_EVERY_DEFAULT,
        "conf": CONF_THRESHOLD_DEFAULT,
        "iou": IOU_DEFAULT,
        "imgsz": 256,
        "topk": 3,
        "tracker": "bytetrack.yaml",
        "want_annotated_video": True,
        "annotated_video_every_n": 4,
        "return_annotated_jpeg_live": False,
        "live_annotated_jpeg_quality": 45,
        "live_annotated_max_width": 384,
        "overlay_thickness": 4,
        "output_fps": 20.0,
        "draw_bbox": False,
        "max_poly_points": 40,

        "depth_is_mm": True,
        "depth_scale": 1.0,
        "sample_radius": 2,
        "depth_mode": "range",
        "return_world_ray": True,
        "return_world_point": True,

        # When this is greater than zero, missing depth can still produce a test placement.
        "fallback_depth_meters": 0.0,
        "use_fallback_when_missing": True,
        "use_fallback_when_zero": True,
    }

    summary = {
        "session_id": session_id,
        "started": datetime.now().isoformat(),
        "frames_received": 0,
        "frames_processed": 0,
        "transport_formats": {},
        "server_latency_ms": {
            "count": 0,
            "sum": 0.0,
            "max": 0.0,
        },
        "cfg": {},
        "saved": {
            "annotated_video_url": f"/runs/{os.path.basename(out_mp4_path)}",
            "summary_json_url": f"/runs/{os.path.basename(out_summary_path)}",
            "frames_dir_url": f"/runs/{os.path.basename(frames_dir)}",
            "objects_dir_url": f"/runs/{os.path.basename(objects_dir)}",
            "frames_ndjson_url": f"/runs/{os.path.basename(frames_ndjson_path)}",
            "unity_placements_ndjson_url": f"/runs/{os.path.basename(placements_ndjson_path)}",
        },
        "placement_messages_received": 0,
        "frames_with_unity_placements": 0,
        "last_unity_placements": [],
        "ended": None,
    }

    
    def _compact_detection_for_unity(d: Dict[str, Any]) -> Dict[str, Any]:
        """Reduce server detection data to fields Unity needs for live rendering."""
        def _float_or_zero(value: Any) -> float:
            """Convert nullable values to a numeric float for Unity JsonUtility."""
            try:
                if value is None:
                    return 0.0
                return float(value)
            except Exception:
                return 0.0

        def _int_or_default(value: Any, default: int = 0) -> int:
            """Convert nullable values to an int while preserving a default."""
            try:
                if value is None:
                    return default
                return int(value)
            except Exception:
                return default

        def _flat_xy(points: Any) -> List[float]:
            """Flatten point dictionaries or pairs into x,y,x,y form for Unity."""
            if not isinstance(points, list):
                return []
            out: List[float] = []
            for p in points:
                if isinstance(p, dict):
                    out.extend([_float_or_zero(p.get("x")), _float_or_zero(p.get("y"))])
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    out.extend([_float_or_zero(p[0]), _float_or_zero(p[1])])
            return out

        tid = _int_or_default(d.get("trackId", d.get("track_id", 0)), 0)
        class_id = _int_or_default(d.get("classId", d.get("class_id", -1)), -1)
        conf = _float_or_zero(d.get("conf", d.get("score", 0.0)))
        label = str(d.get("label", d.get("lab", "object")) or "object")

        outline_norm_flat = d.get("outline_norm_xy_flat")
        if not isinstance(outline_norm_flat, list):
            outline_norm_flat = _flat_xy(d.get("outline_norm_xy"))

        outline_px_flat = d.get("outline_px_xy_flat")
        if not isinstance(outline_px_flat, list):
            outline_px_flat = _flat_xy(d.get("outline_px_xy"))

        outline_ray_origin = d.get("outline_ray_origin_xyz")
        if not isinstance(outline_ray_origin, list) or len(outline_ray_origin) < 3:
            outline_ray_origin = []

        outline_ray_dirs = d.get("outline_ray_dir_xyz_flat")
        if not isinstance(outline_ray_dirs, list):
            outline_ray_dirs = []

        ray = d.get("ray")
        if not isinstance(ray, dict):
            ray = {}

        # Unity reads both camelCase and snake_case aliases depending on the script.
        has_world = bool(d.get("hasWorld", d.get("has_world", False)))
        has_depth = bool(d.get("hasDepth", d.get("has_depth", False)))

        return {
            "trackId": tid,
            "track_id": tid,
            "label": label,
            "lab": label,
            "classId": class_id,
            "class_id": class_id,
            "conf": conf,
            "score": conf,
            "cx": _float_or_zero(d.get("cx")),
            "cy": _float_or_zero(d.get("cy")),
            "w": _float_or_zero(d.get("w")),
            "h": _float_or_zero(d.get("h")),
            "outline_norm_xy_flat": outline_norm_flat,
            "outline_px_xy_flat": outline_px_flat,
            "outline_ray_origin_xyz": outline_ray_origin,
            "outline_ray_dir_xyz_flat": outline_ray_dirs,
            "hasDepth": has_depth,
            "has_depth": has_depth,
            "depthMeters": _float_or_zero(d.get("depthMeters", d.get("depth_meters", 0.0))),
            "depth_meters": _float_or_zero(d.get("depthMeters", d.get("depth_meters", 0.0))),
            "hasWorld": has_world,
            "has_world": has_world,
            "wx": _float_or_zero(d.get("wx")),
            "wy": _float_or_zero(d.get("wy")),
            "wz": _float_or_zero(d.get("wz")),
            "ray": {
                "ox": _float_or_zero(ray.get("ox")),
                "oy": _float_or_zero(ray.get("oy")),
                "oz": _float_or_zero(ray.get("oz")),
                "dx": _float_or_zero(ray.get("dx")),
                "dy": _float_or_zero(ray.get("dy")),
                "dz": _float_or_zero(ray.get("dz")),
            },
            "missing3dReason": str(d.get("missing3dReason", "") or ""),
        }

    writer = None
    queue = LatestQueue()
    stop_event = asyncio.Event()
    placement_by_frame = {}
    persist_tail: Optional[asyncio.Task] = None
    pending_frame_records: List[Tuple[int, float, Dict[str, Any], List[Dict[str, Any]]]] = []
    pending_placement_records: List[Tuple[int, Dict[str, Any], List[Dict[str, Any]]]] = []

    async def _write_video_frame_after(
        previous_task: Optional[asyncio.Task],
        frame_to_write: np.ndarray,
    ) -> None:
        """Write annotated video frames in order without blocking live inference."""
        if previous_task is not None:
            try:
                await previous_task
            except Exception as e:
                print(f"[WS {session_id}] Previous video write failed: {e!r}")

        if writer is not None:
            await asyncio.to_thread(writer.write, frame_to_write)

    def _flush_frame_records() -> None:
        """Write detailed detection and placement records after live processing stops."""
        for frame_id, timestamp_sec, frame_record, frame_detections in pending_frame_records:
            # Placement feedback normally arrives just after its detection response. Merge it
            # here, when the complete session is available, instead of racing the live receiver.
            current_placements = placement_by_frame.get(frame_id, [])
            frame_record["unity_placements"] = current_placements
            if current_placements:
                frame_record["objects_3d"].extend([
                    {
                        "source": "unity_spatial_mesh",
                        "label": p.get("label", ""),
                        "trackId": p.get("trackId", p.get("id", 0)),
                        "wx": p.get("wx", None),
                        "wy": p.get("wy", None),
                        "wz": p.get("wz", None),
                        "depthMeters": p.get("depthMeters", None),
                    }
                    for p in current_placements
                    if isinstance(p, dict) and p.get("hasWorld") is True
                ])

            frame_file = os.path.join(frames_dir, f"frame_{frame_id:06d}.json")
            _save_json_file(frame_file, frame_record)
            _append_jsonl(frames_ndjson_path, frame_record)

            for detection in frame_detections:
                label_for_file = _safe_filename(str(detection.get("label", "object")))
                try:
                    tid_for_file = int(detection.get("trackId", detection.get("track_id", 0)) or 0)
                except Exception:
                    tid_for_file = 0

                obj_record = {
                    "frameId": int(frame_id),
                    "timestampSec": timestamp_sec,
                    "source": "server_detection",
                    "label": detection.get("label", ""),
                    "trackId": detection.get("trackId", detection.get("track_id", 0)),
                    "classId": detection.get("classId", detection.get("class_id", -1)),
                    "conf": detection.get("conf", detection.get("score", None)),
                    "hasWorld": detection.get("hasWorld", detection.get("has_world", False)),
                    "wx": detection.get("wx", None),
                    "wy": detection.get("wy", None),
                    "wz": detection.get("wz", None),
                    "hasDepth": detection.get("hasDepth", detection.get("has_depth", False)),
                    "depthMeters": detection.get("depthMeters", detection.get("depth_meters", None)),
                    "depthSource": detection.get("depthSource", ""),
                    "ray": detection.get("ray", None),
                    "bbox_norm_xywh": detection.get("bbox_norm_xywh", None),
                    "outline_norm_xy": detection.get("outline_norm_xy", None),
                    "missing3dReason": detection.get("missing3dReason", ""),
                }
                obj_path = os.path.join(objects_dir, f"{label_for_file}_{tid_for_file}_server_detection.jsonl")
                _append_jsonl(obj_path, obj_record)

        for frame_id, record, placements in pending_placement_records:
            _append_jsonl(placements_ndjson_path, record)
            _save_json_file(
                os.path.join(frames_dir, f"frame_{frame_id:06d}_unity_placement.json"),
                record,
            )

            for obj in placements:
                if not isinstance(obj, dict):
                    continue
                label = _safe_filename(str(obj.get("label", "object")))
                try:
                    tid = int(obj.get("trackId", obj.get("id", 0)) or 0)
                except Exception:
                    tid = 0
                obj_path = os.path.join(objects_dir, f"{label}_{tid}_unity_placement.jsonl")
                _append_jsonl(obj_path, {
                    "frameId": frame_id,
                    "timestampSec": record["timestampSec"],
                    "source": obj.get("source", "unity_spatial_mesh"),
                    "label": obj.get("label", ""),
                    "trackId": obj.get("trackId", obj.get("id", 0)),
                    "hasWorld": obj.get("hasWorld", False),
                    "wx": obj.get("wx", None),
                    "wy": obj.get("wy", None),
                    "wz": obj.get("wz", None),
                    "hasDepth": obj.get("hasDepth", False),
                    "depthMeters": obj.get("depthMeters", None),
                    "u": obj.get("u", None),
                    "v": obj.get("v", None),
                    "reason": obj.get("reason", ""),
                })

    async def receiver_loop():
        """Receive hello, frame, and placement messages from the Unity client."""
        nonlocal cfg
        try:
            # The first message can override inference and output settings for the session.
            hello = await _recv_text_json(ws)
            if hello.get("type") == "hello":
                incoming_cfg = hello.get("cfg", {})
                if isinstance(incoming_cfg, dict):
                    cfg.update(incoming_cfg)

            summary["cfg"] = dict(cfg)

            await ws.send_text(json.dumps({
                "type": "hello_ack",
                "session_id": session_id,
                "cfg": cfg,
                "saved": summary["saved"],
            }))

            while True:
                meta = await _recv_text_json(ws)
                
                msg_type = str(meta.get("type", ""))
                if msg_type == "placement":
                    # Placement messages are Unity's world-space feedback for saved summaries.
                    frame_id = int(meta.get("frameId", meta.get("frame_index", meta.get("frame_id", 0))))
                    placements = meta.get("objects", [])
                    if not isinstance(placements, list):
                        placements = []

                    record = {
                        "type": "placement",
                        "session_id": session_id,
                        "frameId": frame_id,
                        "timestampSec": float(meta.get("timestampSec", 0.0) or 0.0),
                        "receivedServerTime": datetime.now().isoformat(),
                        "objects": placements,
                    }

                    placement_by_frame[frame_id] = placements
                    summary["placement_messages_received"] += 1
                    summary["frames_with_unity_placements"] = len(placement_by_frame)
                    summary["last_unity_placements"] = placements[:10]
                    pending_placement_records.append((frame_id, record, placements))

                    continue

                if msg_type != "frame":
                    continue

                # A frame message is followed by binary RGB bytes and optional depth bytes.
                frame_id = int(meta.get("frameId", meta.get("frame_index", meta.get("frame_id", 0))))
                has_depth = bool(meta.get("hasDepth", meta.get("has_depth", False)))

                rgb_bytes = await ws.receive_bytes()
                depth_bytes = await ws.receive_bytes() if has_depth else None

                pkt = FramePacket(
                    frame_id=frame_id,
                    meta=meta,
                    rgb_bytes=rgb_bytes,
                    depth_bytes=depth_bytes,
                    received_time=time.time(),
                )

                summary["frames_received"] += 1
                image_format = str(meta.get("imageFormat", meta.get("image_format", "jpeg")) or "jpeg").lower()
                summary["transport_formats"][image_format] = int(
                    summary["transport_formats"].get(image_format, 0)
                ) + 1
                queue.put_latest(pkt)

        except WebSocketDisconnect:
            print(f"[WS {session_id}] Client disconnected.")
        except Exception as e:
            print(f"[WS {session_id}] Receiver error: {repr(e)}")
        finally:
            stop_event.set()
            queue.close()

    async def processor_loop():
        """Run inference on the latest queued frame and send results back to Unity."""
        nonlocal writer, persist_tail
        try:
            while not stop_event.is_set():
                pkt = await queue.get_latest()
                if pkt is None:
                    break

                fi = pkt.frame_id
                process_every = int(cfg.get("process_every", 1))
                should_process = (fi % max(1, process_every)) == 0

                try:
                    # Decode happens outside the event loop so large frames do not block receives.
                    frame_bgr = await asyncio.to_thread(_decode_live_rgb_packet, pkt.meta, pkt.rgb_bytes)
                except Exception as e:
                    await ws.send_text(json.dumps({
                        "type": "result",
                        "session_id": session_id,
                        "frameId": fi,
                        "processed": False,
                        "note": f"decode failed: {e}",
                        "objects": []
                    }))
                    continue

                
                h, w = frame_bgr.shape[:2]
                annotated_bgr = frame_bgr.copy()
                annotated_video_every_n = max(1, int(cfg.get("annotated_video_every_n", 4) or 4))
                save_annotated_frame = should_process and (
                    int(summary["frames_processed"]) % annotated_video_every_n == 0
                )

                if writer is None and bool(cfg.get("want_annotated_video", True)):
                    def _make_writer():
                        """Create the MP4 writer after the first frame defines size."""
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        saved_fps = max(
                            1.0,
                            float(cfg.get("output_fps", 20.0)) / annotated_video_every_n,
                        )
                        return cv2.VideoWriter(out_mp4_path, fourcc, saved_fps, (w, h))
                    writer = await asyncio.to_thread(_make_writer)
                    if writer is None or not writer.isOpened():
                        writer = None

                detections = []

                if should_process:
                    task = str(cfg.get("task", "shape")).lower()
                    conf = float(cfg.get("conf", 0.25))
                    iou = float(cfg.get("iou", 0.5))
                    imgsz = int(cfg.get("imgsz", 0))
                    topk = int(cfg.get("topk", 10))
                    tracker_name = str(cfg.get("tracker", "bytetrack.yaml") or "bytetrack.yaml")

                    depth_is_mm = bool(cfg.get("depth_is_mm", True))
                    depth_scale = float(cfg.get("depth_scale", 1.0))
                    sample_radius = int(cfg.get("sample_radius", 2))
                    depth_mode = str(cfg.get("depth_mode", "range")).lower()
                    return_world_ray = bool(cfg.get("return_world_ray", True))
                    return_world_point = bool(cfg.get("return_world_point", True))

                    # Fallback depth is mainly useful for setup tests without a depth stream.
                    fallback_depth_m = float(cfg.get("fallback_depth_meters", 0.0) or 0.0)
                    use_fallback_missing = bool(cfg.get("use_fallback_when_missing", True))
                    use_fallback_zero = bool(cfg.get("use_fallback_when_zero", True))

                    depth_frame = None
                    if pkt.depth_bytes is not None:
                        try:
                            # Decode depth only when the client included it for this frame.
                            depth_frame = await asyncio.to_thread(_decode_depth_png_bytes, pkt.depth_bytes)
                        except Exception:
                            depth_frame = None

                    pose_rt = _parse_pose_from_meta(pkt.meta)
                    intr = _parse_intrinsics_from_meta(pkt.meta)
                    R_world = pose_rt[0] if pose_rt is not None else None
                    t_world = pose_rt[1] if pose_rt is not None else None

                    async with INFER_LOCK:
                        def _run_track():
                            """Run YOLO tracking in a worker thread while holding the model lock."""
                            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            kwargs = {
                                "verbose": False,
                                "conf": conf,
                                "iou": iou,
                                "persist": summary["frames_processed"] > 0,
                                "tracker": tracker_name,
                            }
                            if imgsz > 0:
                                kwargs["imgsz"] = imgsz
                            return model.track(frame_rgb, **kwargs)
                        results = await asyncio.to_thread(_run_track)

                    r0 = results[0] if results else None
                    boxes = getattr(r0, "boxes", None) if r0 is not None else None
                    masks = getattr(r0, "masks", None) if r0 is not None else None
                    
                    masks_xyn = getattr(masks, "xyn", None) if masks is not None else None
                    masks_xy = getattr(masks, "xy", None) if masks is not None else None

                    if boxes is not None and len(boxes) > 0:
                        xywh = boxes.xywh.cpu().numpy()
                        cls = boxes.cls.cpu().numpy().astype(int)
                        confs = boxes.conf.cpu().numpy()

                        ids = None
                        try:
                            if boxes.id is not None:
                                ids = boxes.id.cpu().numpy().astype(int)
                        except Exception:
                            ids = None

                        order = np.argsort(-confs)
                        if topk > 0:
                            order = order[:topk]

                        for kk in order:
                            # Build one response object per tracked detection.
                            cx_px, cy_px, bw_px, bh_px = xywh[kk].tolist()
                            cls_id = int(cls[kk])
                            cval = float(confs[kk])
                            track_id = int(ids[kk]) if ids is not None else int(kk)
                            label = _get_label(model, cls_id)

                            cx_n = float(cx_px) / max(1.0, w)
                            cy_n = float(cy_px) / max(1.0, h)
                            bw_n = float(bw_px) / max(1.0, w)
                            bh_n = float(bh_px) / max(1.0, h)

                            det = {
                                "trackId": track_id,
                                "track_id": track_id,
                                "label": label,
                                "lab": label,
                                "classId": cls_id,
                                "class_id": cls_id,
                                "score": cval,
                                "conf": cval,

                                "cx": cx_n, "cy": cy_n, "w": bw_n, "h": bh_n,
                                "bbox_norm_xywh": [cx_n, cy_n, bw_n, bh_n],
                                "bbox_xywh": [float(cx_px), float(cy_px), float(bw_px), float(bh_px)],
                                "bbox_px_xywh": {
                                    "cx": float(cx_px), "cy": float(cy_px),
                                    "w": float(bw_px), "h": float(bh_px),
                                },

                                "hasDepth": False,
                                "has_depth": False,
                                "depthMeters": None,
                                "depth_meters": None,
                                "depthSource": "none",

                                "hasWorld": False,
                                "has_world": False,
                                "wx": None, "wy": None, "wz": None,

                                "ray": None,
                                "missing3dReason": "",
                            }

                            if task == "shape":
                                # Attach segmentation outlines when the task asks for shape data.
                                outline_norm = None
                                if masks_xyn is not None and kk < len(masks_xyn) and masks_xyn[kk] is not None:
                                    outline_norm = _to_xy_dicts(masks_xyn[kk].tolist())
                                elif masks_xy is not None and kk < len(masks_xy) and masks_xy[kk] is not None:
                                    outline_px_tmp = _to_xy_dicts(masks_xy[kk].tolist())
                                    if outline_px_tmp:
                                        outline_norm = _outline_px_to_norm(outline_px_tmp, w, h)

                                if outline_norm and len(outline_norm) >= 3:
                                    outline_norm = _decimate_poly_norm(
                                        outline_norm, int(cfg.get("max_poly_points", 64))
                                    )
                                    outline_px = [
                                        {"x": float(p["x"]) * float(w), "y": float(p["y"]) * float(h)}
                                        for p in outline_norm
                                    ]
                                    det["outline_norm_xy"] = outline_norm
                                    det["outline_norm_xy_flat"] = [
                                        v for p in outline_norm for v in (float(p["x"]), float(p["y"]))
                                    ]
                                    det["outline_px_xy"] = outline_px
                                    det["outline_px_xy_flat"] = [
                                        v for p in outline_px for v in (float(p["x"]), float(p["y"]))
                                    ]

                            # Compute depth from the depth frame or from the configured fallback.
                            depth_m = 0.0

                            if depth_frame is None:
                                # No depth was received for this frame.
                                if use_fallback_missing and fallback_depth_m > 0:
                                    depth_m = fallback_depth_m
                                    det["hasDepth"] = True
                                    det["has_depth"] = True
                                    det["depthMeters"] = float(depth_m)
                                    det["depth_meters"] = float(depth_m)
                                    det["depthSource"] = "fallback_no_frame"
                                else:
                                    det["missing3dReason"] = "no_depth_frame_received"
                            else:
                                # Sample from the depth image at the detection center.
                                dw, dh = int(depth_frame.shape[1]), int(depth_frame.shape[0])
                                xd = int(np.clip(round(cx_px * (dw / max(1.0, w))), 0, dw - 1))
                                yd = int(np.clip(round(cy_px * (dh / max(1.0, h))), 0, dh - 1))

                                d_raw = _median_depth_in_window(depth_frame, xd, yd, r=sample_radius)
                                depth_m = _depth_raw_to_meters(d_raw, depth_is_mm=depth_is_mm, depth_scale=depth_scale)

                                if depth_m > 0:
                                    det["hasDepth"] = True
                                    det["has_depth"] = True
                                    det["depthMeters"] = float(depth_m)
                                    det["depth_meters"] = float(depth_m)
                                    det["depthSource"] = "depth_frame"
                                else:
                                    # A zero depth sample can still use fallback depth if enabled.
                                    if use_fallback_zero and fallback_depth_m > 0:
                                        depth_m = fallback_depth_m
                                        det["hasDepth"] = True
                                        det["has_depth"] = True
                                        det["depthMeters"] = float(depth_m)
                                        det["depth_meters"] = float(depth_m)
                                        det["depthSource"] = "fallback_depth_zero"
                                    else:
                                        det["missing3dReason"] = "depth_zero"

                            # Intrinsics and pose are both required to convert camera depth into world space.
                            if intr is None:
                                det["missing3dReason"] = (det["missing3dReason"] + "|no_intrinsics").strip("|")
                            if pose_rt is None:
                                det["missing3dReason"] = (det["missing3dReason"] + "|no_pose").strip("|")

                            calibrated_center_ray_u = None
                            if intr is not None:
                                calibrated_center_ray_u = _pixel_ray_cam_local_unity(
                                    pkt.meta, cx_px, cy_px, w, h, intr
                                )

                            # Convert the detection center into a world-space point when enough data exists.
                            if return_world_point and depth_m > 0 and R_world is not None and t_world is not None and intr is not None:
                                wpt, _ = _world_from_local_camera_ray(
                                    calibrated_center_ray_u,
                                    depth_m,
                                    depth_mode,
                                    R_world,
                                    t_world,
                                )

                                det["hasWorld"] = True
                                det["has_world"] = True
                                det["wx"], det["wy"], det["wz"] = float(wpt[0]), float(wpt[1]), float(wpt[2])
                                det["missing3dReason"] = ""

                            # Also return a world-space ray so Unity can place objects using its own spatial mesh.
                            if return_world_ray and R_world is not None and t_world is not None and intr is not None:
                                ray_u = calibrated_center_ray_u
                                ray_u = ray_u / max(1e-12, float(np.linalg.norm(ray_u)))
                                wdir = R_world @ ray_u
                                wdir = wdir / max(1e-12, float(np.linalg.norm(wdir)))
                                det["ray"] = {
                                    "ox": float(t_world[0]), "oy": float(t_world[1]), "oz": float(t_world[2]),
                                    "dx": float(wdir[0]), "dy": float(wdir[1]), "dz": float(wdir[2]),
                                }

                                outline_px_for_rays = det.get("outline_px_xy")
                                if outline_px_for_rays:
                                    outline_dirs: List[float] = []
                                    for p in outline_px_for_rays:
                                        if not isinstance(p, dict):
                                            continue
                                        try:
                                            px = float(p.get("x", 0.0) or 0.0)
                                            py = float(p.get("y", 0.0) or 0.0)
                                        except Exception:
                                            continue

                                        vertex_ray_u = _pixel_ray_cam_local_unity(
                                            pkt.meta, px, py, w, h, intr
                                        )
                                        vertex_ray_u = vertex_ray_u / max(1e-12, float(np.linalg.norm(vertex_ray_u)))
                                        vertex_wdir = R_world @ vertex_ray_u
                                        vertex_wdir = vertex_wdir / max(1e-12, float(np.linalg.norm(vertex_wdir)))
                                        outline_dirs.extend([
                                            float(vertex_wdir[0]),
                                            float(vertex_wdir[1]),
                                            float(vertex_wdir[2]),
                                        ])

                                    if len(outline_dirs) >= 9:
                                        det["outline_ray_origin_xyz"] = [
                                            float(t_world[0]),
                                            float(t_world[1]),
                                            float(t_world[2]),
                                        ]
                                        det["outline_ray_dir_xyz_flat"] = outline_dirs

                            if writer is not None and save_annotated_frame:
                                # Draw the same result into the saved annotated MP4.
                                color = _color_for_track(track_id, cls_id)
                                outline_px = det.get("outline_px_xy")
                                if task == "shape" and outline_px:
                                    _draw_polyline_cv(
                                        annotated_bgr,
                                        outline_px,
                                        color_bgr=color,
                                        thickness=int(cfg.get("overlay_thickness", 2)),
                                    )

                                x, y, bw_tl, bh_tl = _bbox_center_xywh_to_tlwh(cx_px, cy_px, bw_px, bh_px)
                                if bool(cfg.get("draw_bbox", False)) or task == "square":
                                    _draw_bbox_tlwh(
                                        annotated_bgr,
                                        x,
                                        y,
                                        bw_tl,
                                        bh_tl,
                                        color,
                                        thickness=int(cfg.get("overlay_thickness", 2)),
                                    )

                                if outline_px:
                                    x_lab, y_lab = _label_xy_from_outline(outline_px, w, h)
                                else:
                                    x_lab, y_lab = int(round(x)), int(round(y))
                                _draw_label_cv(annotated_bgr, x_lab, y_lab, f"{label}#{track_id} {cval:.2f}", color)

                            detections.append(det)

                # The live response is intentionally compact so Unity can parse it quickly.
                latency_ms = int((time.time() - pkt.received_time) * 1000.0)
                latency_stats = summary["server_latency_ms"]
                latency_stats["count"] += 1
                latency_stats["sum"] += float(latency_ms)
                latency_stats["max"] = max(float(latency_stats["max"]), float(latency_ms))
                ts = float(pkt.meta.get("timestampSec", 0.0))
                annotated_jpeg_b64 = ""
                if bool(cfg.get("return_annotated_jpeg_live", True)):
                    annotated_jpeg_b64 = await asyncio.to_thread(
                        _encode_live_annotated_jpeg_b64,
                        annotated_bgr,
                        int(cfg.get("live_annotated_max_width", 960)),
                        int(cfg.get("live_annotated_jpeg_quality", 70)),
                    )

                await ws.send_text(json.dumps({
                    "type": "result",
                    "session_id": session_id,
                    "frameId": int(fi),
                    "timestampSec": ts,
                    "processed": bool(should_process),
                    "latency_ms": latency_ms,
                    "width": int(w),
                    "height": int(h),
                    "rotationDeg": int(pkt.meta.get("rotationDeg", 0) or 0),
                    "verticallyMirrored": bool(pkt.meta.get("verticallyMirrored", False)),
                    "objects": [_compact_detection_for_unity(d) for d in detections],
                    "annotated_jpeg_b64": annotated_jpeg_b64,
                    "note": ""
                }))

                # Persist after replying so filesystem work does not add visible headset latency.
                if should_process:
                    summary["frames_processed"] += 1

                    unity_placements = placement_by_frame.get(int(fi), [])
                    frame_record = {
                        "session_id": session_id,
                        "frameId": int(fi),
                        "timestampSec": ts,
                        "latency_ms": latency_ms,
                        "width": int(w),
                        "height": int(h),
                        "processed": True,
                        "transport": {
                            "image_format": str(pkt.meta.get("imageFormat", "jpeg") or "jpeg"),
                            "payload_bytes": len(pkt.rgb_bytes),
                            "row_stride": int(pkt.meta.get("rowStride", 0) or 0),
                            "unprojection_grid_cols": int(pkt.meta.get("unprojectionGridCols", 0) or 0),
                            "unprojection_grid_rows": int(pkt.meta.get("unprojectionGridRows", 0) or 0),
                        },
                        "objects": detections,
                        "unity_placements": unity_placements,
                        "objects_3d": [
                            {
                                "source": "server_depth",
                                "label": d.get("label", ""),
                                "trackId": d.get("trackId", d.get("track_id", 0)),
                                "wx": d.get("wx", None),
                                "wy": d.get("wy", None),
                                "wz": d.get("wz", None),
                                "depthMeters": d.get("depthMeters", d.get("depth_meters", None)),
                            }
                            for d in detections if d.get("hasWorld") is True or d.get("has_world") is True
                        ],
                    }

                    pending_frame_records.append((int(fi), ts, frame_record, detections))
                    if writer is not None and save_annotated_frame:
                        previous_persist = persist_tail
                        persist_tail = asyncio.create_task(
                            _write_video_frame_after(previous_persist, annotated_bgr)
                        )

        finally:
            if persist_tail is not None:
                try:
                    await persist_tail
                except Exception as e:
                    print(f"[WS {session_id}] Video persistence task failed: {e!r}")
            try:
                await asyncio.to_thread(_flush_frame_records)
            except Exception as e:
                print(f"[WS {session_id}] JSON persistence failed: {e!r}")
            if writer is not None:
                # Finalize the MP4 even when the client disconnects abruptly.
                try:
                    await asyncio.to_thread(writer.release)
                except Exception:
                    pass
            summary["ended"] = datetime.now().isoformat()
            latency_stats = summary.get("server_latency_ms", {})
            latency_count = int(latency_stats.get("count", 0) or 0)
            latency_sum = float(latency_stats.pop("sum", 0.0) or 0.0)
            latency_stats["mean"] = latency_sum / latency_count if latency_count > 0 else 0.0
            try:
                # Always write the summary so runs_server shows what happened.
                _save_json_file(out_summary_path, summary)
            except Exception:
                pass

    try:
        await asyncio.gather(receiver_loop(), processor_loop())
    finally:
        try:
            await ws.close()
        except Exception:
            pass
