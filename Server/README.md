# Server — FastAPI image processing and live inference

The Python backend receives RGB media and optional depth/camera metadata from Unity, performs segmentation and object detection, returns geometry and saves results. See the [project overview](../README.md) and [Unity guide](../UnityApp/README.md).

## Files

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Model initialization, HTTP routes, WebSocket transport, geometry, inference and output recording. |
| [requirements.txt](requirements.txt) | Python dependencies. Ultralytics also installs dependencies such as PyTorch, OpenCV and NumPy. |
| `yolov8n-seg.pt` | Default YOLOv8 segmentation weights, loaded once at startup. |
| `yolov8n.pt` | Alternative detection weights; not the default segmentation model. |
| [run_server.bat](run_server.bat), [run_server.sh](run_server.sh) | Server launch helpers. |
| [test_client.py](test_client.py) | Command-line smoke test for the current `/detect_shape` endpoint; provide your own image path. |

## Installation

Use a Python environment compatible with the installed PyTorch/Ultralytics versions (Python 3.11 is a reasonable starting point). From the repository root:

**Windows (PowerShell)**

```powershell
cd Server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

**Linux/macOS**

```bash
cd Server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

The model file is resolved relative to `main.py` by default. A compatible GPU-enabled PyTorch installation is optional; no GPU is required by the documented startup command. Do not run multiple Uvicorn workers for this shared model/session workflow unless concurrency has been evaluated.

Check `http://127.0.0.1:8000/health` for liveness, `/` for the API overview and `/docs` for interactive OpenAPI documentation. For a headset, use the PC's reachable LAN address.

## HTTP API

All upload routes accept multipart form data.

| Method and route | Inputs | Purpose |
| --- | --- | --- |
| GET `/` | — | API overview and live protocol. |
| GET `/health` | — | Liveness check. |
| POST `/detect_square` | `file` (image) | 2D bounding boxes. |
| POST `/detect_shape` | `file` (image) | Instance contours, labels and boxes. |
| POST `/detect_shape_video` | `file` (video) | Per-frame segmentation and recorded annotated video. |
| POST `/scene` | optional `scene_raw`, `scene_meta`, `scene_image` | Store scene data without inference. |
| POST `/detect_square_3d` | `rgb_image`, `depth_image`, `scene_meta` | Backproject detected box corners. |
| POST `/outline_3d` | `rgb_image`, `depth_image`, `scene_meta` | Backproject segmented outlines. |
| POST `/detect_square_3d_video` | `rgb_video`, `depth_npz` or `depth_zip`, `scene_meta` | Offline 3D boxes across frames. |
| POST `/outline_3d_video` | same video/depth/metadata fields | Offline 3D outlines across frames. |
| GET `/runs/<file>` | filename | Serve saved artifacts. |
| WS `/ws` | JSON messages and binary frames | Live inference and placement feedback. |

### Smoke tests

The server directory does not include test images, videos or placeholder metadata. In a second terminal inside `Server`, replace the example paths below with your own media, then run:

```bash
curl -F "file=@/path/to/image.jpg" -F "topk=3" http://127.0.0.1:8000/detect_shape
curl -F "file=@/path/to/video.mp4" -F "max_frames=60" http://127.0.0.1:8000/detect_shape_video
```

You can also run `python test_client.py /path/to/image.jpg`. On Windows PowerShell use `curl.exe` for the curl commands and substitute valid Windows file paths. Alternatively, use `/docs` to upload your own media or the retained [Unity test files](../UnityApp/Assets/TestUploads/) and [sample video](../UnityApp/Assets/StreamingAssets/chickens.mp4). For 3D uploads, supply real calibrated camera metadata corresponding to the RGB/depth inputs. For the video response, open `http://127.0.0.1:8000` plus the relative path in `saved.annotated_video_url`.

## Live protocol

1. Connect to `ws://<PC-IP>:8000/ws`.
2. Send a JSON hello configuration (task, confidence, tracker, frame cadence, output options), then wait for the acknowledgement.
3. Send a JSON frame header (ID, time, dimensions, format, optional camera intrinsics/pose and depth), followed by the binary RGB payload. Send a depth PNG binary message if declared by the header.
4. Receive a result correlated with the frame ID. Objects may contain normalized outline points, bounding boxes, class/label, score, track ID, optional depth, rays and world coordinates. Missing depth/pose is not silently treated as a measured location.
5. Unity can send spatial placement feedback, which the server logs. Session completion saves configured outputs.

JPEG and supported raw BGRA packets are handled by the live decoder. The server uses a one-item latest-frame queue and serializes access to the shared model. During live tracking it uses `model.track(..., persist=True)` with ByteTrack by default. The offline video segmentation route is separate and does not guarantee persistent track IDs.

## Camera geometry

For pixel coordinates `(u,v)`, focal lengths `fx,fy` and principal point `cx,cy`, the pinhole camera ray is proportional to `((u-cx)/fx, (v-cy)/fy, 1)`. The implementation accounts for image-Y-down versus Unity-Y-up conventions and transforms the ray into world space using camera pose. With valid calibrated depth, a 3D point can be estimated using either optical-axis Z depth or range along a normalized ray. Offline RGB and depth inputs must correspond to the same camera view/frame; a random depth image is not valid calibration.

## Configuration

| Environment variable | Server default |
| --- | --- |
| `YOLO_MODEL` | bundled `yolov8n-seg.pt` |
| `CONF_THRESHOLD` | 0.25 |
| `IOU_THRESHOLD` | 0.5 |
| `IMGSZ` | 0 (model/default handling) |
| `TOPK_DEFAULT` | 10 |
| `MAX_OUTLINE_POINTS` | 900 |
| `SIMPLIFY_EPS_PX` | 3.0 |
| `WS_PROCESS_EVERY` | 2 |
| `WS_OUTPUT_FPS` | 30 |
| `YOLO_CPU_THREADS` | up to 4 available cores |
| `OPENCV_THREADS` | 1 |
| `SAVE_DIR` | `runs_server` beside the source |

The Unity optimized handshake overrides several live settings (e.g. top-k 3, inference size 256, max polygon points 40, process every frame, requested output FPS 20). Requested FPS is not measured throughput.

## Saved outputs

The `runs_server/` output directory can contain annotated MP4s, JSON summaries, frame-by-frame NDJSON, Unity placement NDJSON, saved JPEG frames and object data for live sessions, plus results from standalone HTTP routes. Output availability depends on the configuration and whether processing succeeds.

## Troubleshooting

- **Model load failure:** verify the weights and Python/PyTorch dependencies, or set `YOLO_MODEL` to a compatible model path.
- **Cannot connect from HoloLens:** check the PC address, port 8000, trusted-network firewall rules and that both devices can reach each other.
- **No detections:** try a clear image of a supported object; check the confidence threshold and correct segmentation weights.
- **Missing 3D coordinates:** verify synchronized depth, intrinsics and pose; on the headset also check raycast feedback and spatial mesh colliders.
- **Slow results:** reduce resolution/object count, benchmark the inference model and use the latest-frame queue rather than accumulating old frames.

The app has permissive CORS and no built-in authentication/TLS. Run it only on a trusted local network, and manage access to captured images and logs. Do not expose it directly to the public Internet.
