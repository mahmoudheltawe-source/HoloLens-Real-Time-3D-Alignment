# Real-Time 3D Model Alignment on HoloLens 2

A mixed-reality computer vision project connecting **Microsoft HoloLens 2**, **Unity (C#)** and a **Python FastAPI server**. The system recognizes and segments real-world objects, tracks them across live camera frames, and displays contours and labels in the headset. It also estimates 3D placement using camera geometry and spatial mapping when the necessary data is available.

**Course:** Topics in Image Processing · Ben-Gurion University of the Negev  
**Authors:** Mahmoud Haj Yahya and Kareem Haj Yahya

## Project walkthrough

[![Project walkthrough: camera capture, segmentation, and 3D placement](docs/walkthrough.gif)](docs/walkthrough.mp4)

[Watch or download the MP4 walkthrough](docs/walkthrough.mp4)

This short walkthrough uses an archived RGB image and its saved segmentation outline from the project, alongside an explanatory diagram of the live pipeline. The original example media have been removed from the Server directory; the walkthrough remains available here. It is not a new HoloLens device recording or proof of measured 3D alignment accuracy.

## Architecture

```mermaid
flowchart LR
    A["HoloLens 2 / Unity<br/>RGB + camera metadata"] -->|WebSocket| B["FastAPI server"]
    B --> C["YOLOv8 segmentation<br/>ByteTrack live tracking"]
    C --> D["Detections, labels,<br/>normalized contours, optional rays"]
    D -->|WebSocket| E["Unity overlay renderer"]
    E --> F["Spatial mesh raycast<br/>or camera-plane fallback"]
    F -->|Placement feedback| B
    B --> G["Annotated video<br/>JSON / NDJSON logs"]
```

1. Unity captures frames and camera metadata from the PV camera (or a webcam in the Editor).
2. The server processes the latest frame using YOLOv8 instance segmentation and live ByteTrack tracking.
3. Detection results include class, confidence, track ID, bounding box and polygon coordinates, with optional depth, rays and world coordinates.
4. Unity maps normalized image coordinates to its screen or world view, accounting for rotation and mirroring. Spatial raycasts can estimate placement against physical surfaces; fallback rendering is used when appropriate.
5. The server records session artifacts for later analysis.

## Main capabilities

- HTTP image/video detection and segmentation, plus live WebSocket streaming.
- Object contours and labels with track IDs during live processing.
- Separate offline RGB/depth endpoints for 3D bounding boxes and contours.
- Camera-intrinsic and camera-to-world geometry, spatial-mesh raycasting, and approximate placement.
- Latency controls: a latest-frame queue, bounded pending work, and stale-overlay cleanup.
- Server-side annotated video, frame logs and Unity placement feedback.

## Repository structure

| Directory | Purpose |
| --- | --- |
| [Server/](Server/) | Python backend, model weights, dependencies and API routes. |
| [UnityApp/](UnityApp/) | Unity scene, C# capture/networking/rendering scripts, XR configuration and assets. |
| [docs/](docs/) | Project walkthrough media. |

**Component documentation:** [Server setup and API](Server/README.md) · [Unity setup and HoloLens deployment](UnityApp/README.md)

## Quick start

1. Clone the repository with an authorized GitHub account.
2. Follow the [server setup](Server/README.md#installation) to install dependencies.
3. Start the backend from the repository root:

   ```bash
   cd Server
   python -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```

4. Open `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs` on the server PC.
5. Open `UnityApp` in Unity Hub using editor version **2022.3.62f3**. Open `Assets/Scenes/HoloLensStreaming.unity`.
6. Configure the `Networking` GameObject's `HLWebSocketClient.serverUrl` to `ws://<PC-LAN-IP>:8000/ws` for the device, or `ws://127.0.0.1:8000/ws` for the Editor on the server PC.
7. Test in the Editor, then build and deploy a UWP ARM64 application as described in the [Unity guide](UnityApp/README.md).

### Try it without a headset

With the server running, upload your own video to `POST /detect_shape_video` through Swagger UI at `http://127.0.0.1:8000/docs`. Open the relative URL in `saved.annotated_video_url` against the server address to review the resulting annotated video. You can also upload your own image to `POST /detect_shape`. If desired, use the [Unity test video](UnityApp/Assets/StreamingAssets/chickens.mp4) or [Unity test image](UnityApp/Assets/TestUploads/labtop.jpg). No example media are bundled in the Server directory.

## Project status and limitations

This is an academic research prototype, not a production-ready, fully standalone application. The project report describes successful live capture, detection, tracking and outline display, but spatial placement is conditional. Accurate alignment depends on calibration, camera timing, network and inference latency, lighting, and spatial-mesh coverage. A camera-plane fallback is not a validated world-space measurement, and full arbitrary 3D CAD model registration is not established.

Live defaults currently target 20 FPS and cap returned detections at three objects; actual inference throughput can be lower. No validated universal detection range or occlusion accuracy is claimed. The default model covers supported COCO classes, not every specialized device. The local HTTP/WebSocket server has no application authentication or TLS; use a trusted network and handle stored camera data responsibly.

## Technology

Python · FastAPI · Uvicorn · Ultralytics YOLOv8 · ByteTrack · OpenCV · NumPy · Unity · C# · OpenXR · MRTK · HoloLens 2
