# UnityApp — HoloLens 2 mixed-reality client

Unity client for capture, WebSocket communication, 2D segmentation rendering and conditional world-space alignment. See the [main project README](../README.md) and [Python server guide](../Server/README.md).

## Environment

- Unity editor **2022.3.62f3**, as recorded in [ProjectVersion.txt](ProjectSettings/ProjectVersion.txt).
- Windows for the HoloLens UWP toolchain; install Unity Universal Windows Platform Build Support, Visual Studio 2022 with UWP/C++ tooling and an appropriate Windows SDK.
- Microsoft Mixed Reality OpenXR, Unity OpenXR, MRTK packages, Unity UI, TextMeshPro and spatial mapping/AR components.
- The [package manifest](Packages/manifest.json) refers to bundled package archives under `Packages/MixedReality/`. Keep these paths intact. If Unity reports dependency incompatibilities, review the Package Manager and Console rather than blindly upgrading or deleting packages.

## Open and configure

1. In Unity Hub, add the repository's `UnityApp` folder as an existing project.
2. Install/open with the recorded Unity version and let Unity import assets. Resolve package or compile errors before building.
3. Open [Assets/Scenes/HoloLensStreaming.unity](Assets/Scenes/HoloLensStreaming.unity). It is the active scene in [EditorBuildSettings.asset](ProjectSettings/EditorBuildSettings.asset).
4. Start the [Python backend](../Server/README.md#installation), then select the **Networking** GameObject and update the `HLWebSocketClient.serverUrl` Inspector field.
   - On the same PC in the Editor: `ws://127.0.0.1:8000/ws`.
   - For HoloLens: `ws://<PC-LAN-IP>:8000/ws`. Replace the placeholder with the current server computer's LAN IPv4 address, not the headset address.
5. Verify the references on the camera provider, WebSocket client, bootstrap, 2D overlay, world placer and spatial mesh objects. Start Play mode for a webcam-based smoke test.

## Live scene components

| GameObject | Main responsibility |
| --- | --- |
| `CameraStream` | Capture frames with PVFrameProvider. |
| `Networking` | HLWebSocketClient, configuration and live frame transport. |
| `StreamingBootstrapGO` | Orchestrate capture, network results, overlay and depth estimates. |
| `OverlayCanvas` / `Overlay` | Preview and 2D outline/label rendering. |
| `World` / `AnchorMarker` | WorldAnchorPlacer and optional visual marker. |
| `DepthProviderGO` | Spatial raycast-based depth and world position estimates. |
| `SpatialMeshRoot` / `SpatialMeshColliderBinderGO` | Spatial mesh container, colliders and layer setup. |
| `XR Origin (VR)` / `ARSpatialMeshManager` | XR camera and spatial scanning. |

## Core C# scripts

Paths below are relative to `Assets/Scripts/HoloLensStreaming/`.

| Script | Responsibility |
| --- | --- |
| [Camera/PVFrameProvider.cs](Assets/Scripts/HoloLensStreaming/Camera/PVFrameProvider.cs) | HoloLens PV camera (MediaCapture) / Editor webcam, frame timestamps, format, intrinsics and camera pose. |
| [Networking/HLWebSocketClient.cs](Assets/Scripts/HoloLensStreaming/Networking/HLWebSocketClient.cs) | WebSocket handshake, binary image packets, result parsing and placement feedback. |
| [StreamingBootstrap.cs](Assets/Scripts/HoloLensStreaming/StreamingBootstrap.cs) | Coordinate the live pipeline, normalize mapping and reject/clear stale results. |
| [Overlay/LiveOverlayRenderer.cs](Assets/Scripts/HoloLensStreaming/Overlay/LiveOverlayRenderer.cs) | Draw normalized 2D polygons and labels on an appropriately fitted video rectangle. |
| [World/WorldAnchorPlacer.cs](Assets/Scripts/HoloLensStreaming/World/WorldAnchorPlacer.cs) | Place or draw world-space contours using valid world points/rays, spatial mesh and camera-plane fallbacks. |
| [SpatialDepthProvider.cs](Assets/Scripts/HoloLensStreaming/SpatialDepthProvider.cs) | Translate normalized image points into camera rays and mesh hits. |
| [SpatialMeshColliderBinder.cs](Assets/Scripts/HoloLensStreaming/SpatialMeshColliderBinder.cs) | Ensure spatial mesh chunks have raycast colliders and appropriate layer assignment. |
| [PlaceObjectsFromDetections.cs](Assets/Scripts/HoloLensStreaming/PlaceObjectsFromDetections.cs) | Optional marker placement from detection geometry. |
| [PlaceModelsFromBootstrap.cs](Assets/Scripts/HoloLensStreaming/PlaceModelsFromBootstrap.cs) | Experimental model spawning; not full model registration. |
| [RayToSpatialHit.cs](Assets/Scripts/HoloLensStreaming/RayToSpatialHit.cs), [SpatialMeshDebugHUD.cs](Assets/Scripts/HoloLensStreaming/SpatialMeshDebugHUD.cs) | Spatial hit helper and diagnostics. |

Other workflows live under [Assets/Scripts/NetworkService](Assets/Scripts/NetworkService), [Mangers](Assets/Scripts/Mangers), [Mesh](Assets/Scripts/Mesh), and [Yolo Code](Assets/Scripts/Yolo%20Code). These include HTTP image/video clients, photo capture, scene uploads, RGB/depth tests, older projection and pose experiments. Not every legacy or experimental script is part of the active live scene.

## HoloLens 2 deployment

1. Enable developer mode and prepare the headset for deployment using Windows Device Portal or Visual Studio pairing.
2. In Unity Build Settings, select **Universal Windows Platform**, ARM64 and D3D project type. Ensure `HoloLensStreaming` is enabled.
3. Verify XR Plug-in Management/OpenXR and HoloLens support. Inspect required UWP capabilities, especially Webcam, SpatialPerception, InternetClient and PrivateNetworkClientServer; enable other capabilities only as required by app functionality.
4. Build into a separate output folder (outside the tracked source where practical).
5. Open the generated solution in Visual Studio. Select **Release**, **ARM64**, **Remote Machine**, and the **HoloLens IP address** as the deployment target.
6. Pair if requested, deploy, then start the app while the backend is running and reachable.
7. Look around to allow spatial mapping to build a mesh, then point the headset at supported objects. Review the server logs and Unity placement feedback.

The deployment IP and inference IP are different concepts: Visual Studio targets the headset; `serverUrl` targets the PC. Recheck the server URL when the PC changes networks.

## Testing without HoloLens

- Verify server image/video endpoints using your own media or the retained Unity assets in `Assets/TestUploads/` and `Assets/StreamingAssets/`. The Server directory contains no example media.
- In the Unity Editor, use a local webcam and the loopback WebSocket URL. Check that incoming detections and 2D overlays correspond to the visible image.
- An offline UWP build can be compiled without a connected headset, provided the toolchain is installed; actual deployment and validation of PV camera calibration, see-through rendering, and spatial mapping require the physical device.

## Alignment and performance

Output coordinates are normalized to the source frame dimensions. Unity corrects rotation, vertical mirroring and aspect fit before drawing. A spatial raycast estimates a surface location only when a valid collider is hit. When reliable mesh/depth geometry is unavailable, the world renderer can use a camera-plane fallback or skip a placement. A visible outline alone is not proof of exact world-space registration.

The optimized configuration uses a 20 FPS capture/output target, small image width (384 pixels), reduced polygon resolution and top-k 3. Busy frames can be dropped, old results rejected and overlays cleared after approximately 0.65 seconds without new data under default settings. Actual speed and alignment depend on the server, network and headset motion.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No server connection | Backend health, `Networking.serverUrl`, LAN address and firewall. |
| Camera preview missing in Editor | Webcam permission, active camera and PVFrameProvider Inspector references. |
| Shifted outline | Source size, rotation/mirror mapping, latency, camera pose timing and aspect fit. |
| No 3D placement | Spatial mapping permission, mesh coverage, `SpatialMesh` layer, collider binder and depth/world provider references. |
| Stale outlines | Frame queue, inference latency, timestamp handling and stale-result thresholds. |
| Build errors | Correct editor, installed UWP tools, packages, scene references and OpenXR configuration. |

Do not interpret a successful Editor test as verification of headset deployment or 3D accuracy.
