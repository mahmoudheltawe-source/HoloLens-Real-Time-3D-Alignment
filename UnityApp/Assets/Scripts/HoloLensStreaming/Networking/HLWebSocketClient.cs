// HLWebSocketClient.cs
// Unity 2022+ Editor/Standalone + UWP HoloLens client using ClientWebSocket.
/*
This file implements the Unity WebSocket client for live HoloLens streaming.
It connects to the Python server, sends a hello configuration, streams JPEG frames with
camera pose and intrinsics, receives segmentation results, parses them into Unity data
classes, and sends optional Unity placement feedback back to the server.
*/
using System;
using System.Collections.Generic;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

[DisallowMultipleComponent]
public class HLWebSocketClient : MonoBehaviour
{
    // This component owns the WebSocket session between Unity and the FastAPI server.
    [Header("Server")]
    
    [Tooltip("Example: ws://127.0.0.1:8000/ws  (PC)  |  ws://<PC-IP>:8000/ws (HoloLens)")]
    public string serverUrl = "ws://127.0.0.1:8000/ws";
    public bool connectOnStart = true;

    [Header("HoloLens Runtime Safety")]
    public bool rewriteLegacy8765To8000 = true;
    public bool warnIfLocalhostOnDevice = true;

    [Header("Handshake")]
    [Tooltip("If true, StreamingBootstrap can wait until hello_ack is received before sending frames.")]
    public bool waitForHelloAckBeforeStreaming = true;

    public bool HasHelloAck { get; private set; } = false;
    public string SessionId { get; private set; } = "";

    [Header("Hello / Processing Config (sent to server)")]
    public HelloCfg cfg = new HelloCfg();

    [Header("Streaming")]
    [Tooltip("If true, drop frames when a send is already in progress (recommended for real-time).")]
    public bool dropIfBusy = true;
    [Tooltip("Applies small live payload defaults at runtime. Disable only when you want the Inspector cfg values exactly.")]
    public bool forceLiveOptimizedHandshake = true;

    [Header("Debug")]
    public bool logTraffic = false;

    // High-level events
    public event Action<DetectionResponse> OnDetectionsReceived;

    // Raw "result" message event
    public event Action<ResultMessage> OnResult;

    public event Action<byte[]> OnAnnotatedJpegReceived;

    public event Action<string> OnStatus;

    public float[] camera_to_world;


    // -------------------- Message Models --------------------

    [Serializable]
    public class HelloCfg
    {
        // These fields are serialized into the initial hello message sent to the server.
        public string task = "shape";
        public int process_every = 1;
        public float conf = 0.25f;
        public float iou = 0.5f;
        public int imgsz = 256;
        public int topk = 3;
        public string tracker = "bytetrack.yaml";

        public bool want_annotated_video = true;
        public int annotated_video_every_n = 4;
        public bool return_annotated_jpeg_live = false;
        public int live_annotated_jpeg_quality = 45;
        public int live_annotated_max_width = 384;
        public int overlay_thickness = 4;
        public float output_fps = 20.0f;

        public bool draw_bbox = false;
        public int max_poly_points = 40;

        public bool depth_is_mm = true;
        public float depth_scale = 1.0f;
        public int sample_radius = 2;

        public string depth_mode = "range";
        public bool return_world_ray = true;
        public bool return_world_point = true;
        public bool return_world_outline = false;
    }

    [Serializable] private class TypeProbe { public string type; }

    [Serializable]
    private class HelloMsg
    {
        public string type = "hello";
        public HelloCfg cfg;
    }

    [Serializable]
    private class HelloAckMsg
    {
        public string type;
        public string session_id;
        public HelloCfg cfg;
        public SavedMsg saved;
    }

    [Serializable]
    private class SavedMsg
    {
        public string annotated_video_url;
        public string summary_json_url;
        public string summary_json_url_alt;
    }

    [Serializable]
    private class ErrorMsg
    {
        public string type;
        public string message;
    }

    [Serializable]
    public class FrameHeader
    {
        // The server routes frame metadata by this message type.
        public string type = "frame";

        public long frameId;
        public double timestampSec;

        public int width;
        public int height;
        public string imageFormat = "jpeg";
        public int rowStride;

        public int rotationDeg;
        public bool verticallyMirrored;

        public float fx, fy, cx, cy;

        public SerializablePose cameraPose;

        // The server parses this flat 4x4 matrix for world-ray and world-point output.
        public float[] camera_to_world;

        // Calibrated PV-camera rays sampled with CameraIntrinsics.UnprojectAtUnitDepth.
        public int unprojectionGridCols;
        public int unprojectionGridRows;
        public float[] unprojectionGridXY;

        public int jpegBytesLen;

        public bool hasDepth = false;
        public int depthBytesLen = 0;
    }

    [Serializable]
    public class SerializablePose
    {
        public SerializableVector3 position;
        public SerializableQuaternion rotation;
    }

    [Serializable] public class SerializableVector3 { public float x, y, z; }
    [Serializable] public class SerializableQuaternion { public float x, y, z, w; }

    [Serializable] public class XY { public float x, y; }
    [Serializable] public class XYZ { public float x, y, z; }

    [Serializable]
    public class Detection
    {
        // Label aliases let Unity parse multiple supported server response field names.
        public string label;
        public string lab;

        public float conf;
        public float score;

        public int class_id = -1;
        public int classId = -1;

        // Bounding box variants cover normalized, pixel, flat, and object-shaped responses.
        public float cx, cy, w, h;
        public float[] bbox_norm_xywh;
        public float[] bbox_norm_xyxy;
        public float[] bbox_xywh;
        public float[] bbox_xyxy;

        public BBox bbox_norm_xywh_obj;
        public BBox bbox_norm_xyxy_obj;
        public BBox bbox_xywh_obj;
        public BBox bbox_xyxy_obj;

        public float x1, y1, x2, y2;
        public float left, top, right, bottom;

        public BBox bbox;

        public int trackId;
        public int track_id;

        // ---------------- 3D center ----------------
        public bool hasWorld;
        public bool has_world;
        public float wx, wy, wz;

        public bool hasDepth;
        public bool has_depth;
        public float depthMeters;
        public float depth_meters;

        // Nested ray object sent by the current server response.
        [Serializable]
        public class RayMsg
        {
            public float ox, oy, oz;
            public float dx, dy, dz;
        }
        public RayMsg ray;

        // Flat ray aliases are kept so compatibility server responses still parse.
        public float ray_ox, ray_oy, ray_oz;
        public float ray_dx, ray_dy, ray_dz;

        public string missing3dReason;

        // ---------------- 2D outline ----------------
        public float[] outline_norm_xy_flat;
        public float[] outline_px_xy_flat;

        public XY[] outline_norm_xy;
        public XY[] outline_px_xy;

        public float[] outline;
        public float[] polygon_norm_xy_flat;
        public float[] polygon_px_xy_flat;
        public XY[] polygon_norm_xy;
        public XY[] polygon_px_xy;

        // World rays for each outline point, computed from the exact frame pose used by the server.
        public float[] outline_ray_origin_xyz;
        public float[] outline_ray_dir_xyz_flat;

        // ---------------- Optional 3D outline ----------------
        public float[] outline_world_xyz_flat;
        public XYZ[] outline_world_xyz;

        [Serializable]
        public class BBox
        {
            public float cx, cy, w, h;
            public float x1, y1, x2, y2;
            public float left, top, right, bottom;
        }

        /// <summary>
        /// Returns a world-space ray if the server provided one (nested "ray" or flat ray_* fields).
        /// </summary>
        public bool TryGetWorldRay(out Vector3 origin, out Vector3 direction)
        {
            // Prefer the nested ray because that is the current server format.
            origin = default;
            direction = default;

            if (ray != null)
            {
                origin = new Vector3(ray.ox, ray.oy, ray.oz);
                direction = new Vector3(ray.dx, ray.dy, ray.dz);
                return direction.sqrMagnitude > 1e-8f;
            }

            // Fall back to the flat ray fields.
            origin = new Vector3(ray_ox, ray_oy, ray_oz);
            direction = new Vector3(ray_dx, ray_dy, ray_dz);
            return direction.sqrMagnitude > 1e-8f;
        }

        public bool TryGetDepthMeters(out float meters)
        {
            // Prefer the camelCase depth value, then accept the snake_case alias.
            meters = (depthMeters != 0f) ? depthMeters : depth_meters;
            bool hd = hasDepth || has_depth;
            return hd && meters > 1e-6f;
        }

        public int GetTrackIdSafe()
        {
            // Track id can be sent under either naming convention.
            int id = (trackId != 0) ? trackId : track_id;
            return id;
        }

        public string GetLabelSafe()
        {
            // Label aliases avoid empty world labels when one naming style is missing.
            if (!string.IsNullOrEmpty(label)) return label;
            if (!string.IsNullOrEmpty(lab)) return lab;
            return "object";
        }

        public bool TryGetWorldPoint(out Vector3 p)
        {
            // World point fields are valid only when the server marked them present.
            bool hw = hasWorld || has_world;
            p = new Vector3(wx, wy, wz);
            return hw;
        }
    }

    [Serializable]
    public class DetectionResponse
    {
        public string type = "detections";
        public long frameId;
        public double timestampSec;
        public int width;
        public int height;
        public int rotationDeg;
        public bool verticallyMirrored;
        public Detection[] objects;
        public string note;
    }

    
    [Serializable]
    public class PlacementFeedback
    {
        public int id;
        public int trackId;
        public string label;
        public float conf;

        public bool hasDepth;
        public float depthMeters;

        public bool hasWorld;
        public float wx, wy, wz;

        public float u;
        public float v;

        public string source;
        public string reason;
    }

    [Serializable]
    private class PlacementFeedbackMsg
    {
        public string type = "placement";
        public string session_id;
        public long frameId;
        public double timestampSec;
        public PlacementFeedback[] objects;
    }

    [Serializable]
    public class ResultMessage
    {
        public string type; // may be missing
        public string session_id;

        public long frameId;
        public long frame_index;
        public long frame_id;

        public double timestampSec;
        public bool processed;
        public float latency_ms;
        public int width;
        public int height;
        public int rotationDeg;
        public bool verticallyMirrored;

        public Detection[] objects;
        public string note;
        public string annotated_jpeg_b64;

        // server may include this; harmless
        public Detection[] objects_3d;
    }

    // -------------------- Internal State --------------------

    private ClientWebSocket _ws;
    private CancellationTokenSource _cts;
    private Task _recvTask;

    private readonly Queue<string> _incomingText = new Queue<string>();
    private readonly object _incomingLock = new object();

    private readonly SemaphoreSlim _sendLock = new SemaphoreSlim(1, 1);

    private long _sentFrames = 0;
    private bool _disposed = false;

    public bool IsConnected => _ws != null && _ws.State == WebSocketState.Open;

    private async void Start()
    {
        // Connect automatically for the HoloLensStreaming scene when enabled in the Inspector.
        if (connectOnStart)
            await Connect();
    }

    private void Update()
    {
        // Process text messages on the Unity main thread so event subscribers can touch scene objects.
        while (true)
        {
            string msg = null;
            lock (_incomingLock)
            {
                if (_incomingText.Count > 0) msg = _incomingText.Dequeue();
            }
            if (msg == null) break;

            msg = SanitizeForJsonUtility(msg);

            if (logTraffic) Debug.Log($"[HLWebSocketClient] RX: {TrimForLog(msg)}");

            try
            {
                // First read only the message type so the full payload can be parsed into the right model.
                var probe = JsonUtility.FromJson<TypeProbe>(msg);

                if (probe == null || string.IsNullOrEmpty(probe.type))
                {
                    // Some saved server builds sent result JSON without a type field.
                    // Try both result shapes before declaring the message unknown.
                    if (TryHandleTypelessResult(msg)) continue;
                    if (TryHandleTypelessDetections(msg)) continue;

                    OnStatus?.Invoke("RX unknown (no type)");
                    continue;
                }

                switch (probe.type)
                {
                    case "hello_ack":
                        {
                            var ack = JsonUtility.FromJson<HelloAckMsg>(msg);
                            HasHelloAck = true;
                            SessionId = (ack != null) ? (ack.session_id ?? "") : "";
                            OnStatus?.Invoke($"Hello ACK (session={SessionId})");
                            break;
                        }

                    case "detections":
                        {
                            var det = JsonUtility.FromJson<DetectionResponse>(msg);
                            OnDetectionsReceived?.Invoke(det);
                            break;
                        }

                    case "result":
                        {
                            var r = JsonUtility.FromJson<ResultMessage>(msg);
                            HandleResult(r);
                            break;
                        }

                    case "error":
                        {
                            var err = JsonUtility.FromJson<ErrorMsg>(msg);
                            OnStatus?.Invoke($"Server error: {err.message}");
                            break;
                        }

                    default:
                        OnStatus?.Invoke($"RX unsupported type: {probe.type}");
                        break;
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[HLWebSocketClient] Failed to parse message: {e.Message}\n{msg}");
            }
        }
    }

    private void OnDisable() { _ = Disconnect(); }
    private void OnDestroy() { _ = Disconnect(); }

    public async Task Connect()
    {
#if UNITY_WEBGL
        OnStatus?.Invoke("WebSockets (ClientWebSocket) not supported on WebGL.");
        return;
#else
        // Start from a clean socket so reconnects do not reuse stale state.
        await Disconnect();

        _disposed = false;
        HasHelloAck = false;
        SessionId = "";

        _cts = new CancellationTokenSource();
        _ws = new ClientWebSocket();
        _ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);

        try
        {
            // The effective URL fixes common HoloLens setup mistakes before connecting.
            string effectiveUrl = GetEffectiveServerUrl();
            var uri = new Uri(effectiveUrl);
            OnStatus?.Invoke($"Connecting: {effectiveUrl}");
            await _ws.ConnectAsync(uri, _cts.Token);

            OnStatus?.Invoke("Connected.");
            if (logTraffic) Debug.Log("[HLWebSocketClient] WS Open");

            _recvTask = Task.Run(() => ReceiveLoop(_cts.Token));

            // The hello message tells the server what detection task and output size to use.
            await SendHelloAsync();
        }
        catch (Exception e)
        {
            OnStatus?.Invoke($"Connect failed: {e.Message}");
            Debug.LogError(e);
            await Disconnect();
        }
#endif
    }

    public async Task Disconnect()
    {
        // Disconnect is safe to call from Unity lifecycle methods more than once.
        if (_disposed) return;
        _disposed = true;

        try { _cts?.Cancel(); } catch { }

        try
        {
            if (_ws != null)
            {
                if (_ws.State == WebSocketState.Open || _ws.State == WebSocketState.CloseReceived)
                {
                    try { await _ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "bye", CancellationToken.None); }
                    catch { }
                }
                _ws.Dispose();
                _ws = null;
            }
        }
        catch { }

        try { _cts?.Dispose(); _cts = null; } catch { }

        HasHelloAck = false;
        SessionId = "";
    }

    
    private string GetEffectiveServerUrl()
    {
        // Normalize common server URL mistakes while preserving the Inspector value.
        string url = string.IsNullOrWhiteSpace(serverUrl) ? "ws://127.0.0.1:8000/ws" : serverUrl.Trim();

        try
        {
            var uri = new Uri(url);

            if (rewriteLegacy8765To8000 && uri.Port == 8765)
            {
                // Earlier scripts used port 8765, but the FastAPI server listens on 8000.
                var builder = new UriBuilder(uri) { Port = 8000 };
                url = builder.Uri.ToString();
                OnStatus?.Invoke("Rewriting legacy WS port 8765 -> 8000");
            }

#if (UNITY_WSA && !UNITY_EDITOR) || WINDOWS_UWP
            if (warnIfLocalhostOnDevice)
            {
                string host = uri.Host.ToLowerInvariant();
                if (host == "127.0.0.1" || host == "localhost")
                {
                    OnStatus?.Invoke("HoloLens cannot use localhost for the PC server. Set Networking.serverUrl to ws://<PC-IP>:8000/ws");
                }
            }
#endif
        }
        catch (Exception e)
        {
            OnStatus?.Invoke($"Invalid serverUrl '{url}': {e.Message}");
        }

        return url;
    }

    private static float[] MatrixToFloat16(Matrix4x4 m)
    {
        // Flatten a Unity matrix in row-major order for JSON serialization.
        return new float[]
        {
        m.m00, m.m01, m.m02, m.m03,
        m.m10, m.m11, m.m12, m.m13,
        m.m20, m.m21, m.m22, m.m23,
        m.m30, m.m31, m.m32, m.m33
        };
    }


    private async Task SendHelloAsync()
    {
        // Send one configuration message before any frames are streamed.
        if (!IsConnected) return;

        cfg.task = "shape";
        cfg.draw_bbox = false;
        if (forceLiveOptimizedHandshake)
            ApplyLiveOptimizedHandshakeDefaults();

        var hello = new HelloMsg { cfg = cfg };
        string json = JsonUtility.ToJson(hello);

        if (logTraffic) Debug.Log($"[HLWebSocketClient] TX hello: {TrimForLog(json)}");
        await SendTextAsync(json);
    }

    private void ApplyLiveOptimizedHandshakeDefaults()
    {
        // These defaults keep HoloLens live streaming responsive over Wi-Fi.
        cfg.process_every = 1;
        cfg.imgsz = 256;
        cfg.topk = 3;
        cfg.tracker = "bytetrack.yaml";
        // Save a sampled annotated MP4 on the server without returning video frames live.
        cfg.want_annotated_video = true;
        cfg.annotated_video_every_n = 4;
        cfg.return_annotated_jpeg_live = false;
        cfg.live_annotated_jpeg_quality = 45;
        cfg.live_annotated_max_width = 384;
        cfg.overlay_thickness = 4;
        cfg.output_fps = 20.0f;
        cfg.draw_bbox = false;
        cfg.max_poly_points = 40;
        cfg.return_world_ray = true;
        cfg.return_world_point = true;
    }

    // RGB-only
    public async Task SendFrameJpegAsync(
        byte[] jpegBytes,
        int width, int height,
        int rotationDeg, bool verticallyMirrored,
        float fx, float fy, float cx, float cy,
        Transform cameraTransform,
        float[] cameraToWorldSnapshot,
        double timestampSec,
        string imageFormat = "jpeg",
        int rowStride = 0,
        int unprojectionGridCols = 0,
        int unprojectionGridRows = 0,
        float[] unprojectionGridXY = null)
    {
        // Reuse the depth-capable overload with no depth payload.
        await SendFrameJpegAsync(
            jpegBytes,
            null,
            width, height,
            rotationDeg, verticallyMirrored,
            fx, fy, cx, cy,
            cameraTransform,
            cameraToWorldSnapshot,
            timestampSec,
            imageFormat,
            rowStride,
            unprojectionGridCols,
            unprojectionGridRows,
            unprojectionGridXY
        );
    }

    // RGB + optional Depth PNG
    public async Task SendFrameJpegAsync(
        byte[] jpegBytes,
        byte[] depthPngBytes,
        int width, int height,
        int rotationDeg, bool verticallyMirrored,
        float fx, float fy, float cx, float cy,
        Transform cameraTransform,
        float[] cameraToWorldSnapshot,
        double timestampSec,
        string imageFormat = "jpeg",
        int rowStride = 0,
        int unprojectionGridCols = 0,
        int unprojectionGridRows = 0,
        float[] unprojectionGridXY = null)
    {
        // Drop unusable frames before taking the send lock.
        if (_disposed) return;
        if (!IsConnected) return;
        if (jpegBytes == null || jpegBytes.Length == 0) return;

        if (dropIfBusy && _sendLock.CurrentCount == 0)
            return;

        // Only one frame can be in flight because the protocol sends header, RGB, then depth.
        await _sendLock.WaitAsync();
        try
        {
            if (_disposed || !IsConnected) return;

            long frameId = ++_sentFrames;

            bool hasDepth = (depthPngBytes != null && depthPngBytes.Length > 0);

            // The header is sent as text so the server knows how many binary payloads follow.
            var header = new FrameHeader
            {
                type = "frame",
                frameId = frameId,
                timestampSec = timestampSec,
                width = width,
                height = height,
                imageFormat = string.IsNullOrEmpty(imageFormat) ? "jpeg" : imageFormat,
                rowStride = Math.Max(0, rowStride),

                rotationDeg = rotationDeg,
                verticallyMirrored = verticallyMirrored,

                fx = fx,
                fy = fy,
                cx = cx,
                cy = cy,

                cameraPose = MakePose(cameraTransform),

                // Also send matrix so server can parse it easily.
                camera_to_world = IsValidMatrix(cameraToWorldSnapshot)
                    ? (float[])cameraToWorldSnapshot.Clone()
                    : MakeCameraToWorld(cameraTransform),

                unprojectionGridCols = Math.Max(0, unprojectionGridCols),
                unprojectionGridRows = Math.Max(0, unprojectionGridRows),
                unprojectionGridXY = IsValidUnprojectionGrid(
                    unprojectionGridXY,
                    unprojectionGridCols,
                    unprojectionGridRows)
                    ? (float[])unprojectionGridXY.Clone()
                    : null,

                jpegBytesLen = jpegBytes.Length,

                hasDepth = hasDepth,
                depthBytesLen = hasDepth ? depthPngBytes.Length : 0
            };

            string headerJson = JsonUtility.ToJson(header);
            if (logTraffic) Debug.Log($"[HLWebSocketClient] TX header: {TrimForLog(headerJson)}");
            await SendTextAsync(headerJson);

            if (logTraffic) Debug.Log($"[HLWebSocketClient] TX image={header.imageFormat} bytes={jpegBytes.Length} frameId={frameId}");
            await SendBinaryChunkedAsync(jpegBytes, 64 * 1024);

            if (hasDepth)
            {
                // Depth is sent as a second binary message only when the header declares it.
                if (logTraffic) Debug.Log($"[HLWebSocketClient] TX depth={depthPngBytes.Length} bytes frameId={frameId}");
                await SendBinaryChunkedAsync(depthPngBytes, 16 * 1024);
            }
        }
        catch (Exception e)
        {
            OnStatus?.Invoke($"Send failed: {e.Message}");
        }
        finally
        {
            _sendLock.Release();
        }
    }

    
    private static float[] MakeCameraToWorld(Transform t)
    {
        // Serialize the camera transform matrix so the server can compute world rays.
        if (t == null) return null;

        Matrix4x4 m = t.localToWorldMatrix;

        return new float[]
        {
        m.m00, m.m01, m.m02, m.m03,
        m.m10, m.m11, m.m12, m.m13,
        m.m20, m.m21, m.m22, m.m23,
        m.m30, m.m31, m.m32, m.m33
        };
    }

    private static bool IsValidMatrix(float[] values)
    {
        // A capture-time camera matrix must contain all 16 finite elements.
        if (values == null || values.Length != 16) return false;
        for (int i = 0; i < values.Length; i++)
        {
            if (float.IsNaN(values[i]) || float.IsInfinity(values[i]))
                return false;
        }
        return true;
    }

    private static bool IsValidUnprojectionGrid(float[] values, int cols, int rows)
    {
        if (cols < 2 || rows < 2 || values == null || values.Length != cols * rows * 2)
            return false;

        for (int i = 0; i < values.Length; i++)
        {
            if (float.IsNaN(values[i]) || float.IsInfinity(values[i]))
                return false;
        }
        return true;
    }



    private static SerializablePose MakePose(Transform t)
    {
        // Pose is retained for compatibility with server code that reads position and rotation.
        if (t == null) t = (Camera.main != null) ? Camera.main.transform : null;

        if (t == null)
        {
            return new SerializablePose
            {
                position = new SerializableVector3 { x = 0, y = 0, z = 0 },
                rotation = new SerializableQuaternion { x = 0, y = 0, z = 0, w = 1 }
            };
        }

        var p = t.position;
        var r = t.rotation;

        return new SerializablePose
        {
            position = new SerializableVector3 { x = p.x, y = p.y, z = p.z },
            rotation = new SerializableQuaternion { x = r.x, y = r.y, z = r.z, w = r.w }
        };
    }

    private async Task SendTextAsync(string s)
    {
        // Text messages carry JSON metadata and control messages.
        if (!IsConnected) return;
        if (_cts == null) return;

        byte[] buf = Encoding.UTF8.GetBytes(s);
        await _ws.SendAsync(new ArraySegment<byte>(buf), WebSocketMessageType.Text, true, _cts.Token);
    }

    
    public async Task SendPlacementFeedbackAsync(long frameId, double timestampSec, PlacementFeedback[] objects)
    {
        // Unity sends spatial-mesh placement feedback so the server can save real-world positions.
        if (_disposed) return;
        if (!IsConnected) return;
        if (objects == null || objects.Length == 0) return;

        await _sendLock.WaitAsync();
        try
        {
            if (_disposed || !IsConnected) return;

            var msg = new PlacementFeedbackMsg
            {
                session_id = SessionId,
                frameId = frameId,
                timestampSec = timestampSec,
                objects = objects
            };

            string json = JsonUtility.ToJson(msg);
            if (logTraffic) Debug.Log($"[HLWebSocketClient] TX placement: {TrimForLog(json)}");
            await SendTextAsync(json);
        }
        catch (Exception e)
        {
            OnStatus?.Invoke($"Placement feedback failed: {e.Message}");
        }
        finally
        {
            _sendLock.Release();
        }
    }

    private async Task SendBinaryChunkedAsync(byte[] data, int chunkSize)
    {
        // Chunk large frames to avoid oversized WebSocket send buffers on device.
        if (!IsConnected) return;
        if (_cts == null) return;

        int offset = 0;
        while (offset < data.Length)
        {
            int take = Math.Min(chunkSize, data.Length - offset);
            bool end = (offset + take) >= data.Length;
            await _ws.SendAsync(new ArraySegment<byte>(data, offset, take), WebSocketMessageType.Binary, end, _cts.Token);
            offset += take;
        }
    }

    private async Task ReceiveLoop(CancellationToken ct)
    {
        // Background receive loop stores complete text messages for main-thread processing.
        byte[] buffer = new byte[1024 * 64];

        try
        {
            while (_ws != null && _ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
            {
                using (var ms = new MemoryStream())
                {
                    // Reassemble fragmented WebSocket messages before parsing them.
                    WebSocketReceiveResult res;
                    do
                    {
                        res = await _ws.ReceiveAsync(new ArraySegment<byte>(buffer), ct);

                        if (res.MessageType == WebSocketMessageType.Close)
                            return;

                        if (res.Count > 0)
                            ms.Write(buffer, 0, res.Count);

                    } while (!res.EndOfMessage);

                    if (res.MessageType == WebSocketMessageType.Text)
                    {
                        string msg = Encoding.UTF8.GetString(ms.ToArray());
                        lock (_incomingLock) _incomingText.Enqueue(msg);
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            OnStatus?.Invoke($"Receive loop ended: {e.Message}");
        }
    }

    // -------------------- Typeless handling --------------------

    private bool TryHandleTypelessResult(string msg)
    {
        // Result-like payloads usually contain objects and a frame id.
        if (!msg.Contains("\"objects\"") || !msg.Contains("\"frameId\""))
            return false;

        var r = JsonUtility.FromJson<ResultMessage>(msg);
        if (r == null || r.objects == null) return false;

        HandleResult(r);
        return true;
    }

    private bool TryHandleTypelessDetections(string msg)
    {
        // Detection-like payloads use the same minimal frame/object markers.
        if (!msg.Contains("\"objects\"") || !msg.Contains("\"frameId\""))
            return false;

        var det = JsonUtility.FromJson<DetectionResponse>(msg);
        if (det == null || det.objects == null) return false;

        OnDetectionsReceived?.Invoke(det);
        return true;
    }

    private void HandleResult(ResultMessage r)
    {
        // Fan out one server result to raw result listeners, image preview, and detection listeners.
        if (r == null) return;

        OnResult?.Invoke(r);

        if (!string.IsNullOrEmpty(r.annotated_jpeg_b64))
        {
            // The server can optionally send a JPEG preview for UI debugging.
            try
            {
                OnAnnotatedJpegReceived?.Invoke(Convert.FromBase64String(r.annotated_jpeg_b64));
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[HLWebSocketClient] Failed to decode annotated JPEG: {e.Message}");
            }
        }

        // Accept all frame id aliases so compatibility server JSON still produces a valid response.
        long fid =
            (r.frameId != 0) ? r.frameId :
            (r.frame_id != 0) ? r.frame_id :
            r.frame_index;

        var det = new DetectionResponse
        {
            type = "detections",
            frameId = fid,
            timestampSec = r.timestampSec,
            width = r.width,
            height = r.height,
            rotationDeg = r.rotationDeg,
            verticallyMirrored = r.verticallyMirrored,
            objects = r.objects,
            note = r.note
        };
        OnDetectionsReceived?.Invoke(det);
    }

    // JsonUtility cannot parse null into floats, so replace the numeric nulls we expect.
    private static string SanitizeForJsonUtility(string s)
    {
        // Only touch numeric fields that are declared as non-nullable floats in C#.
        if (string.IsNullOrEmpty(s)) return s;

        s = s.Replace("\"depthMeters\": null", "\"depthMeters\": 0");
        s = s.Replace("\"depth_meters\": null", "\"depth_meters\": 0");

        s = s.Replace("\"wx\": null", "\"wx\": 0");
        s = s.Replace("\"wy\": null", "\"wy\": 0");
        s = s.Replace("\"wz\": null", "\"wz\": 0");

        // Sometimes hasWorld is false but wx, wy, and wz are null; this keeps parsing stable.
        return s;
    }

    private static string TrimForLog(string s)
    {
        // Keep debug logs readable when frame results contain large outlines.
        if (string.IsNullOrEmpty(s)) return s;
        if (s.Length <= 240) return s;
        return s.Substring(0, 240) + "...";
    }
}

