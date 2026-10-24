using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/*
This file is the central bridge between camera capture, WebSocket streaming, live 2D overlays,
and Unity-side 3D placement feedback. It configures HoloLens see-through display behavior,
applies live performance defaults, sends camera frames to the server, converts server detections
into overlay shapes, and sends spatial mesh placement results back to the server summary files.
*/
public class StreamingBootstrap : MonoBehaviour
{
    // This component connects camera capture, WebSocket streaming, 2D overlay, and 3D feedback.
    private const int RealtimeFpsCap = 20;
    private const int RealtimeEncodeWidthCap = 384;
    private const int RealtimeJpegQualityCap = 40;

    public PVFrameProvider frameProvider;
    public HLWebSocketClient ws;
    public LiveOverlayRenderer overlay;

    [Header("Depth / World (Unity-side)")]
    public bool compute3DFromSpatialMesh = true;
    public SpatialDepthProvider depthProvider;

    
    public bool sendSpatialPlacementFeedback = true;

    [Tooltip("If your Unity preview is NOT rotated/flipped to match the server's 'upright' image, enable this.")]
    public bool applyRotationMirrorToOutlines = true;

    
    [Header("HoloLens See-Through View")]
    public bool configureSeeThroughOverlayOnHoloLens = true;
    public bool hideVideoPreviewOnHoloLens = true;
    public bool hideDebugSceneObjectsOnHoloLens = true;
    [Tooltip("Hide the delayed screen-space duplicate and use capture-pose world outlines in the headset.")]
    public bool useWorldLockedOutlinesOnHoloLens = true;
    public string[] debugObjectsToHideOnHoloLens =
    {
        "Floor",
        "Plane",
        "Cube",
        "Dot",
        "Disco 2",
        "RayPOC",
        "BBOXFRAME",
        "bboxprefab",
        "YOLOManager",
        "PhotoCapture",
        "SceneCapture",
        "Activate Camera",
        "Send Scene",
        "MENU",
        "Indicator"
    };

    [Header("Live Server Annotated Preview")]
    public bool showServerAnnotatedPreview = false;
    public bool keepPreviewVisibleForServerAnnotated = false;
    public bool repairOverlayCanvasLayout = true;
    public bool makeOverlayMoreVisibleOnHoloLens = true;

    [Header("Live Performance Defaults")]
    public bool applyLivePerformanceDefaults = true;
    public int liveTargetFps = 20;
    public int liveSendEveryN = 1;
    public int liveMaxEncodeWidth = 384;
    [Range(10, 95)] public int liveJpgQuality = 40;
    public int liveHoloLensMaxFps = 20;
    public int liveHoloLensMaxEncodeWidth = 384;
    public bool liveUseRawBgraOnHoloLens = true;

    [Header("Live Stale Clearing")]
    public bool clearOverlayWhenStale = true;
    public float overlayStaleSeconds = 0.65f;
    [Tooltip("Do not draw a result whose source camera frame is already too old to align with a moving object.")]
    public float maxResultAgeSeconds = 0.5f;

    [Header("HoloLens Outline Calibration")]
    public float liveOutlineDistanceMeters = 2.0f;
    public Vector2 liveOutlineViewportScale = Vector2.one;
    public Vector2 liveOutlineViewportOffset = Vector2.zero;
    public bool useSpatialMeshOutlineRaycast = true;
    public bool projectOutlineOnSingleDepthPlane = true;
    [Range(0f, 1f)] public float minSpatialOutlineHitRatio = 0.35f;

    private int _frameW, _frameH;
    private int _rot;
    private bool _mir;
    private Texture2D _serverAnnotatedTexture;
    private float _lastOverlayResultTime = -999f;
    private bool _overlayClearedForStale = true;
    private bool _renderScreenSpaceOverlay = true;
    private WorldAnchorPlacer _worldPlacer;
    private static readonly List<LiveOverlayRenderer.Detection> EmptyDetections = new List<LiveOverlayRenderer.Detection>();

    [Serializable]
    public class Object3D
    {
        // Object3D stores Unity-side placement data derived from a server detection.
        public int id;
        public string label;
        public float conf;

        public bool hasDepth;
        public float depthMeters;

        public bool hasWorld;
        public Vector3 world;

        public float u; // centroid u in [0..1]
        public float v; // centroid v in [0..1] (server convention, typically top-left origin)
    }

    public IReadOnlyList<Object3D> LastObjects3D => _last3D;
    private readonly List<Object3D> _last3D = new List<Object3D>();

    private void Awake()
    {
        // Apply runtime defaults before wiring events so every component starts in live mode.
        if (applyLivePerformanceDefaults)
            ApplyLivePerformanceDefaults();

        if (ws != null)
        {
            ws.OnDetectionsReceived += OnDetections;
            ws.OnAnnotatedJpegReceived += OnAnnotatedJpegReceived;
        }
        if (frameProvider != null) frameProvider.OnFrameReady += OnFrameReady;

        if (overlay != null)
        {
            // Use outline-only UI because the HoloLens user already sees the real world.
            overlay.ForceOutlineOnlyMode();

            if (frameProvider != null && frameProvider.previewImage != null)
                overlay.SetVideoRect(frameProvider.previewImage.rectTransform);
        }

        // Auto-wire depthProvider.videoRect if possible.
        if (depthProvider != null && frameProvider != null && frameProvider.previewImage != null)
            depthProvider.SetVideoRect(frameProvider.previewImage.rectTransform);

        if (_worldPlacer == null)
            _worldPlacer = FindObjectOfType<WorldAnchorPlacer>();

        if (repairOverlayCanvasLayout)
            RepairOverlayCanvasLayout();
    }

    private void ApplyLivePerformanceDefaults()
    {
        // Reduce bandwidth and stale overlays so the headset view stays close to real time.
        showServerAnnotatedPreview = false;
        keepPreviewVisibleForServerAnnotated = false;

        if (frameProvider != null)
        {
            // These values affect how many JPEG frames are encoded and sent to the server.
            frameProvider.targetFps = Mathf.Clamp(liveTargetFps, 1, RealtimeFpsCap);
            frameProvider.sendEveryN = Mathf.Max(1, liveSendEveryN);
            frameProvider.maxEncodeWidth = Mathf.Clamp(liveMaxEncodeWidth, 160, RealtimeEncodeWidthCap);
            frameProvider.jpgQuality = Mathf.Clamp(liveJpgQuality, 10, RealtimeJpegQualityCap);
            frameProvider.hololensMaxFps = Mathf.Clamp(liveHoloLensMaxFps, 1, RealtimeFpsCap);
            frameProvider.hololensMaxEncodeWidth = Mathf.Clamp(liveHoloLensMaxEncodeWidth, 160, RealtimeEncodeWidthCap);
            frameProvider.maxPendingHoloLensFrames = 1;
            frameProvider.useRawBgraOnHoloLens = liveUseRawBgraOnHoloLens;
        }

        if (ws != null)
            ws.forceLiveOptimizedHandshake = true;

        _worldPlacer = FindObjectOfType<WorldAnchorPlacer>();
        if (_worldPlacer != null)
        {
            // Configure world outlines for see-through HoloLens rendering.
            _worldPlacer.DrawOutline3D = true;
            _worldPlacer.DrawImageOutlineWhenWorldOutlineMissing = true;
            _worldPlacer.PreferCameraPlaneOutline = true;
            _worldPlacer.RedrawCameraPlaneOutlineEveryFrame = true;
            _worldPlacer.UseFixedOverlayDistance = false;
            _worldPlacer.FixedOverlayDistanceMeters = Mathf.Max(0.25f, liveOutlineDistanceMeters);
            _worldPlacer.OutlineViewportScale = liveOutlineViewportScale;
            _worldPlacer.OutlineViewportOffset = liveOutlineViewportOffset;
            _worldPlacer.UseSpatialMeshOutlineRaycast = useSpatialMeshOutlineRaycast;
            _worldPlacer.ProjectOutlineOnSingleDepthPlane = projectOutlineOnSingleDepthPlane;
            _worldPlacer.MinOutlineRaycastHitRatio = minSpatialOutlineHitRatio;
            int spatialMask = LayerMask.GetMask("SpatialMesh");
            _worldPlacer.OutlineRaycastMask = spatialMask != 0 ? spatialMask : ~0;
            _worldPlacer.ShowMarkers = false;
            _worldPlacer.ShowWorldLabels = true;
            _worldPlacer.MaxResultAgeSeconds = Mathf.Max(0.1f, maxResultAgeSeconds);
            _worldPlacer.Smooth = 0;
            // Keep results visible across the measured 4-5 FPS inference cadence without long trails.
            _worldPlacer.StaleSeconds = Mathf.Clamp(overlayStaleSeconds, 0.5f, 1.0f);
            _worldPlacer.OutlineWidth = Mathf.Max(_worldPlacer.OutlineWidth, 0.018f);
            _worldPlacer.OutlineColor = Color.cyan;
            _worldPlacer.LabelScale = 0.08f;
            _worldPlacer.LabelOffsetMeters = 0.14f;
        }
    }

    private void OnDestroy()
    {
        // Unsubscribe from events to avoid callbacks after the scene object is destroyed.
        if (ws != null)
        {
            ws.OnDetectionsReceived -= OnDetections;
            ws.OnAnnotatedJpegReceived -= OnAnnotatedJpegReceived;
        }
        if (frameProvider != null) frameProvider.OnFrameReady -= OnFrameReady;
    }

    private void Start()
    {
#if (UNITY_WSA && !UNITY_EDITOR) || WINDOWS_UWP
        // The see-through view is only applied on the HoloLens build.
        ApplyHoloLensSeeThroughView();
#endif
    }

    
    private void ApplyHoloLensSeeThroughView()
    {
        // Make the Unity camera transparent and hide debug objects for mixed-reality viewing.
        if (!configureSeeThroughOverlayOnHoloLens) return;

        Camera cam = Camera.main;
        if (cam != null)
        {
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0f, 0f, 0f, 0f);
        }

        if (_worldPlacer == null)
            _worldPlacer = FindObjectOfType<WorldAnchorPlacer>();

        if (useWorldLockedOutlinesOnHoloLens && _worldPlacer != null)
        {
            // A screen-space result is already old when it arrives; world rays remain stable as the head moves.
            _renderScreenSpaceOverlay = false;
            if (overlay != null)
                overlay.RenderDetections(EmptyDetections);
        }

        bool shouldHidePreview = hideVideoPreviewOnHoloLens &&
                                 !(showServerAnnotatedPreview && keepPreviewVisibleForServerAnnotated);

        if (shouldHidePreview && frameProvider != null && frameProvider.previewImage != null)
        {
            // Hide the camera preview so the user sees the real world through the headset.
            RawImage preview = frameProvider.previewImage;
            Color c = preview.color;
            preview.color = new Color(c.r, c.g, c.b, 0f);
            preview.raycastTarget = false;
        }

        if (overlay != null)
        {
            Canvas canvas = overlay.GetComponentInParent<Canvas>(true);
            if (canvas != null)
            {
                canvas.renderMode = RenderMode.ScreenSpaceCamera;
                canvas.worldCamera = cam;
                canvas.planeDistance = 1.0f;
                canvas.sortingOrder = 5000;
            }

            if (makeOverlayMoreVisibleOnHoloLens)
            {
                // Labels and lines need to be larger in the headset than in the editor.
                overlay.lineThickness = Mathf.Max(overlay.lineThickness, 10f);
                overlay.labelFontSize = Mathf.Max(overlay.labelFontSize, 44);
                overlay.showLabels = true;
                overlay.showLabelBackground = true;
            }
        }

        if (hideDebugSceneObjectsOnHoloLens)
            HideNamedDebugObjects();
    }

    private void OnAnnotatedJpegReceived(byte[] jpegBytes)
    {
        // Optional debug path that displays the server-rendered JPEG in the preview image.
        if (!showServerAnnotatedPreview) return;
        if (jpegBytes == null || jpegBytes.Length == 0) return;
        if (frameProvider == null || frameProvider.previewImage == null) return;

        if (_serverAnnotatedTexture == null)
            _serverAnnotatedTexture = new Texture2D(2, 2, TextureFormat.RGB24, false);

        if (!ImageConversion.LoadImage(_serverAnnotatedTexture, jpegBytes, false))
            return;

        RawImage preview = frameProvider.previewImage;
        preview.texture = _serverAnnotatedTexture;
        preview.color = Color.white;
        preview.raycastTarget = false;

        AspectRatioFitter fitter = preview.GetComponent<AspectRatioFitter>();
        if (fitter != null && _serverAnnotatedTexture.height > 0)
            fitter.aspectRatio = (float)_serverAnnotatedTexture.width / _serverAnnotatedTexture.height;
    }

    private void RepairOverlayCanvasLayout()
    {
        // Stretch the preview and overlay roots so normalized detection coordinates line up.
        if (frameProvider != null && frameProvider.previewImage != null)
            StretchToParent(frameProvider.previewImage.rectTransform);

        if (overlay != null)
        {
            RectTransform overlayRoot = overlay.overlayRoot != null
                ? overlay.overlayRoot
                : overlay.GetComponent<RectTransform>();

            if (overlayRoot != null)
                StretchToParent(overlayRoot);

            if (frameProvider != null && frameProvider.previewImage != null)
                overlay.SetVideoRect(frameProvider.previewImage.rectTransform);
        }
    }

    private static void StretchToParent(RectTransform rt)
    {
        // Make a UI element fill its parent without changing scale or rotation.
        if (rt == null) return;

        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
        rt.pivot = new Vector2(0.5f, 0.5f);
        rt.localScale = Vector3.one;
        rt.localRotation = Quaternion.identity;
    }

    private void HideNamedDebugObjects()
    {
        // Disable editor helper objects that would otherwise appear in the headset view.
        if (debugObjectsToHideOnHoloLens == null) return;

        for (int i = 0; i < debugObjectsToHideOnHoloLens.Length; i++)
        {
            string objectName = debugObjectsToHideOnHoloLens[i];
            if (string.IsNullOrWhiteSpace(objectName)) continue;

            GameObject go = GameObject.Find(objectName);
            if (go == null) continue;
            go.SetActive(false);
        }
    }

    private async void OnFrameReady(PVFrameProvider.FrameData fd)
    {
        // Send camera frames only after the server has acknowledged the session configuration.
        if (ws == null) return;
        if (ws.waitForHelloAckBeforeStreaming && !ws.HasHelloAck) return;

        _frameW = fd.width;
        _frameH = fd.height;
        _rot = fd.rotationDeg;
        _mir = fd.verticallyMirrored;

        if (overlay != null)
            overlay.SetSourceImageSize(fd.width, fd.height);

        if (depthProvider != null)
            depthProvider.SetSourceImageSize(fd.width, fd.height);

        if (_worldPlacer == null)
            _worldPlacer = FindObjectOfType<WorldAnchorPlacer>();

        if (_worldPlacer != null)
            _worldPlacer.SetFrameMapping(fd.width, fd.height, fd.rotationDeg, fd.verticallyMirrored);

        await ws.SendFrameJpegAsync(
            fd.jpegBytes,
            fd.width, fd.height,
            fd.rotationDeg, fd.verticallyMirrored,
            fd.fx, fd.fy, fd.cx, fd.cy,
            fd.cameraTransform,
            fd.cameraToWorld,
            fd.timestampSec,
            fd.imageFormat,
            fd.rowStride,
            fd.unprojectionGridCols,
            fd.unprojectionGridRows,
            fd.unprojectionGridXY
        );
    }

    private void Update()
    {
        // Clear stale 2D overlays when no fresh detection result has arrived recently.
        if (!clearOverlayWhenStale || overlay == null || _overlayClearedForStale)
            return;

        if (Time.time - _lastOverlayResultTime <= Mathf.Max(0.05f, overlayStaleSeconds))
            return;

        overlay.RenderDetections(EmptyDetections);
        _overlayClearedForStale = true;
    }

    private void OnDetections(HLWebSocketClient.DetectionResponse resp)
    {
        // Convert server detections into 2D UI outlines and optional Unity-side 3D placements.
        if (resp != null && resp.timestampSec > 0.0 && maxResultAgeSeconds > 0f)
        {
            double resultAge = Time.realtimeSinceStartupAsDouble - resp.timestampSec;
            if (resultAge > maxResultAgeSeconds)
            {
                if (overlay != null)
                    overlay.RenderDetections(EmptyDetections);
                _overlayClearedForStale = true;
                return;
            }
        }

        bool worldLockedMode = useWorldLockedOutlinesOnHoloLens && !_renderScreenSpaceOverlay;
        bool worldRendered = false;

        if (worldLockedMode)
        {
            if (_worldPlacer == null)
                _worldPlacer = FindObjectOfType<WorldAnchorPlacer>();

            if (_worldPlacer != null)
                worldRendered = _worldPlacer.RenderDetections(resp);
        }

        if (overlay == null) return;

        var list2D = new List<LiveOverlayRenderer.Detection>();
        _last3D.Clear();

        int resultW = (resp != null && resp.width > 0) ? resp.width : _frameW;
        int resultH = (resp != null && resp.height > 0) ? resp.height : _frameH;
        int resultRotation = (resp != null) ? resp.rotationDeg : _rot;
        bool resultMirrored = (resp != null) ? resp.verticallyMirrored : _mir;

        if (overlay != null && resultW > 0 && resultH > 0)
            overlay.SetSourceImageSize(resultW, resultH);

        if (resp != null && resp.objects != null)
        {
            for (int i = 0; i < resp.objects.Length; i++)
            {
                var o = resp.objects[i];
                if (o == null) continue;

                if (!TryGetOutlineNormXY(o, resultW, resultH, out float[] outline))
                    continue;

                if (applyRotationMirrorToOutlines)
                {
                    // Correct coordinates when the camera feed orientation differs from the server image.
                    int pairs = outline.Length / 2;
                    for (int p = 0; p < pairs; p++)
                    {
                        float u = outline[p * 2 + 0];
                        float v = outline[p * 2 + 1];
                        CorrectUV(ref u, ref v, resultRotation, resultMirrored);
                        outline[p * 2 + 0] = u;
                        outline[p * 2 + 1] = v;
                    }
                }

                int id = (o.trackId != 0) ? o.trackId : ((o.track_id != 0) ? o.track_id : i);

                string label = !string.IsNullOrEmpty(o.label) ? o.label :
                               !string.IsNullOrEmpty(o.lab) ? o.lab : "obj";

                float conf = (o.conf > 0f) ? o.conf : o.score;

                // Send the outline to the screen-space overlay renderer.
                list2D.Add(new LiveOverlayRenderer.Detection
                {
                    id = id,
                    label = label,
                    conf = conf,
                    outlineNormXY = outline
                });

                // Store optional spatial-mesh placement for server-side run summaries.
                var obj3d = new Object3D
                {
                    id = id,
                    label = label,
                    conf = conf
                };

                if (compute3DFromSpatialMesh && depthProvider != null)
                {
                    // Use the outline centroid as the raycast target for approximate 3D placement.
                    ComputeCentroidUV(outline, out float cu, out float cv);
                    obj3d.u = cu;
                    obj3d.v = cv;

                    float depthM = 0f;
                    Vector3 wpos = Vector3.zero;

                    bool ok;
                    if (depthProvider.videoRect != null)
                        ok = depthProvider.TryGetDepthAndWorldOnVideoRect(cu, cv, out depthM, out wpos);
                    else
                        ok = depthProvider.TryGetDepthAndWorld(cu, cv, out depthM, out wpos);

                    if (ok)
                    {
                        obj3d.hasDepth = true;
                        obj3d.depthMeters = depthM;

                        obj3d.hasWorld = true;
                        obj3d.world = wpos;
                    }
                }

                _last3D.Add(obj3d);
            }
        }

        
        // Prefer capture-pose world outlines, but never leave the headset blank if that path is unavailable.
        bool renderScreenSpace = _renderScreenSpaceOverlay || (worldLockedMode && !worldRendered);
        overlay.RenderDetections(renderScreenSpace ? list2D : EmptyDetections);
        _lastOverlayResultTime = Time.time;
        _overlayClearedForStale = list2D.Count == 0;

        if (sendSpatialPlacementFeedback && ws != null && resp != null)
            SendSpatialPlacementFeedback(resp);
    }

    
    private void SendSpatialPlacementFeedback(HLWebSocketClient.DetectionResponse resp)
    {
        // Send Unity-computed 3D points back so the server can save them with the run.
        if (_last3D.Count == 0) return;

        var feedback = new List<HLWebSocketClient.PlacementFeedback>();
        foreach (var obj in _last3D)
        {
            if (obj == null) continue;

            feedback.Add(new HLWebSocketClient.PlacementFeedback
            {
                id = obj.id,
                trackId = obj.id,
                label = obj.label,
                conf = obj.conf,

                hasDepth = obj.hasDepth,
                depthMeters = obj.depthMeters,

                hasWorld = obj.hasWorld,
                wx = obj.world.x,
                wy = obj.world.y,
                wz = obj.world.z,

                u = obj.u,
                v = obj.v,

                source = "unity_spatial_mesh",
                reason = obj.hasWorld ? "spatial_mesh_hit" : "no_spatial_mesh_hit"
            });
        }

        if (feedback.Count == 0) return;
        _ = ws.SendPlacementFeedbackAsync(resp.frameId, resp.timestampSec, feedback.ToArray());
    }

    private static void ComputeCentroidUV(float[] outlineNormXY, out float u, out float v)
    {
        // Average all outline points to get one representative UV for raycasting.
        u = 0f; v = 0f;
        if (outlineNormXY == null || outlineNormXY.Length < 6) return;

        int n = outlineNormXY.Length / 2;
        float su = 0f, sv = 0f;
        for (int i = 0; i < n; i++)
        {
            su += outlineNormXY[i * 2 + 0];
            sv += outlineNormXY[i * 2 + 1];
        }
        u = Mathf.Clamp01(su / n);
        v = Mathf.Clamp01(sv / n);
    }

    private static bool TryGetOutlineNormXY(HLWebSocketClient.Detection o, int w, int h, out float[] outline)
    {
        // Accept all outline formats the server has used and normalize them to flat UV pairs.
        outline = null;
        if (o == null) return false;

        if (o.outline_norm_xy_flat != null && o.outline_norm_xy_flat.Length >= 6)
        {
            outline = (float[])o.outline_norm_xy_flat.Clone();
            return true;
        }

        if (o.polygon_norm_xy_flat != null && o.polygon_norm_xy_flat.Length >= 6)
        {
            outline = (float[])o.polygon_norm_xy_flat.Clone();
            return true;
        }

        if (o.outline != null && o.outline.Length >= 6)
        {
            outline = (float[])o.outline.Clone();
            return true;
        }

        if (o.outline_norm_xy != null && o.outline_norm_xy.Length >= 3)
        {
            outline = new float[o.outline_norm_xy.Length * 2];
            for (int i = 0; i < o.outline_norm_xy.Length; i++)
            {
                outline[i * 2 + 0] = o.outline_norm_xy[i].x;
                outline[i * 2 + 1] = o.outline_norm_xy[i].y;
            }
            return true;
        }

        if (o.polygon_norm_xy != null && o.polygon_norm_xy.Length >= 3)
        {
            outline = new float[o.polygon_norm_xy.Length * 2];
            for (int i = 0; i < o.polygon_norm_xy.Length; i++)
            {
                outline[i * 2 + 0] = o.polygon_norm_xy[i].x;
                outline[i * 2 + 1] = o.polygon_norm_xy[i].y;
            }
            return true;
        }

        if (o.outline_px_xy_flat != null && o.outline_px_xy_flat.Length >= 6 && w > 0 && h > 0)
        {
            // Convert pixel coordinates to normalized coordinates using the latest frame size.
            outline = new float[o.outline_px_xy_flat.Length];
            for (int i = 0; i < o.outline_px_xy_flat.Length / 2; i++)
            {
                outline[i * 2 + 0] = o.outline_px_xy_flat[i * 2 + 0] / w;
                outline[i * 2 + 1] = o.outline_px_xy_flat[i * 2 + 1] / h;
            }
            return true;
        }

        if (o.polygon_px_xy_flat != null && o.polygon_px_xy_flat.Length >= 6 && w > 0 && h > 0)
        {
            outline = new float[o.polygon_px_xy_flat.Length];
            for (int i = 0; i < o.polygon_px_xy_flat.Length / 2; i++)
            {
                outline[i * 2 + 0] = o.polygon_px_xy_flat[i * 2 + 0] / w;
                outline[i * 2 + 1] = o.polygon_px_xy_flat[i * 2 + 1] / h;
            }
            return true;
        }

        if (o.outline_px_xy != null && o.outline_px_xy.Length >= 3 && w > 0 && h > 0)
        {
            outline = new float[o.outline_px_xy.Length * 2];
            for (int i = 0; i < o.outline_px_xy.Length; i++)
            {
                outline[i * 2 + 0] = o.outline_px_xy[i].x / w;
                outline[i * 2 + 1] = o.outline_px_xy[i].y / h;
            }
            return true;
        }

        if (o.polygon_px_xy != null && o.polygon_px_xy.Length >= 3 && w > 0 && h > 0)
        {
            outline = new float[o.polygon_px_xy.Length * 2];
            for (int i = 0; i < o.polygon_px_xy.Length; i++)
            {
                outline[i * 2 + 0] = o.polygon_px_xy[i].x / w;
                outline[i * 2 + 1] = o.polygon_px_xy[i].y / h;
            }
            return true;
        }

        return false;
    }

    private static void CorrectUV(ref float u, ref float v, int rotDeg, bool mirroredVertical)
    {
        // Rotate and mirror normalized coordinates to match the rendered camera preview.
        float u2 = u, v2 = v;
        int rot = ((rotDeg % 360) + 360) % 360;

        if (rot == 90) { float tu = u2; u2 = v2; v2 = 1f - tu; }
        else if (rot == 180) { u2 = 1f - u2; v2 = 1f - v2; }
        else if (rot == 270) { float tu = u2; u2 = 1f - v2; v2 = tu; }

        if (mirroredVertical) v2 = 1f - v2;

        u = Mathf.Clamp01(u2);
        v = Mathf.Clamp01(v2);
    }
}


