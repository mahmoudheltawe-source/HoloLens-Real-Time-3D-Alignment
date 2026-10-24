using System.Collections.Generic;
using TMPro;
using UnityEngine;

/*
This file places live detections in world space for the HoloLens view.
It listens to WebSocket results, chooses world positions from server points, server rays,
depth values, or camera-plane fallback, draws 3D outlines, creates labels, smooths motion,
and hides stale visuals when detections stop arriving.
*/
public class WorldAnchorPlacer : MonoBehaviour
{
    // This component turns server detections into world-space outlines and labels.
    [Header("References")]
    public HLWebSocketClient SocketClient;

    [Header("Prefab")]
    public GameObject MarkerPrefab;

    [Header("Placement Policy")]
    public bool PlaceAll = true;
    public bool RequireWorldOrRay = true;

    [Header("Depth meaning")]
    [Tooltip("If true: depthMeters is RANGE along the ray. If false: depthMeters is Z along camera forward.")]
    public bool DepthIsRange = true;

    [Header("Smoothing")]
    [Range(0, 30)] public int Smooth = 1;

    [Header("3D Outline")]
    public bool DrawOutline3D = true;
    public bool DrawImageOutlineWhenWorldOutlineMissing = true;
    public bool PreferCameraPlaneOutline = true;
    public bool ShowMarkers = false;
    public float OutlineWidth = 0.018f;
    public Color OutlineColor = Color.cyan;

    [Header("HoloLens Outline Calibration")]
    public bool RedrawCameraPlaneOutlineEveryFrame = true;
    public bool UseFixedOverlayDistance = true;
    public float FixedOverlayDistanceMeters = 2.0f;
    public Vector2 OutlineViewportScale = Vector2.one;
    public Vector2 OutlineViewportOffset = Vector2.zero;

    [Tooltip("Prefer server outline rays computed from the captured frame pose. This reduces shift when the head moves before the result returns.")]
    public bool PreferServerFrameOutlineRays = true;

    [Tooltip("Keep every contour point on the center detection's depth plane. This preserves the server mask size instead of mixing unrelated spatial-mesh surfaces.")]
    public bool ProjectOutlineOnSingleDepthPlane = true;

    [Tooltip("Use the center server ray against the spatial mesh to estimate object distance when no depth was sent.")]
    public bool UseCenterRaySpatialMeshPlacement = true;

    [Tooltip("Apply the latest frame rotation/mirror metadata before drawing camera-plane outlines.")]
    public bool ApplyFrameRotationMirrorToImageOutlines = true;

    [Tooltip("Fit source image UVs into the camera viewport when the frame aspect differs from the headset view.")]
    public bool FitImageAspectInsideCameraViewport = true;

    [Header("Spatial Mesh Outline Raycast")]
    public bool UseSpatialMeshOutlineRaycast = true;
    public LayerMask OutlineRaycastMask = ~0;
    public float OutlineRaycastMaxDistance = 8.0f;
    [Range(0f, 1f)] public float MinOutlineRaycastHitRatio = 0.35f;
    public bool FallbackToCameraPlaneWhenRaycastWeak = true;

    [Header("3D Labels")]
    public bool ShowWorldLabels = true;
    public float LabelOffsetMeters = 0.14f;
    public float LabelScale = 0.08f;
    public Color LabelColor = Color.white;

    [Header("Stale Clearing")]
    public bool HideStaleVisuals = true;
    public float StaleSeconds = 0.65f;
    [Tooltip("Hide a result when its source frame is already too old to align with moving objects.")]
    public float MaxResultAgeSeconds = 0.5f;

    [Header("Debug")]
    public bool LogPlacement = false;

    private readonly Dictionary<int, GameObject> _markers = new Dictionary<int, GameObject>();
    private readonly Dictionary<int, LineRenderer> _outlines = new Dictionary<int, LineRenderer>();
    private readonly Dictionary<int, TextMeshPro> _labels = new Dictionary<int, TextMeshPro>();
    private readonly Dictionary<int, float> _lastSeenTime = new Dictionary<int, float>();
    private readonly Dictionary<int, HLWebSocketClient.Detection> _lastDetections = new Dictionary<int, HLWebSocketClient.Detection>();
    private readonly Dictionary<int, Vector3> _lastTargetPositions = new Dictionary<int, Vector3>();
    private Material _lineMat;
    private int _outlineSourceWidth;
    private int _outlineSourceHeight;
    private int _outlineRotationDeg;
    private bool _outlineVerticallyMirrored;
    private long _lastHandledFrameId = -1;

    public long LastRenderedFrameId { get; private set; } = -1;
    public bool LastRenderHadVisibleContent { get; private set; }

    private void Awake()
    {
        // Subscribe first so a stripped optional shader cannot disable all world rendering.
        if (SocketClient != null)
            SocketClient.OnResult += OnWsResult;

        EnsureLineMaterial();
    }

    private void OnDestroy()
    {
        // Remove the WebSocket subscription before this object leaves the scene.
        if (SocketClient != null)
            SocketClient.OnResult -= OnWsResult;

        if (_lineMat != null)
            Destroy(_lineMat);
    }

    private void OnWsResult(HLWebSocketClient.ResultMessage msg)
    {
        // The raw result event remains supported for scenes that do not use StreamingBootstrap.
        if (msg == null) return;
        if (RejectResultIfTooOld(msg.timestampSec)) return;
        try
        {
            RenderDetections(msg.frameId, msg.width, msg.height, msg.rotationDeg, msg.verticallyMirrored, msg.objects);
        }
        catch (System.Exception e)
        {
            LastRenderHadVisibleContent = false;
            Debug.LogWarning("[WorldAnchorPlacer] World rendering failed; the screen overlay will be used: " + e.Message);
        }
    }

    public bool RenderDetections(HLWebSocketClient.DetectionResponse msg)
    {
        // StreamingBootstrap calls this proven detection path as a reliable HoloLens rendering fallback.
        if (msg == null) return false;
        if (RejectResultIfTooOld(msg.timestampSec)) return false;
        try
        {
            return RenderDetections(msg.frameId, msg.width, msg.height, msg.rotationDeg, msg.verticallyMirrored, msg.objects);
        }
        catch (System.Exception e)
        {
            LastRenderHadVisibleContent = false;
            Debug.LogWarning("[WorldAnchorPlacer] World rendering failed; the screen overlay will be used: " + e.Message);
            return false;
        }
    }

    private bool RejectResultIfTooOld(double timestampSec)
    {
        // Capture timestamps and Unity realtime share the same clock mapping on HoloLens.
        if (timestampSec <= 0.0 || MaxResultAgeSeconds <= 0f)
            return false;

        double ageSeconds = Time.realtimeSinceStartupAsDouble - timestampSec;
        if (ageSeconds <= MaxResultAgeSeconds)
            return false;

        foreach (var marker in _markers.Values)
            if (marker != null) marker.SetActive(false);
        foreach (var outline in _outlines.Values)
            if (outline != null) outline.gameObject.SetActive(false);
        foreach (var label in _labels.Values)
            if (label != null) label.gameObject.SetActive(false);

        _lastSeenTime.Clear();
        _lastDetections.Clear();
        _lastTargetPositions.Clear();
        LastRenderHadVisibleContent = false;
        return true;
    }

    private bool RenderDetections(
        long frameId,
        int width,
        int height,
        int rotationDeg,
        bool verticallyMirrored,
        HLWebSocketClient.Detection[] objects)
    {
        // Avoid drawing the same server result twice when both result event paths are active.
        if (frameId > 0 && frameId == _lastHandledFrameId)
            return LastRenderHadVisibleContent;

        _lastHandledFrameId = frameId;
        LastRenderedFrameId = frameId;
        LastRenderHadVisibleContent = false;

        if (objects == null) return false;

        if (width > 0 && height > 0)
            SetFrameMapping(width, height, rotationDeg, verticallyMirrored);

        int placed = 0;

        for (int i = 0; i < objects.Length; i++)
        {
            var det = objects[i];
            if (det == null) continue;

            int id = (det.trackId != 0) ? det.trackId : (det.track_id != 0 ? det.track_id : (i + 1));

            bool hasWorld = det.hasWorld || det.has_world;
            bool hasRay = det.TryGetWorldRay(out _, out var dirTest) && dirTest.sqrMagnitude > 1e-8f;

            if (RequireWorldOrRay && !hasWorld && !hasRay)
            {
                // Hide stale visuals when the server cannot provide enough placement data.
                HideVisuals(id);
                continue;
            }

            _lastSeenTime[id] = Time.time;

            Vector3 targetPos;

            if (hasWorld)
            {
                // Use the exact world point when the server computed one.
                targetPos = new Vector3(det.wx, det.wy, det.wz);
            }
            else
            {
                // Use the world ray and estimated depth when only ray data is available.
                det.TryGetWorldRay(out Vector3 origin, out Vector3 dir);
                if (dir.sqrMagnitude < 1e-9f) dir = Vector3.forward;
                dir.Normalize();

                float depth = GetDepth(det);
                float dist = (depth > 0f) ? Mathf.Max(0.2f, depth) : 2.0f;

                if (!DepthIsRange && depth > 0f)
                {
                    // Depth is Z along camera forward, so convert it to range along the ray.
                    Vector3 camFwd = (Camera.main != null) ? Camera.main.transform.forward : Vector3.forward;
                    float denom = Mathf.Max(1e-3f, Vector3.Dot(dir, camFwd.normalized));
                    dist = depth / denom;
                    dist = Mathf.Clamp(dist, 0.2f, 20f);
                }

                targetPos = origin + dir * dist;

                if (UseCenterRaySpatialMeshPlacement && depth <= 0f && UseSpatialMeshOutlineRaycast)
                {
                    // A spatial mesh hit gives a better object distance than the fixed fallback plane.
                    Ray centerRay = new Ray(origin, dir);
                    if (Physics.Raycast(centerRay, out RaycastHit hit, Mathf.Max(0.25f, OutlineRaycastMaxDistance), OutlineRaycastMask, QueryTriggerInteraction.Ignore))
                        targetPos = hit.point;
                }
            }

            var marker = GetOrCreateMarker(id);
            marker.SetActive(ShowMarkers);
            marker.transform.position = SmoothPos(marker.transform.position, targetPos);

            if (LogPlacement)
                Debug.Log($"[WorldAnchorPlacer] id={id} world={hasWorld} pos={marker.transform.position}");

            bool drewOutline = false;
            if (DrawOutline3D)
            {
                // Store the latest detection so camera-plane outlines can be redrawn as the head moves.
                _lastDetections[id] = det;
                _lastTargetPositions[id] = targetPos;

                if (PreferCameraPlaneOutline && DrawImageOutlineWhenWorldOutlineMissing)
                    drewOutline = TryDrawImageOutlineAtPlacement(id, det, targetPos);

                if (!drewOutline)
                    drewOutline = TryDrawWorldOutline(id, det);

                if (!drewOutline && DrawImageOutlineWhenWorldOutlineMissing)
                    drewOutline = TryDrawImageOutlineAtPlacement(id, det, targetPos);

                if (!drewOutline)
                    SetOutlineActive(id, false);
            }
            else
            {
                SetOutlineActive(id, false);
            }

            UpdateWorldLabel(id, det, targetPos);

            bool targetVisible = IsWorldPointVisible(targetPos);
            bool outlineVisible = drewOutline && IsOutlineVisible(id);
            if (outlineVisible || (ShowWorldLabels && targetVisible))
                LastRenderHadVisibleContent = true;

            placed++;
            if (!PlaceAll) break;
        }

        return LastRenderHadVisibleContent;
    }

    private void EnsureLineMaterial()
    {
        // Try shaders commonly retained by URP and UWP builds, then allow LineRenderer's fallback material.
        if (_lineMat != null) return;

        string[] shaderNames =
        {
            "Universal Render Pipeline/Unlit",
            "Sprites/Default",
            "Unlit/Color",
            "Hidden/Internal-Colored"
        };

        Shader shader = null;
        for (int i = 0; i < shaderNames.Length && shader == null; i++)
            shader = Shader.Find(shaderNames[i]);

        if (shader != null)
            _lineMat = new Material(shader) { name = "RuntimeDetectionOutline" };
        else
            Debug.LogWarning("[WorldAnchorPlacer] No unlit line shader was available; using the LineRenderer default material.");
    }

    public void SetFrameMapping(int width, int height, int rotationDeg, bool verticallyMirrored)
    {
        // Store the metadata for the latest camera frame so image outlines match the displayed frame.
        if (width > 0 && height > 0)
        {
            _outlineSourceWidth = width;
            _outlineSourceHeight = height;
        }

        _outlineRotationDeg = rotationDeg;
        _outlineVerticallyMirrored = verticallyMirrored;
    }

    private void LateUpdate()
    {
        // Keep labels facing the user's head and clear visuals that have not updated recently.
        foreach (var kv in _labels)
        {
            if (kv.Value == null || !kv.Value.gameObject.activeSelf) continue;
            FaceCamera(kv.Value.transform);
        }

        if (RedrawCameraPlaneOutlineEveryFrame && DrawOutline3D && PreferCameraPlaneOutline)
            RefreshCameraPlaneOutlines();

        HideStaleVisualsIfNeeded();
    }

    private void RefreshCameraPlaneOutlines()
    {
        // Reproject image-space outlines every frame so they stay aligned to the current camera pose.
        var ids = new List<int>(_lastDetections.Keys);
        for (int i = 0; i < ids.Count; i++)
        {
            int id = ids[i];

            if (HideStaleVisuals && _lastSeenTime.TryGetValue(id, out float lastSeen))
            {
                if (Time.time - lastSeen > Mathf.Max(0.05f, StaleSeconds))
                    continue;
            }

            if (!_lastTargetPositions.TryGetValue(id, out Vector3 targetPos))
                continue;

            HLWebSocketClient.Detection det = _lastDetections[id];
            if (PreferServerFrameOutlineRays &&
                det != null &&
                det.outline_ray_dir_xyz_flat != null &&
                det.outline_ray_dir_xyz_flat.Length >= 9)
            {
                // Capture-pose rays already produced a world-locked line; rebuilding it every render frame is wasteful.
                continue;
            }

            TryDrawImageOutlineAtPlacement(id, det, targetPos);
        }
    }

    private float GetDepth(HLWebSocketClient.Detection d)
    {
        // Read whichever depth alias the server populated.
        if (d == null) return 0f;

        if (d.hasDepth || d.has_depth)
        {
            if (d.depthMeters > 0f) return d.depthMeters;
            if (d.depth_meters > 0f) return d.depth_meters;
        }
        return 0f;
    }

    private GameObject GetOrCreateMarker(int id)
    {
        // Markers are optional debug anchors for each tracked detection.
        if (_markers.TryGetValue(id, out var go) && go != null)
            return go;

        if (MarkerPrefab != null)
            go = Instantiate(MarkerPrefab, Vector3.zero, Quaternion.identity);
        else
        {
            go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            go.transform.localScale = Vector3.one * 0.05f;
        }

        go.name = "Marker_" + id;
        _markers[id] = go;
        return go;
    }

    private Vector3 SmoothPos(Vector3 cur, Vector3 target)
    {
        // Smooth controls how much the marker position lags behind new detections.
        if (Smooth <= 0) return target;
        float t = 1f / (Smooth + 1f);
        return Vector3.Lerp(cur, target, t);
    }

    private bool TryDrawWorldOutline(int id, HLWebSocketClient.Detection det)
    {
        // Draw a server-provided world-space outline when one is present.
        if (det == null) return false;

        Vector3[] pts = null;

        if (det.outline_world_xyz_flat != null && det.outline_world_xyz_flat.Length >= 9)
        {
            int n = det.outline_world_xyz_flat.Length / 3;
            pts = new Vector3[n + 1];
            for (int i = 0; i < n; i++)
            {
                pts[i] = new Vector3(
                    det.outline_world_xyz_flat[i * 3 + 0],
                    det.outline_world_xyz_flat[i * 3 + 1],
                    det.outline_world_xyz_flat[i * 3 + 2]
                );
            }
            pts[n] = pts[0];
        }
        else if (det.outline_world_xyz != null && det.outline_world_xyz.Length >= 3)
        {
            int n = det.outline_world_xyz.Length;
            pts = new Vector3[n + 1];
            for (int i = 0; i < n; i++)
            {
                pts[i] = new Vector3(det.outline_world_xyz[i].x, det.outline_world_xyz[i].y, det.outline_world_xyz[i].z);
            }
            pts[n] = pts[0];
        }

        if (pts == null) return false;

        LineRenderer lr = GetOrCreateOutline(id);
        lr.gameObject.SetActive(true);

        lr.positionCount = pts.Length;
        lr.SetPositions(pts);
        return true;
    }

    private bool TryDrawImageOutlineAtPlacement(int id, HLWebSocketClient.Detection det, Vector3 targetPos)
    {
        // Convert normalized image outline points into world-space points in front of the camera.
        if (det == null) return false;

        if (PreferServerFrameOutlineRays && TryDrawOutlineFromFrameRays(id, det, targetPos))
            return true;

        if (Camera.main == null) return false;
        if (!TryGetImageOutlineNorm(det, out float[] outlineNormXY)) return false;

        int n = outlineNormXY.Length / 2;
        Vector2[] viewportPts = new Vector2[n];

        Camera cam = Camera.main;
        Vector3 planeNormal = cam.transform.forward;
        if (planeNormal.sqrMagnitude < 1e-6f) planeNormal = Vector3.forward;
        planeNormal.Normalize();

        float fallbackDistance = UseFixedOverlayDistance
            ? Mathf.Max(0.25f, FixedOverlayDistanceMeters)
            : Mathf.Clamp(Vector3.Distance(cam.transform.position, targetPos), 0.25f, 8.0f);

        Vector3 planePoint = UseFixedOverlayDistance
            ? cam.transform.position + planeNormal * fallbackDistance
            : targetPos;

        Plane objectPlane = new Plane(planeNormal, planePoint);

        for (int i = 0; i < n; i++)
        {
            // Server outlines use top-left image coordinates, while Unity viewport Y points upward.
            float u = Mathf.Clamp01(outlineNormXY[i * 2 + 0]);
            float v = Mathf.Clamp01(outlineNormXY[i * 2 + 1]);

            if (ApplyFrameRotationMirrorToImageOutlines)
                CorrectUV(ref u, ref v, _outlineRotationDeg, _outlineVerticallyMirrored);

            ApplyCameraViewportAspectFit(ref u, ref v, cam);
            viewportPts[i] = CalibrateViewportPoint(u, 1f - v);
        }

        Vector3[] pts = null;
        bool usedSpatialMesh = false;
        if (UseSpatialMeshOutlineRaycast)
            usedSpatialMesh = TryBuildSpatialMeshOutline(cam, viewportPts, objectPlane, fallbackDistance, out pts);

        if (!usedSpatialMesh || pts == null)
        {
            // If the spatial mesh has weak coverage, draw on a camera-facing fallback plane.
            if (!FallbackToCameraPlaneWhenRaycastWeak)
                return false;

            pts = BuildCameraPlaneOutline(cam, viewportPts, objectPlane, fallbackDistance);
        }

        if (pts == null || pts.Length <= n)
            return false;

        pts[n] = pts[0];

        LineRenderer lr = GetOrCreateOutline(id);
        lr.gameObject.SetActive(true);
        lr.startColor = OutlineColor;
        lr.endColor = OutlineColor;
        lr.positionCount = pts.Length;
        lr.SetPositions(pts);
        return true;
    }

    private bool TryDrawOutlineFromFrameRays(int id, HLWebSocketClient.Detection det, Vector3 targetPos)
    {
        // Draw outline points from rays that were computed using the captured frame pose, not the current head pose.
        if (det == null || det.outline_ray_dir_xyz_flat == null || det.outline_ray_dir_xyz_flat.Length < 9)
            return false;

        Vector3 origin;
        if (det.outline_ray_origin_xyz != null && det.outline_ray_origin_xyz.Length >= 3)
            origin = new Vector3(det.outline_ray_origin_xyz[0], det.outline_ray_origin_xyz[1], det.outline_ray_origin_xyz[2]);
        else if (!det.TryGetWorldRay(out origin, out _))
            return false;

        Vector3 centerDir;
        if (!det.TryGetWorldRay(out _, out centerDir) || centerDir.sqrMagnitude < 1e-8f)
            centerDir = (targetPos - origin);

        if (centerDir.sqrMagnitude < 1e-8f)
            centerDir = Vector3.forward;
        centerDir.Normalize();

        float fallbackDistance = UseFixedOverlayDistance
            ? Mathf.Max(0.25f, FixedOverlayDistanceMeters)
            : Mathf.Clamp(Vector3.Distance(origin, targetPos), 0.25f, 8.0f);

        Vector3 planePoint = IsFinite(targetPos) && Vector3.Distance(origin, targetPos) > 0.05f
            ? targetPos
            : origin + centerDir * fallbackDistance;
        Plane fallbackPlane = new Plane(centerDir, planePoint);

        int n = det.outline_ray_dir_xyz_flat.Length / 3;
        Vector3[] pts = new Vector3[n + 1];
        int hitCount = 0;

        for (int i = 0; i < n; i++)
        {
            Vector3 dir = new Vector3(
                det.outline_ray_dir_xyz_flat[i * 3 + 0],
                det.outline_ray_dir_xyz_flat[i * 3 + 1],
                det.outline_ray_dir_xyz_flat[i * 3 + 2]
            );

            if (dir.sqrMagnitude < 1e-8f)
                dir = centerDir;
            dir.Normalize();

            Ray ray = new Ray(origin, dir);
            if (!ProjectOutlineOnSingleDepthPlane && UseSpatialMeshOutlineRaycast &&
                Physics.Raycast(ray, out RaycastHit hit, Mathf.Max(0.25f, OutlineRaycastMaxDistance), OutlineRaycastMask, QueryTriggerInteraction.Ignore))
            {
                pts[i] = hit.point;
                hitCount++;
            }
            else if (fallbackPlane.Raycast(ray, out float enter) && enter > 0.05f && enter < 20f)
            {
                pts[i] = ray.GetPoint(enter);
            }
            else
            {
                pts[i] = origin + dir * fallbackDistance;
            }
        }

        float hitRatio = hitCount / Mathf.Max(1f, n);
        if (!ProjectOutlineOnSingleDepthPlane && UseSpatialMeshOutlineRaycast &&
            hitRatio < Mathf.Clamp01(MinOutlineRaycastHitRatio) && !FallbackToCameraPlaneWhenRaycastWeak)
            return false;

        pts[n] = pts[0];

        LineRenderer lr = GetOrCreateOutline(id);
        lr.gameObject.SetActive(true);
        lr.startColor = OutlineColor;
        lr.endColor = OutlineColor;
        lr.positionCount = pts.Length;
        lr.SetPositions(pts);
        return true;
    }

    private static bool IsFinite(Vector3 value)
    {
        return !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
               !float.IsNaN(value.y) && !float.IsInfinity(value.y) &&
               !float.IsNaN(value.z) && !float.IsInfinity(value.z);
    }

    private bool TryGetImageOutlineNorm(HLWebSocketClient.Detection det, out float[] outline)
    {
        // Accept normalized outlines first, then convert pixel outlines using the latest frame size.
        outline = null;
        if (det == null) return false;

        if (det.outline_norm_xy_flat != null && det.outline_norm_xy_flat.Length >= 6)
        {
            outline = (float[])det.outline_norm_xy_flat.Clone();
            return true;
        }

        if (det.polygon_norm_xy_flat != null && det.polygon_norm_xy_flat.Length >= 6)
        {
            outline = (float[])det.polygon_norm_xy_flat.Clone();
            return true;
        }

        if (det.outline != null && det.outline.Length >= 6)
        {
            outline = (float[])det.outline.Clone();
            return true;
        }

        if (det.outline_norm_xy != null && det.outline_norm_xy.Length >= 3)
        {
            outline = new float[det.outline_norm_xy.Length * 2];
            for (int i = 0; i < det.outline_norm_xy.Length; i++)
            {
                outline[i * 2 + 0] = det.outline_norm_xy[i].x;
                outline[i * 2 + 1] = det.outline_norm_xy[i].y;
            }
            return true;
        }

        if (det.polygon_norm_xy != null && det.polygon_norm_xy.Length >= 3)
        {
            outline = new float[det.polygon_norm_xy.Length * 2];
            for (int i = 0; i < det.polygon_norm_xy.Length; i++)
            {
                outline[i * 2 + 0] = det.polygon_norm_xy[i].x;
                outline[i * 2 + 1] = det.polygon_norm_xy[i].y;
            }
            return true;
        }

        if (det.outline_px_xy_flat != null && det.outline_px_xy_flat.Length >= 6)
            return TryNormalizeFlatPixels(det.outline_px_xy_flat, out outline);

        if (det.polygon_px_xy_flat != null && det.polygon_px_xy_flat.Length >= 6)
            return TryNormalizeFlatPixels(det.polygon_px_xy_flat, out outline);

        if (det.outline_px_xy != null && det.outline_px_xy.Length >= 3)
            return TryNormalizePixelArray(det.outline_px_xy, out outline);

        if (det.polygon_px_xy != null && det.polygon_px_xy.Length >= 3)
            return TryNormalizePixelArray(det.polygon_px_xy, out outline);

        return false;
    }

    private bool TryNormalizeFlatPixels(float[] pixels, out float[] outline)
    {
        // Pixel outlines must be divided by the frame size that produced the server result.
        outline = null;
        if (pixels == null || pixels.Length < 6 || _outlineSourceWidth <= 0 || _outlineSourceHeight <= 0)
            return false;

        outline = new float[pixels.Length];
        for (int i = 0; i < pixels.Length / 2; i++)
        {
            outline[i * 2 + 0] = pixels[i * 2 + 0] / _outlineSourceWidth;
            outline[i * 2 + 1] = pixels[i * 2 + 1] / _outlineSourceHeight;
        }
        return true;
    }

    private bool TryNormalizePixelArray(HLWebSocketClient.XY[] pixels, out float[] outline)
    {
        // Object-shaped pixel outlines are normalized with the same frame dimensions.
        outline = null;
        if (pixels == null || pixels.Length < 3 || _outlineSourceWidth <= 0 || _outlineSourceHeight <= 0)
            return false;

        outline = new float[pixels.Length * 2];
        for (int i = 0; i < pixels.Length; i++)
        {
            outline[i * 2 + 0] = pixels[i].x / _outlineSourceWidth;
            outline[i * 2 + 1] = pixels[i].y / _outlineSourceHeight;
        }
        return true;
    }

    private void ApplyCameraViewportAspectFit(ref float u, ref float v, Camera cam)
    {
        // Map source-image UVs into a centered camera viewport area when aspect ratios differ.
        if (!FitImageAspectInsideCameraViewport || cam == null || _outlineSourceWidth <= 0 || _outlineSourceHeight <= 0)
            return;

        float sourceAspect = (float)_outlineSourceWidth / Mathf.Max(1, _outlineSourceHeight);
        float viewportAspect = Mathf.Max(0.01f, cam.aspect);

        if (viewportAspect > sourceAspect)
        {
            float contentWidth = Mathf.Clamp01(sourceAspect / viewportAspect);
            float pad = (1f - contentWidth) * 0.5f;
            u = pad + u * contentWidth;
        }
        else if (viewportAspect < sourceAspect)
        {
            float contentHeight = Mathf.Clamp01(viewportAspect / sourceAspect);
            float pad = (1f - contentHeight) * 0.5f;
            v = pad + v * contentHeight;
        }
    }

    private static void CorrectUV(ref float u, ref float v, int rotDeg, bool mirroredVertical)
    {
        // Rotate and mirror normalized coordinates to match the camera frame orientation.
        float u2 = u;
        float v2 = v;
        int rot = ((rotDeg % 360) + 360) % 360;

        if (rot == 90) { float tu = u2; u2 = v2; v2 = 1f - tu; }
        else if (rot == 180) { u2 = 1f - u2; v2 = 1f - v2; }
        else if (rot == 270) { float tu = u2; u2 = 1f - v2; v2 = tu; }

        if (mirroredVertical) v2 = 1f - v2;

        u = Mathf.Clamp01(u2);
        v = Mathf.Clamp01(v2);
    }

    private bool TryBuildSpatialMeshOutline(
        Camera cam,
        Vector2[] viewportPts,
        Plane fallbackPlane,
        float fallbackDistance,
        out Vector3[] pts)
    {
        // Raycast each outline point into the spatial mesh for better physical placement.
        int n = viewportPts != null ? viewportPts.Length : 0;
        pts = new Vector3[n + 1];
        if (cam == null || n < 3) return false;

        int hitCount = 0;
        for (int i = 0; i < n; i++)
        {
            Ray ray = cam.ViewportPointToRay(new Vector3(viewportPts[i].x, viewportPts[i].y, 0f));
            if (Physics.Raycast(ray, out RaycastHit hit, Mathf.Max(0.25f, OutlineRaycastMaxDistance), OutlineRaycastMask, QueryTriggerInteraction.Ignore))
            {
                // A mesh hit anchors the outline point to scanned real-world geometry.
                pts[i] = hit.point;
                hitCount++;
            }
            else if (fallbackPlane.Raycast(ray, out float enter) && enter > 0.05f && enter < 20f)
            {
                pts[i] = ray.GetPoint(enter);
            }
            else
            {
                pts[i] = ray.origin + ray.direction.normalized * fallbackDistance;
            }
        }

        float hitRatio = hitCount / Mathf.Max(1f, n);
        return hitRatio >= Mathf.Clamp01(MinOutlineRaycastHitRatio);
    }

    private Vector3[] BuildCameraPlaneOutline(Camera cam, Vector2[] viewportPts, Plane objectPlane, float fallbackDistance)
    {
        // Build a stable outline on a plane when spatial mesh hits are not reliable.
        int n = viewportPts != null ? viewportPts.Length : 0;
        Vector3[] pts = new Vector3[n + 1];
        if (cam == null) return pts;

        for (int i = 0; i < n; i++)
        {
            Ray ray = cam.ViewportPointToRay(new Vector3(viewportPts[i].x, viewportPts[i].y, 0f));
            if (objectPlane.Raycast(ray, out float enter) && enter > 0.05f && enter < 20f)
                pts[i] = ray.GetPoint(enter);
            else
                pts[i] = ray.origin + ray.direction.normalized * fallbackDistance;
        }

        return pts;
    }

    private Vector2 CalibrateViewportPoint(float u, float v)
    {
        // Scale and offset viewport points for manual alignment calibration.
        Vector2 centered = new Vector2(u - 0.5f, v - 0.5f);
        Vector2 scaled = new Vector2(
            centered.x * Mathf.Max(0.1f, OutlineViewportScale.x),
            centered.y * Mathf.Max(0.1f, OutlineViewportScale.y)
        );

        return new Vector2(
            0.5f + scaled.x + OutlineViewportOffset.x,
            0.5f + scaled.y + OutlineViewportOffset.y
        );
    }

    private LineRenderer GetOrCreateOutline(int id)
    {
        // Reuse one LineRenderer per track id instead of creating objects every frame.
        if (_outlines.TryGetValue(id, out var lr) && lr != null)
            return lr;

        var go = new GameObject("Outline3D_" + id);
        lr = go.AddComponent<LineRenderer>();
        EnsureLineMaterial();
        if (_lineMat != null)
            lr.sharedMaterial = _lineMat;
        lr.useWorldSpace = true;
        lr.startWidth = OutlineWidth;
        lr.endWidth = OutlineWidth;
        lr.startColor = OutlineColor;
        lr.endColor = OutlineColor;
        lr.numCapVertices = 2;
        lr.numCornerVertices = 2;
        _outlines[id] = lr;
        return lr;
    }

    private bool IsOutlineVisible(int id)
    {
        // Confirm at least one contour point is in the current headset view before suppressing the 2D fallback.
        if (!_outlines.TryGetValue(id, out var lr) || lr == null || !lr.gameObject.activeInHierarchy)
            return false;

        Camera cam = Camera.main;
        if (cam == null) return true;

        int count = lr.positionCount;
        if (count < 2) return false;

        Vector3[] points = new Vector3[count];
        lr.GetPositions(points);
        for (int i = 0; i < count; i++)
        {
            Vector3 viewport = cam.WorldToViewportPoint(points[i]);
            if (viewport.z > cam.nearClipPlane &&
                viewport.x >= -0.05f && viewport.x <= 1.05f &&
                viewport.y >= -0.05f && viewport.y <= 1.05f)
                return true;
        }

        return false;
    }

    private static bool IsWorldPointVisible(Vector3 worldPoint)
    {
        // Labels count as visible only when their anchor is in front of the headset camera.
        Camera cam = Camera.main;
        if (cam == null) return true;

        Vector3 viewport = cam.WorldToViewportPoint(worldPoint);
        return viewport.z > cam.nearClipPlane &&
               viewport.x >= -0.05f && viewport.x <= 1.05f &&
               viewport.y >= -0.05f && viewport.y <= 1.05f;
    }

    private void SetOutlineActive(int id, bool active)
    {
        // Toggle an outline without destroying it so it can be reused on later frames.
        if (_outlines.TryGetValue(id, out var lr) && lr != null)
            lr.gameObject.SetActive(active);
    }

    private void HideStaleVisualsIfNeeded()
    {
        // Remove visuals that have not been refreshed within the stale timeout.
        if (!HideStaleVisuals) return;

        float maxAge = Mathf.Max(0.05f, StaleSeconds);
        float now = Time.time;
        var ids = new List<int>(_lastSeenTime.Keys);

        for (int i = 0; i < ids.Count; i++)
        {
            int id = ids[i];
            if (now - _lastSeenTime[id] <= maxAge) continue;
            HideVisuals(id);
        }
    }

    private void HideVisuals(int id)
    {
        // Hide every visual object associated with one tracked id.
        if (_markers.TryGetValue(id, out var marker) && marker != null)
            marker.SetActive(false);

        SetOutlineActive(id, false);
        _lastDetections.Remove(id);
        _lastTargetPositions.Remove(id);

        if (_labels.TryGetValue(id, out var label) && label != null)
            label.gameObject.SetActive(false);
    }

    private void UpdateWorldLabel(int id, HLWebSocketClient.Detection det, Vector3 targetPos)
    {
        // Position a floating label just above the detection placement.
        if (!ShowWorldLabels)
        {
            if (_labels.TryGetValue(id, out var existing) && existing != null)
                existing.gameObject.SetActive(false);
            return;
        }

        TextMeshPro label = GetOrCreateLabel(id);
        label.gameObject.SetActive(true);

        string name = det.GetLabelSafe();
        float conf = (det.conf > 0f) ? det.conf : det.score;
        label.text = conf > 0f ? $"{name} {conf:0.00}" : name;
        label.color = LabelColor;
        label.transform.position = targetPos + Vector3.up * Mathf.Max(0f, LabelOffsetMeters);
        label.transform.localScale = Vector3.one * Mathf.Max(0.001f, LabelScale);
        FaceCamera(label.transform);
    }

    private TextMeshPro GetOrCreateLabel(int id)
    {
        // Reuse one TextMeshPro object per track id for stable label rendering.
        if (_labels.TryGetValue(id, out var label) && label != null)
            return label;

        var go = new GameObject("Label3D_" + id);
        label = go.AddComponent<TextMeshPro>();
        label.alignment = TextAlignmentOptions.Center;
        label.enableWordWrapping = false;
        label.fontSize = 4.0f;
        label.fontStyle = FontStyles.Bold;
        label.color = LabelColor;
        label.text = "";
        _labels[id] = label;
        return label;
    }

    private void FaceCamera(Transform t)
    {
        // Rotate text so it is readable from the current headset camera.
        Camera cam = Camera.main;
        if (cam == null || t == null) return;

        Vector3 toLabel = t.position - cam.transform.position;
        if (toLabel.sqrMagnitude < 1e-6f) return;
        t.rotation = Quaternion.LookRotation(toLabel.normalized, Vector3.up);
    }
}
