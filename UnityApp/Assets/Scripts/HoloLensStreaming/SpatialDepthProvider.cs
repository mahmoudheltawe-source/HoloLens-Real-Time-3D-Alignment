using UnityEngine;
using UnityEngine.UI;

/*
This file converts normalized detection coordinates into Unity spatial mesh hits.
It supports direct camera viewport raycasts and UI RawImage rect raycasts so detections
can be placed in the real world even when the preview image is scaled or letterboxed.
*/
public class SpatialDepthProvider : MonoBehaviour
{
    // Camera that casts rays into the spatial mesh, usually the HoloLens main camera.
    [Tooltip("Camera used to cast rays. Usually Main Camera on HoloLens.")]
    public Camera rayCamera;

    [Tooltip("Layer mask of the Spatial Mesh. MUST include your SpatialMesh layer.")]
    public LayerMask spatialLayerMask = ~0;

    [Tooltip("Max ray distance (meters).")]
    public float maxDistanceMeters = 10f;

    [Tooltip("If your normalized UV comes from OpenCV/server with origin TOP-LEFT, keep true.")]
    public bool inputUVIsTopLeft = true;

    [Header("Optional UI mapping (recommended if detections are drawn over a RawImage)")]
    [Tooltip("If set, rays are cast through this rect (RawImage.rectTransform) instead of full-screen viewport.")]
    public RectTransform videoRect;

    [Tooltip("Canvas render camera if Canvas is Screen Space - Camera. Leave null for Screen Space - Overlay.")]
    public Camera uiCamera;

    [Header("Coordinate Mapping")]
    [Tooltip("Use the centered fitted camera image area inside videoRect when the UI rect aspect is different.")]
    public bool fitSourceAspectInsideVideoRect = true;

    [Header("Debug")]
    public bool debug = false;
    [TextArea] public string lastReason = "";

    private int _sourceWidth;
    private int _sourceHeight;

    private void Awake()
    {
        // Spatial mesh raycasts may start inside the scanned mesh volume.
        Physics.queriesHitBackfaces = true;
    }

    /// <summary>
    /// Backward-compatible: casts using Camera viewport (0..1 across whole screen).
    /// Use TryGetDepthAndWorldOnVideoRect() if your detections come from a UI video preview.
    /// </summary>
    public bool TryGetDepthAndWorld(float u01, float v01, out float depthMeters, out Vector3 worldPos)
    {
        // Cast through the whole camera viewport when no UI video rect is involved.
        depthMeters = 0f;
        worldPos = default;
        lastReason = "";

        if (rayCamera == null) rayCamera = Camera.main;
        if (rayCamera == null)
        {
            lastReason = "rayCamera is null (no Camera.main)";
            if (debug) Debug.LogWarning("[SpatialDepthProvider] " + lastReason);
            return false;
        }

        float vViewport = inputUVIsTopLeft ? (1f - v01) : v01;

        // Convert normalized image coordinates into a world ray from the HoloLens camera.
        Ray ray = rayCamera.ViewportPointToRay(new Vector3(Mathf.Clamp01(u01), Mathf.Clamp01(vViewport), 0f));

        if (!Physics.Raycast(ray, out RaycastHit hit, maxDistanceMeters, spatialLayerMask, QueryTriggerInteraction.Ignore))
        {
            lastReason = $"Raycast MISS (viewport). mask={spatialLayerMask.value} maxDist={maxDistanceMeters:0.00} u={u01:0.000} v={v01:0.000}";
            if (debug) Debug.LogWarning("[SpatialDepthProvider] " + lastReason);
            return false;
        }

        depthMeters = hit.distance;
        worldPos = hit.point;

        if (debug)
            Debug.Log($"[SpatialDepthProvider] HIT (viewport) layer={hit.collider.gameObject.layer} dist={depthMeters:0.00} name={hit.collider.gameObject.name}");

        return true;
    }

    /// <summary>
    /// Correct method when your detections are overlaid on a RawImage.
    /// u01/v01 are normalized in the video image space.
    /// </summary>
    public bool TryGetDepthAndWorldOnVideoRect(float u01, float v01, out float depthMeters, out Vector3 worldPos)
    {
        // Cast through the displayed RawImage rect when the camera feed is letterboxed or scaled.
        depthMeters = 0f;
        worldPos = default;
        lastReason = "";

        if (rayCamera == null) rayCamera = Camera.main;
        if (rayCamera == null)
        {
            lastReason = "rayCamera is null (no Camera.main)";
            if (debug) Debug.LogWarning("[SpatialDepthProvider] " + lastReason);
            return false;
        }

        if (videoRect == null)
        {
            lastReason = "videoRect is null; assign RawImage.rectTransform or call SetVideoRect()";
            if (debug) Debug.LogWarning("[SpatialDepthProvider] " + lastReason);
            return false;
        }

        // Convert input from top-left origin into rect-normalized bottom-left origin.
        float u = Mathf.Clamp01(u01);
        float v = Mathf.Clamp01(inputUVIsTopLeft ? (1f - v01) : v01);

        // Compute the matching world point on the fitted image area before converting to screen space.
        Vector3[] corners = GetVideoContentWorldCorners();

        Vector3 pBottom = Vector3.Lerp(corners[0], corners[3], u);
        Vector3 pTop = Vector3.Lerp(corners[1], corners[2], u);
        Vector3 pWorld = Vector3.Lerp(pBottom, pTop, v);

        Vector2 screen = RectTransformUtility.WorldToScreenPoint(uiCamera, pWorld);

        Ray ray = rayCamera.ScreenPointToRay(screen);

        if (!Physics.Raycast(ray, out RaycastHit hit, maxDistanceMeters, spatialLayerMask, QueryTriggerInteraction.Ignore))
        {
            lastReason = $"Raycast MISS (videoRect). mask={spatialLayerMask.value} maxDist={maxDistanceMeters:0.00} u={u01:0.000} v={v01:0.000}";
            if (debug) Debug.LogWarning("[SpatialDepthProvider] " + lastReason);
            return false;
        }

        depthMeters = hit.distance;
        worldPos = hit.point;

        if (debug)
            Debug.Log($"[SpatialDepthProvider] HIT (videoRect) layer={hit.collider.gameObject.layer} dist={depthMeters:0.00} name={hit.collider.gameObject.name}");

        return true;
    }

    // Assign or replace the video rect used by UI-mapped raycasts.
    public void SetVideoRect(RectTransform rt) => videoRect = rt;

    public void SetSourceImageSize(int width, int height)
    {
        // The latest source size keeps depth rays aligned with the same fitted image used by overlays.
        if (width <= 0 || height <= 0) return;
        _sourceWidth = width;
        _sourceHeight = height;
    }

    private Vector3[] GetVideoContentWorldCorners()
    {
        // Return world corners for the actual displayed image, not only the full UI rect.
        Vector3[] corners = new Vector3[4];
        videoRect.GetWorldCorners(corners);

        if (!fitSourceAspectInsideVideoRect || _sourceWidth <= 0 || _sourceHeight <= 0)
            return corners;

        Vector3 bottom = corners[3] - corners[0];
        Vector3 left = corners[1] - corners[0];
        float rectW = bottom.magnitude;
        float rectH = left.magnitude;
        if (rectW <= 1e-4f || rectH <= 1e-4f)
            return corners;

        float sourceAspect = (float)_sourceWidth / Mathf.Max(1, _sourceHeight);
        float rectAspect = rectW / rectH;

        if (rectAspect > sourceAspect)
        {
            float fittedW = rectH * sourceAspect;
            float padWorld = (rectW - fittedW) * 0.5f;
            Vector3 pad = bottom.normalized * padWorld;
            corners[0] += pad;
            corners[1] += pad;
            corners[2] -= pad;
            corners[3] -= pad;
        }
        else if (rectAspect < sourceAspect)
        {
            float fittedH = rectW / sourceAspect;
            float padWorld = (rectH - fittedH) * 0.5f;
            Vector3 pad = left.normalized * padWorld;
            corners[0] += pad;
            corners[3] += pad;
            corners[1] -= pad;
            corners[2] -= pad;
        }

        return corners;
    }
}



