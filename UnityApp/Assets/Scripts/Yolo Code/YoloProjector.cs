using System.Collections.Generic;
using UnityEngine;

/*
This file projects 2D YOLO detections into Unity world space.
It can spawn simple detection markers at bounding-box centers, raycast segmentation outlines
onto the spatial mesh, estimate a pose from the outline points, align a 3D model prefab,
and draw a 3D outline with a LineRenderer.
*/
public class YoloProjector : MonoBehaviour
{
    [Header("Existing")]
    // Spawner used for simple marker prefabs at detected object centers.
    [SerializeField] private BoundingBoxSpawner spawner;

    // Layer mask that should include the spatial mesh colliders.
    [SerializeField] private LayerMask worldMask;

    // Maximum distance for raycasts from the captured camera into the world.
    [SerializeField] private float maxDistance = 15f;

    // Radius used when projecting bounding-box centers with a SphereCast.
    [SerializeField] private float sphereRadius = 0.03f;

    [Header("3D alignment (model pose)")]
    [Tooltip("Prefab of the device model (FBX/GLB) to align to the detected object.")]
    // Optional 3D model that is aligned to the best segmented detection.
    [SerializeField] private GameObject alignedModelPrefab;

    [Tooltip("Optional: applied after pose estimation (meters). Use this if your prefab pivot isn't at the object center.")]
    // Local offset applied after pose estimation to compensate for prefab pivot differences.
    [SerializeField] private Vector3 modelLocalOffset = Vector3.zero;

    [Tooltip("Optional: applied after pose estimation (degrees). Use this to fix axis differences between your model and the estimated pose.")]
    // Rotation correction applied after pose estimation to match the model's local axes.
    [SerializeField] private Vector3 modelEulerOffset = Vector3.zero;

    [Tooltip("Draw a 3D contour on the mesh using LineRenderer")]
    // When true, draw the raycasted segmentation outline in world space.
    [SerializeField] private bool draw3DOutline = true;

    [Tooltip("Max number of outline points to raycast per detection (downsample for performance)")]
    // Limit outline raycasts so large masks do not become too expensive.
    [SerializeField] private int maxOutlinePointsPerDetection = 80;

    // Width of the world-space LineRenderer outline.
    [SerializeField] private float outlineWidth = 0.004f;

    // Runtime instance of the aligned model.
    private GameObject _modelInstance;

    // Runtime line renderer used for the projected 3D outline.
    private LineRenderer _outlineLR;

    [System.Serializable]
    // Camera matrices captured at the same time as the RGB image sent to YOLO.
    public struct CaptureContext
    {
        // Captured image width and height in pixels.
        public int width, height;

        // Matrix that transforms from camera space to Unity world space.
        public Matrix4x4 cameraToWorld;

        // Projection matrix used to reconstruct rays from normalized image coordinates.
        public Matrix4x4 projection;
    }

    // Project all detections from one server response into the scene.
    public void ProjectAll(YoloResponse resp, CaptureContext ctx)
    {
        // Nothing can be projected if the response has no detections.
        if (resp == null || resp.detections == null || resp.detections.Length == 0)
            return;

        // Project each bounding-box center and spawn a simple marker when it hits the mesh.
        foreach (var d in resp.detections)
        {
            if (d.bbox_norm_xywh == null) continue;
            Ray ray = RayFromImageUV(d.bbox_norm_xywh.cx, d.bbox_norm_xywh.cy, ctx);

            if (Physics.SphereCast(ray, sphereRadius, out RaycastHit hit, maxDistance, worldMask))
            {
                string name = $"BBox_{d.label}_{d.confidence:0.00}";
                if (spawner != null)
                    spawner.SpawnAt(hit.point + hit.normal * 0.01f, hit.normal, name);
            }
        }

        // Align one 3D model using the highest-confidence detection that has an outline.
        Detection best = GetBestDetectionWithOutline(resp.detections);
        if (best == null || best.outline_norm_xy == null || best.outline_norm_xy.Length < 8)
            return;

        // Convert normalized outline points into world points by raycasting onto the spatial mesh.
        List<Vector3> worldPts = RaycastOutlineToWorld(best.outline_norm_xy, ctx);
        if (worldPts.Count < 8)
            return;

        // Estimate a pose from the world contour and apply it to the aligned model.
        if (PoseFromPoints.TryComputePose(worldPts, Camera.main, out Vector3 center, out Quaternion rot))
        {
            EnsureModelInstance();
            if (_modelInstance != null)
            {
                Quaternion rotFix = Quaternion.Euler(modelEulerOffset);
                _modelInstance.transform.SetPositionAndRotation(center, rot * rotFix);
                _modelInstance.transform.position += _modelInstance.transform.TransformVector(modelLocalOffset);
            }

            if (draw3DOutline)
            {
                EnsureOutlineRenderer();
                DrawOutline(worldPts);
            }
        }
    }

    // Pick the highest-confidence detection that has enough outline points for pose estimation.
    private Detection GetBestDetectionWithOutline(Detection[] detections)
    {
        Detection best = null;
        float bestConf = -1f;
        foreach (var d in detections)
        {
            if (d == null || d.outline_norm_xy == null || d.outline_norm_xy.Length < 8)
                continue;
            if (d.confidence > bestConf)
            {
                bestConf = d.confidence;
                best = d;
            }
        }
        return best;
    }

    // Raycast segmentation outline points into world space.
    private List<Vector3> RaycastOutlineToWorld(SegPoint[] outlineNorm, CaptureContext ctx)
    {
        var pts = new List<Vector3>(outlineNorm.Length);

        // Downsample long outlines so raycast cost stays controlled.
        int step = 1;
        if (maxOutlinePointsPerDetection > 0 && outlineNorm.Length > maxOutlinePointsPerDetection)
            step = Mathf.CeilToInt((float)outlineNorm.Length / maxOutlinePointsPerDetection);

        for (int i = 0; i < outlineNorm.Length; i += step)
        {
            float u = outlineNorm[i].x;
            float v = outlineNorm[i].y;

            Ray ray = RayFromImageUV(u, v, ctx);
            if (Physics.Raycast(ray, out RaycastHit hit, maxDistance, worldMask))
            {
                // Offset the outline slightly above the mesh so the line is visible.
                pts.Add(hit.point + hit.normal * 0.002f);
            }
        }

        return pts;
    }

    // Create the model instance the first time a segmented object can be aligned.
    private void EnsureModelInstance()
    {
        if (_modelInstance != null) return;

        if (alignedModelPrefab != null)
        {
            _modelInstance = Instantiate(alignedModelPrefab);
            _modelInstance.name = "AlignedDeviceModel";
        }
        else
        {
            // Use a small cube when no model prefab is assigned so the alignment path remains visible.
            _modelInstance = GameObject.CreatePrimitive(PrimitiveType.Cube);
            _modelInstance.name = "AlignedDeviceModel_FallbackCube";
            _modelInstance.transform.localScale = Vector3.one * 0.12f;
        }
    }

    // Create the LineRenderer used for the projected segmentation outline.
    private void EnsureOutlineRenderer()
    {
        if (_outlineLR != null) return;

        var go = new GameObject("SegmentationOutline3D");
        _outlineLR = go.AddComponent<LineRenderer>();
        _outlineLR.useWorldSpace = true;
        _outlineLR.loop = true;
        _outlineLR.widthMultiplier = outlineWidth;
        _outlineLR.positionCount = 0;

        // Use a built-in sprite material so the line renders without a custom asset.
        _outlineLR.material = new Material(Shader.Find("Sprites/Default"));
    }

    // Update the LineRenderer with the latest world-space outline points.
    private void DrawOutline(List<Vector3> ptsWorld)
    {
        if (_outlineLR == null) return;
        _outlineLR.positionCount = ptsWorld.Count;
        _outlineLR.SetPositions(ptsWorld.ToArray());
    }

    // Convert a normalized image coordinate into a world-space ray using the capture matrices.
    private Ray RayFromImageUV(float u, float v, CaptureContext ctx)
    {
        // Convert normalized image coordinates into normalized device coordinates.
        float ndcX = (u * 2f) - 1f;
        float ndcY = 1f - (v * 2f);

        // Unproject the clip-space point into camera/view space.
        Matrix4x4 invProj = ctx.projection.inverse;
        Vector4 clip = new Vector4(ndcX, ndcY, 1f, 1f);
        Vector4 view = invProj * clip;
        view /= view.w;

        // Transform the ray origin and direction into Unity world space.
        Vector3 dirView = new Vector3(view.x, view.y, view.z).normalized;
        Vector3 originWorld = ctx.cameraToWorld.MultiplyPoint(Vector3.zero);
        Vector3 dirWorld = ctx.cameraToWorld.MultiplyVector(dirView).normalized;

        return new Ray(originWorld, dirWorld);
    }
}
