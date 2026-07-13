using UnityEngine;

/*
This file is a lightweight debug helper for spatial mesh depth.
It casts a ray from the center of the camera view and logs which spatial mesh collider
is hit, helping verify that the mesh layer and depth provider are configured correctly.
*/
public class SpatialMeshDebugHUD : MonoBehaviour
{
    // Depth provider whose spatial layer mask is used for the test raycast.
    public SpatialDepthProvider depth;

    // Camera used to create the center-screen ray.
    public Camera cam;

    // Layer mask copied from the depth provider for visibility in the inspector.
    public LayerMask mask;

    // Fill common references when the component is added or reset in the inspector.
    private void Reset()
    {
        depth = FindObjectOfType<SpatialDepthProvider>();
        cam = Camera.main;
    }

    // Run the center raycast once per frame and log successful hits.
    private void Update()
    {
        if (depth == null) return;
        if (cam == null) cam = Camera.main;

        // Mirror the provider's spatial layer mask so this debug script tests the same colliders.
        mask = depth.spatialLayerMask;

        // Test a ray from the center of the user's view.
        if (cam != null)
        {
            Ray r = cam.ViewportPointToRay(new Vector3(0.5f, 0.5f, 0f));
            bool hit = Physics.Raycast(r, out RaycastHit h, 10f, mask, QueryTriggerInteraction.Ignore);

            if (hit)
                Debug.Log($"[SpatialMeshDebugHUD] CENTER HIT: {h.collider.name} layer={h.collider.gameObject.layer} dist={h.distance:0.00}");
        }
    }
}

