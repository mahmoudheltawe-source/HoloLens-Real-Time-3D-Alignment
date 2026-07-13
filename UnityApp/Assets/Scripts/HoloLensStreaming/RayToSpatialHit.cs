using UnityEngine;

/*
This file converts a server-provided world ray into a Unity physics hit.
It is a small helper for placing detections on spatial mesh colliders using the ray
returned by HLWebSocketClient detection objects.
*/
public class RayToSpatialHit : MonoBehaviour
{
    // Spatial mesh layer used by the raycast.
    [Tooltip("Layer that your spatial mesh colliders are on (SpatialMesh).")]
    public LayerMask spatialLayer;

    // Maximum raycast distance in meters.
    public float maxDistance = 10f;

    // Try to raycast the detection's world ray onto the spatial mesh.
    public bool TryHit(HLWebSocketClient.Detection det, out Vector3 hitPoint, out Vector3 hitNormal)
    {
        // Return false unless the detection has a usable ray and that ray hits the spatial mesh.
        hitPoint = default;
        hitNormal = default;

        if (det == null) return false;

        if (!det.TryGetWorldRay(out Vector3 origin, out Vector3 dir))
            return false;

        if (dir.sqrMagnitude < 1e-8f) return false;
        dir.Normalize();

        // The hit point is where Unity believes the real-world surface is.
        if (Physics.Raycast(origin, dir, out RaycastHit hit, maxDistance, spatialLayer, QueryTriggerInteraction.Ignore))
        {
            hitPoint = hit.point;
            hitNormal = hit.normal;
            return true;
        }

        return false;
    }
}
