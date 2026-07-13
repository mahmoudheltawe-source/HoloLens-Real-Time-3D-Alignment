using System.Collections.Generic;
using UnityEngine;

/*
This file estimates a stable 3D pose from a set of world-space points.
It is used when a segmentation contour has been raycasted onto the spatial mesh and
the project needs a center position plus rotation for aligning a 3D model.
*/
public static class PoseFromPoints
{
    // Try to compute a center point and rotation from a world-space contour.
    public static bool TryComputePose(IReadOnlyList<Vector3> ptsWorld, Camera referenceCamera, out Vector3 center, out Quaternion rotation)
    {
        // Start with safe outputs so callers can use them even when the method returns false.
        center = Vector3.zero;
        rotation = Quaternion.identity;

        // A stable pose needs enough contour points to estimate a plane and direction.
        if (ptsWorld == null || ptsWorld.Count < 8)
            return false;

        // Compute the centroid, which becomes the model position.
        for (int i = 0; i < ptsWorld.Count; i++)
            center += ptsWorld[i];
        center /= ptsWorld.Count;

        // Estimate the polygon normal with Newell's method.
        Vector3 normal = Vector3.zero;
        for (int i = 0; i < ptsWorld.Count; i++)
        {
            Vector3 a = ptsWorld[i] - center;
            Vector3 b = ptsWorld[(i + 1) % ptsWorld.Count] - center;

            normal.x += (a.y - b.y) * (a.z + b.z);
            normal.y += (a.z - b.z) * (a.x + b.x);
            normal.z += (a.x - b.x) * (a.y + b.y);
        }

        if (normal.sqrMagnitude < 1e-8f)
        {
            // Fall back to a camera-based up direction when the contour is too flat or noisy.
            normal = referenceCamera != null ? referenceCamera.transform.up : Vector3.up;
        }
        normal = normal.normalized;

        // Pick the farthest point from center as a stable major-axis hint.
        int idx = 0;
        float best = 0f;
        for (int i = 0; i < ptsWorld.Count; i++)
        {
            float d = (ptsWorld[i] - center).sqrMagnitude;
            if (d > best)
            {
                best = d;
                idx = i;
            }
        }

        Vector3 forward = (ptsWorld[idx] - center);
        forward = Vector3.ProjectOnPlane(forward, normal);

        if (forward.sqrMagnitude < 1e-8f)
        {
            // Fall back to the camera forward direction projected onto the estimated plane.
            forward = referenceCamera != null ? referenceCamera.transform.forward : Vector3.forward;
            forward = Vector3.ProjectOnPlane(forward, normal);
        }
        forward = forward.normalized;

        // Rebuild an orthogonal basis so the rotation does not inherit skew from noisy points.
        Vector3 right = Vector3.Cross(normal, forward).normalized;
        forward = Vector3.Cross(right, normal).normalized;

        // Flip the normal toward the camera for a more stable visible orientation.
        if (referenceCamera != null)
        {
            Vector3 toCam = (referenceCamera.transform.position - center).normalized;
            if (Vector3.Dot(normal, toCam) < 0)
            {
                normal = -normal;
                right = -right;

                // Recompute forward after flipping the basis.
                forward = Vector3.Cross(right, normal).normalized;
            }
        }

        // Return a Unity rotation where forward follows the contour direction and up follows the normal.
        rotation = Quaternion.LookRotation(forward, normal);
        return true;
    }
}
