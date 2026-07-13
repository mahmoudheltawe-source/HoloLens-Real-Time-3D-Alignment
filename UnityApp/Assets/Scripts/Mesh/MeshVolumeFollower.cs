using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

/*
This file keeps AR spatial meshing focused around a moving target, usually the main camera.
It periodically updates the ARMeshManager bounding volume so HoloLens spends mesh work near
the user instead of scanning a large unnecessary area.
*/
public class MeshVolumeFollower : MonoBehaviour
{
    // ARMeshManager whose subsystem receives the bounding volume updates.
    [SerializeField] ARMeshManager meshManager;

    // Transform that defines the center of the mesh search volume.
    [SerializeField] Transform follow;

    // Size of the mesh search volume in meters.
    [SerializeField] Vector3 extents = new(6f, 3f, 6f);

    // Seconds between bounding volume updates.
    [SerializeField] float interval = 1f;

    // Accumulates elapsed time between updates.
    float t;

    // Periodically move the mesh bounding volume to follow the selected transform.
    void Update()
    {
        if (meshManager?.subsystem == null || follow == null) return;

        // Wait until the configured interval has elapsed.
        t += Time.deltaTime;
        if (t < interval) return;
        t = 0f;

        // Tell ARFoundation to focus meshing around the current follow position.
        meshManager.subsystem.SetBoundingVolume(follow.position, extents);
    }
}
