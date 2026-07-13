using UnityEngine;
using UnityEngine.XR.ARFoundation;

/*
This file logs AR spatial mesh changes.
Attach it to the same object as ARMeshManager to see how many mesh chunks are added,
updated, or removed while HoloLens scans the environment.
*/
[RequireComponent(typeof(ARMeshManager))]
public class MeshDebugLogger : MonoBehaviour
{
    // Mesh manager that emits ARFoundation mesh change events.
    private ARMeshManager meshManager;

    // Cache the ARMeshManager and subscribe to mesh change events.
    void Awake()
    {
        meshManager = GetComponent<ARMeshManager>();
        meshManager.meshesChanged += OnMeshesChanged;
    }

    // Print mesh change counts whenever ARFoundation updates the spatial mesh.
    private void OnMeshesChanged(ARMeshesChangedEventArgs args)
    {
        Debug.Log($"[MeshDebug] Added: {args.added.Count}, Updated: {args.updated.Count}, Removed: {args.removed.Count}");
    }
}
