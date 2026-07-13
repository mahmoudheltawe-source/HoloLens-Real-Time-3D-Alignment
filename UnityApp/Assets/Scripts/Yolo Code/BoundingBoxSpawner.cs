using UnityEngine;

/*
This file spawns simple marker prefabs for detected objects.
YoloProjector calls SpawnAt after it raycasts a detection into the world, and ClearAll
removes all current markers from the configured parent object.
*/
public class BoundingBoxSpawner : MonoBehaviour
{
    // Prefab used as the visible marker for a detection.
    [SerializeField] private GameObject boxPrefab;

    // Parent transform that keeps spawned detection markers organized in the hierarchy.
    [SerializeField] private Transform boxesParent;

    // Default marker size kept for inspector compatibility with existing scenes.
    [SerializeField] private float defaultSize = 0.25f;

    // Spawn one marker at a world position and orient it from the hit normal.
    public void SpawnAt(Vector3 pos, Vector3 normal, string label)
    {
        var go = Instantiate(boxPrefab, pos, Quaternion.LookRotation(normal), boxesParent);
        go.name = label;

        // If the prefab has a DetectionLabel child, update it with the detection name.
        var dl = go.GetComponentInChildren<DetectionLabel>();
        if (dl != null) dl.SetText(label);
    }

    // Remove every marker currently parented under boxesParent.
    public void ClearAll()
    {
        foreach (Transform t in boxesParent)
            Destroy(t.gameObject);
    }
}
