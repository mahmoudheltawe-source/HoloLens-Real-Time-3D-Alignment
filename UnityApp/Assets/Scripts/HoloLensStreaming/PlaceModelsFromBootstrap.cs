using System.Collections.Generic;
using UnityEngine;

/*
This file places a 3D model prefab at world positions produced by StreamingBootstrap.
It reads the latest 3D objects, creates one model per object id, smooths model movement,
and turns each model toward the camera as a simple temporary alignment behavior.
*/
public class PlaceModelsFromBootstrap : MonoBehaviour
{
    // StreamingBootstrap provides the latest 3D object list.
    public StreamingBootstrap bootstrap;

    // Prefab spawned at each detected object's world position.
    public GameObject modelPrefab;

    // When true, models interpolate toward new positions instead of snapping.
    public bool smooth = true;

    // Higher values make movement slower and smoother.
    [Range(0, 30)] public int smoothFrames = 12;

    // Runtime model instances keyed by object id.
    private readonly Dictionary<int, GameObject> _models = new();

    // Update model positions each frame from the latest StreamingBootstrap placements.
    void Update()
    {
        if (bootstrap == null || modelPrefab == null) return;

        // Read the most recent 3D objects computed from detections and placement feedback.
        var list = bootstrap.LastObjects3D;
        if (list == null) return;

        foreach (var o in list)
        {
            if (o == null || !o.hasWorld) continue;

            // Create a model instance the first time an object id appears.
            if (!_models.TryGetValue(o.id, out var go) || go == null)
            {
                go = Instantiate(modelPrefab, o.world, Quaternion.identity);
                go.name = $"Model_{o.id}_{o.label}";
                _models[o.id] = go;
            }

            var target = o.world;

            // Move directly or smooth the movement toward the target position.
            if (!smooth || smoothFrames <= 0)
                go.transform.position = target;
            else
            {
                float t = 1f / (smoothFrames + 1f);
                go.transform.position = Vector3.Lerp(go.transform.position, target, t);
            }

            // Face the camera as a simple alignment until a full pose is computed.
            if (Camera.main != null)
                go.transform.rotation = Quaternion.LookRotation(go.transform.position - Camera.main.transform.position);
        }
    }
}
