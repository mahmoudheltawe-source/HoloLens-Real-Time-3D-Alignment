using System;
using System.Collections.Generic;
using UnityEngine;

/*
This file places optional marker prefabs for live WebSocket detections.
It listens to HLWebSocketClient detection results, chooses a world placement from server
world points, server rays, Unity physics raycasts, depth fallback, or camera fallback,
and smooths marker positions per tracked object id.
*/
[DisallowMultipleComponent]
public class PlaceObjectsFromDetections : MonoBehaviour
{
    // This placement helper turns detections into optional marker prefabs.
    [Header("References")]
    // WebSocket client that emits live detection responses.
    public HLWebSocketClient socketClient;

    // Camera used for fallback placement and orientation.
    public Camera rayCamera;

    // Prefab spawned for each detected object track.
    public GameObject markerPrefab;

    [Header("Raycast / Placement")]
    // Physics layers used when raycasting detections into the scene.
    public LayerMask hitMask = ~0;

    // Maximum distance for spatial mesh or scene raycasts.
    public float maxRayDistance = 10f;

    // Distance in front of the camera used when no hit or depth is available.
    public float fallbackDistance = 1.5f;

    // When true, detections are skipped unless raycast or depth placement succeeds.
    public bool requireHit = false;

    // When true, rotate the marker to follow the hit surface normal.
    public bool alignToSurfaceNormal = true;

    [Header("Tracking")]
    // When true, existing markers move as new detections arrive.
    public bool updateExisting = true;

    // When true, markers are destroyed after they disappear for missingTimeoutSeconds.
    public bool destroyMissing = false;

    // Seconds a track can be missing before it is removed.
    public float missingTimeoutSeconds = 1.0f;

    [Header("Smoothing")]
    // When true, marker positions are averaged over recent frames.
    public bool smooth = true;

    // Number of recent positions used by the smoothing average.
    [Range(1, 32)] public int smoothWindow = 8;

    [Header("Debug")]
    // Controls whether marker visuals are active after placement.
    public bool showMarkerVisuals = false;

    // When true, each placement decision is logged.
    public bool logPlacement = false;

    class TrackState
    {
        // TrackState keeps the GameObject and smoothing history for one detection id.
        public GameObject go;
        public float lastSeenTime;
        public Queue<Vector3> history = new Queue<Vector3>();
        public Vector3 lastPos;
    }

    private readonly Dictionary<int, TrackState> _tracks = new Dictionary<int, TrackState>();

    private void Awake()
    {
        // Spatial meshes often need backface hits because rays may start inside the mesh.
        Physics.queriesHitBackfaces = true;
    }

    private void OnEnable()
    {
        // Subscribe to detection events when this placement helper is active.
        if (rayCamera == null) rayCamera = Camera.main;
        if (socketClient != null)
            socketClient.OnDetectionsReceived += HandleDetections;
    }

    private void OnDisable()
    {
        // Unsubscribe so disabled objects do not keep moving markers.
        if (socketClient != null)
            socketClient.OnDetectionsReceived -= HandleDetections;
    }

    private void HandleDetections(HLWebSocketClient.DetectionResponse resp)
    {
        // Update or create marker GameObjects for the current detection response.
        if (resp == null || resp.objects == null) return;
        if (markerPrefab == null) return;

        if (rayCamera == null) rayCamera = Camera.main;
        if (rayCamera == null) return;

        float now = Time.time;

        // Track which ids were present in this response so missing ones can be removed.
        HashSet<int> seen = new HashSet<int>();

        foreach (var det in resp.objects)
        {
            if (det == null) continue;

            int id = det.GetTrackIdSafe();
            if (id == 0) id = (det.GetLabelSafe() + "_" + resp.frameId).GetHashCode();

            seen.Add(id);

            if (!_tracks.TryGetValue(id, out var st))
            {
                st = new TrackState();
                st.go = Instantiate(markerPrefab);
                st.go.name = $"Marker_{id}_{det.GetLabelSafe()}";
                _tracks[id] = st;
            }
            else
            {
                if (!updateExisting) continue;
            }

            if (st.go != null)
                st.go.SetActive(showMarkerVisuals);

            st.lastSeenTime = now;

            // Try placement sources in priority order.
            Vector3 pos;
            Quaternion rot;
            string reason;

            bool ok = TryComputePlacement(det, out pos, out rot, out reason);

            if (!ok)
            {
                if (requireHit) continue;

                // Place in front of the camera when testing without a spatial hit.
                pos = rayCamera.transform.position + rayCamera.transform.forward * fallbackDistance;
                rot = Quaternion.LookRotation(rayCamera.transform.forward, Vector3.up);
                reason = "fallback_front";
            }

            // Average recent positions to reduce jitter.
            if (smooth)
            {
                st.history.Enqueue(pos);
                while (st.history.Count > Mathf.Max(1, smoothWindow))
                    st.history.Dequeue();

                Vector3 avg = Vector3.zero;
                foreach (var p in st.history) avg += p;
                avg /= Mathf.Max(1, st.history.Count);
                pos = avg;
            }

            st.lastPos = pos;
            st.go.transform.position = pos;
            st.go.transform.rotation = rot;

            if (logPlacement)
                Debug.Log($"[PlaceObjectsFromDetections] id={id} label={det.GetLabelSafe()} reason={reason} pos={pos}");
        }

        if (destroyMissing)
        {
            // Remove markers that have not appeared for the configured timeout.
            var toRemove = new List<int>();
            foreach (var kv in _tracks)
            {
                int id = kv.Key;
                var st = kv.Value;

                if (seen.Contains(id)) continue;

                if (now - st.lastSeenTime > missingTimeoutSeconds)
                {
                    if (st.go != null) Destroy(st.go);
                    toRemove.Add(id);
                }
            }

            foreach (var id in toRemove) _tracks.Remove(id);
        }
    }

    private bool TryComputePlacement(HLWebSocketClient.Detection det, out Vector3 pos, out Quaternion rot, out string reason)
    {
        // Compute the best available world placement for one detection.
        pos = default;
        rot = Quaternion.identity;
        reason = "";

        // First prefer an exact world point from the server.
        if (det.TryGetWorldPoint(out Vector3 wp))
        {
            pos = wp;
            rot = Quaternion.LookRotation(rayCamera.transform.forward, Vector3.up);
            reason = "server_hasWorld";
            return true;
        }

        // Otherwise use the server world ray and Unity physics to find a surface.
        Vector3 ro, rd;
        bool hasRay = det.TryGetWorldRay(out ro, out rd);

        if (!hasRay)
        {
            // If the server ray is missing, use the camera forward ray for local testing.
            ro = rayCamera.transform.position;
            rd = rayCamera.transform.forward;
            hasRay = true;
        }

        if (hasRay)
        {
            if (Physics.Raycast(ro, rd, out RaycastHit hit, maxRayDistance, hitMask, QueryTriggerInteraction.Ignore))
            {
                pos = hit.point;

                if (alignToSurfaceNormal)
                {
                    // Face along projected camera forward on the hit surface.
                    Vector3 fwd = Vector3.ProjectOnPlane(rayCamera.transform.forward, hit.normal);
                    if (fwd.sqrMagnitude < 1e-6f) fwd = Vector3.Cross(hit.normal, Vector3.right);
                    rot = Quaternion.LookRotation(fwd.normalized, hit.normal);
                }
                else
                {
                    rot = Quaternion.LookRotation(rayCamera.transform.forward, Vector3.up);
                }

                reason = "raycast_hit";
                return true;
            }

            // If physics misses, use the ray and server depth value when available.
            if (det.TryGetDepthMeters(out float dm))
            {
                pos = ro + rd.normalized * dm;
                rot = Quaternion.LookRotation(rd.normalized, Vector3.up);
                reason = "ray_plus_depth";
                return true;
            }

            reason = "ray_no_hit_no_depth";
            return false;
        }

        reason = "no_ray";
        return false;
    }
}


