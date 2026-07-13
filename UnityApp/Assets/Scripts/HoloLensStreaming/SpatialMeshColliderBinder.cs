using System.Collections;
using UnityEngine;

/*
This file makes generated spatial mesh objects usable for raycasts.
It searches for MeshFilters, assigns the configured spatial mesh layer, adds or refreshes
MeshColliders, and repeats the process because AR spatial mesh objects can appear later.
*/

public class SpatialMeshColliderBinder : MonoBehaviour
{
    // This component makes generated spatial meshes raycastable by assigning layers and colliders.
    [Header("Where to search")]
    [Tooltip("If set, only objects under this root will be processed (recommended).")]
    [SerializeField] private Transform spatialMeshRoot;

    [Tooltip("If root yields 0 MeshFilters, also scan globally using name heuristics.")]
    [SerializeField] private bool fallbackToGlobalSearchIfRootEmpty = true;

    [Header("Layer")]
    [Tooltip("The spatial mesh must be on a layer included by your raycast LayerMask (e.g. SpatialDepthProvider.spatialLayerMask).")]
    [SerializeField] private string spatialMeshLayerName = "SpatialMesh";

    [Header("Collider")]
    [SerializeField] private bool forceAddMeshCollider = true;

    [Tooltip("Also refresh existing MeshCollider.sharedMesh when mesh changes.")]
    [SerializeField] private bool refreshExistingColliders = true;

    [Header("Refresh")]
    [SerializeField] private float refreshSeconds = 0.75f;

    [Header("Debug")]
    public bool logCounts = true;
    public bool logLayerMaskDiagnostics = true;

    private int spatialLayer = -1;
    private bool fallbackLayer = false;
    private bool warnedOnce = false;

    private void Start()
    {
        // Resolve the configured layer once and start periodic collider refresh.
        spatialLayer = LayerMask.NameToLayer(spatialMeshLayerName);

        // If the layer does not exist, LayerMask.GetMask will be 0 and raycasts that use it will never hit.
        if (spatialLayer == -1)
        {
            // Fall back to Default so testing can continue, but warn because masks may be wrong.
            fallbackLayer = true;
            spatialLayer = 0; // Default layer index

            Debug.LogWarning(
                $"[SpatialMeshColliderBinder] Layer '{spatialMeshLayerName}' NOT found. " +
                $"Raycasts using LayerMask.GetMask('{spatialMeshLayerName}') will be 0 (hit nothing). " +
                $"TEMP fallback: using Default layer. " +
                $"Fix: Edit > Project Settings > Tags and Layers > add a layer named '{spatialMeshLayerName}'."
            );
        }

        if (logLayerMaskDiagnostics)
        {
            int mask = LayerMask.GetMask(spatialMeshLayerName);
            Debug.Log($"[SpatialMeshColliderBinder] spatialMeshLayerName='{spatialMeshLayerName}' NameToLayer={LayerMask.NameToLayer(spatialMeshLayerName)} GetMask={mask} fallbackLayer={fallbackLayer}");
        }

        StartCoroutine(RefreshLoop());
    }

    private IEnumerator RefreshLoop()
    {
        // Spatial mesh objects can appear after startup, so refresh repeatedly.
        while (true)
        {
            RefreshOnce();
            yield return new WaitForSeconds(refreshSeconds);
        }
    }

    private void RefreshOnce()
    {
        // Find spatial mesh filters under the chosen root or by a cautious global fallback.
        MeshFilter[] filters = null;

        if (spatialMeshRoot != null)
            filters = spatialMeshRoot.GetComponentsInChildren<MeshFilter>(true);

        bool usedFallbackSearch = false;

        if ((filters == null || filters.Length == 0) && fallbackToGlobalSearchIfRootEmpty)
        {
            usedFallbackSearch = true;
            filters = FindObjectsOfType<MeshFilter>(true);
        }

        if (filters == null || filters.Length == 0)
        {
            if (logCounts && !warnedOnce)
            {
                warnedOnce = true;
                Debug.LogWarning($"[SpatialMeshColliderBinder] No MeshFilters found. root={(spatialMeshRoot ? spatialMeshRoot.name : "NULL")} fallbackSearch={usedFallbackSearch}");
            }
            return;
        }

        int touched = 0;
        int addedColliders = 0;
        int refreshedColliders = 0;

        for (int i = 0; i < filters.Length; i++)
        {
            var mf = filters[i];
            if (mf == null) continue;

            // If fallback mode is active, filter by name so unrelated scene meshes are not touched.
            if (usedFallbackSearch)
            {
                string n = mf.gameObject.name.ToLowerInvariant();
                if (!(n.Contains("spatial") || n.Contains("observ") || n.Contains("mesh")))
                    continue;
            }

            Mesh m = (mf.sharedMesh != null) ? mf.sharedMesh : mf.mesh;
            if (m == null) continue;

            touched++;

            // Put the spatial mesh on the target layer, or Default when the layer is missing.
            if (mf.gameObject.layer != spatialLayer)
                mf.gameObject.layer = spatialLayer;

            if (forceAddMeshCollider)
            {
                var mc = mf.GetComponent<MeshCollider>();
                if (mc == null)
                {
                    mc = mf.gameObject.AddComponent<MeshCollider>();
                    addedColliders++;
                }
                else if (!refreshExistingColliders)
                {
                    continue;
                }

                // Ensure the collider is usable for raycasts.
                mc.enabled = true;
                mc.convex = false;
                mc.isTrigger = false;

                // Force dynamic mesh colliders to recook when the shared mesh changes.
                mc.sharedMesh = null;
                mc.sharedMesh = m;

                refreshedColliders++;
            }
        }

        if (logCounts)
        {
            string rootName = spatialMeshRoot ? spatialMeshRoot.name : "NULL";
            string layerNameNow = LayerMask.LayerToName(spatialLayer);
            Debug.Log(
                $"[SpatialMeshColliderBinder] touched={touched} addedColliders={addedColliders} refreshed={refreshedColliders} " +
                $"root={rootName} fallbackSearch={usedFallbackSearch} layer='{layerNameNow}' fallbackLayer={fallbackLayer}"
            );
        }
    }
}




