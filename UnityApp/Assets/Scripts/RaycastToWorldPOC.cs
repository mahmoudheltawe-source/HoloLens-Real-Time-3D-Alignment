using UnityEngine;

/*
This file is a proof-of-concept raycast tester.
It periodically casts a ray forward from a chosen transform, logs the hit point,
and optionally places a marker prefab at the hit location.
*/
public class RaycastToWorldPOC : MonoBehaviour
{
    // Transform that defines where the ray starts and which direction it travels.
    [SerializeField] private Transform rayOrigin;

    // Maximum distance that the test ray can search for a collider.
    [SerializeField] private float maxDistance = 15f;

    // Optional marker prefab spawned at the latest raycast hit.
    [SerializeField] private GameObject hitMarkerPrefab;

    // Timer fields control how often the proof-of-concept raycast runs.
    private float timer = 0f;
    private float intervalSeconds = 5f;

    // Last spawned marker is kept so it can be replaced instead of accumulating objects.
    private GameObject lastMarker;

    // Count time and run the test raycast at the configured interval.
    public void Update()
    {
        timer += Time.deltaTime;
        if(timer >= intervalSeconds)
        {
            timer = 0f;
            Cast();
        }

    }

    // Cast one ray into the world and log or mark the first collider hit.
    public void Cast()
    {
        Ray ray = new Ray(rayOrigin.position, rayOrigin.forward);

        if (Physics.Raycast(ray, out RaycastHit hit, maxDistance))
        {
            // Log object, layer, point, and depth so spatial mesh raycasts can be inspected.
            Debug.Log($"[RayPOC] HIT {hit.collider.name} at {hit.point}");
            Debug.Log($"HIT name={hit.collider.name}, layer={LayerMask.LayerToName(hit.collider.gameObject.layer)}");
            Debug.Log(
    $"HIT {hit.collider.name} | " +
    $"WorldPoint={hit.point} | " +
    $"Depth={hit.distance:F2}m"
);


            if (hitMarkerPrefab != null)
            {
                // Keep the scene clean by destroying the previous marker before placing the next one.
                if (lastMarker != null) Destroy(lastMarker);
                lastMarker = Instantiate(hitMarkerPrefab, hit.point, Quaternion.identity);
            }
        }
        else
        {
            Debug.Log("[RayPOC] MISS");
        }
    }
}
