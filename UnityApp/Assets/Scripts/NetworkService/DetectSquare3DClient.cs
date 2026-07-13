using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file sends one RGB image, one depth PNG, and camera metadata to the server's
/detect_square_3d endpoint. The server detects objects, samples depth at box corners,
and returns 3D corner positions plus saved output URLs.
*/
[Serializable]
// One 2D point returned by the server.
public class Pt2 { public float x, y; }

[Serializable]
// One 3D point returned by the server.
public class Pt3 { public float x, y, z; }

[Serializable]
// Pixel-space bounding box in top-left x, top-left y, width, height form.
public class BBoxTLWH
{
    public float x, y, w, h;
}

[Serializable]
// One 3D object returned by /detect_square_3d.
public class Square3DObject
{
    // Index of the object inside the response.
    public int object_index;

    // Class label and numeric class id from YOLO.
    public string label;
    public int class_id;

    // Detection confidence.
    public float confidence;

    // Pixel bounding box in top-left-width-height form.
    public BBoxTLWH bbox_tlwh_px;

    // Pixel corners in top-left, top-right, bottom-left, bottom-right order.
    public Pt2[] bbox_corners_px;

    // World-space corners in the same order as bbox_corners_px.
    public Pt3[] bbox_corners_3d;
}

[Serializable]
// Saved output URLs returned by the 3D endpoint.
public class Square3DSaved
{
    public string anno_image_url;
    public string json_url;
}

[Serializable]
// Width and height returned by the server.
public class Square3DSize
{
    public int width;
    public int height;
}

[Serializable]
// Full JSON response from /detect_square_3d.
public class DetectSquare3DResponse
{
    public bool ok;
    public string request_id;
    public Square3DSize rgb_size;
    public Square3DObject[] objects;
    public Square3DSaved saved;
}

// Client component that posts a photo 3D request to the server.
public class DetectSquare3DClient : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // Timeout for 3D detection requests.
    [SerializeField] private int timeoutSeconds = 120;

    [Header("Endpoint")]
    // Endpoint path for the one-photo 3D request.
    [SerializeField] private string endpoint = "/detect_square_3d";

    // Prevents overlapping requests from this component.
    private bool _busy;

    // Build and send a multipart request containing scene metadata, RGB image, and depth image.
    public IEnumerator PostDetectSquare3D(
        string sceneMetaJson,
        Texture rgbTexture,
        byte[] depthPngBytes,
        float conf = 0.25f,
        int topk = 2,
        float iou = 0.5f,
        int imgsz = 0,
        bool depthIsMm = true,
        float depthScale = 1.0f,
        int sampleRadius = 2,
        string requestId = null,
        Action<DetectSquare3DResponse> onSuccess = null,
        Action<string> onError = null)
    {
        // Reject overlapping requests so responses do not arrive out of order.
        if (_busy)
        {
            onError?.Invoke("[DetectSquare3DClient] Busy - skipping.");
            yield break;
        }
        _busy = true;

        try
        {
            // Validate required inputs before building the form.
            if (string.IsNullOrEmpty(sceneMetaJson))
            {
                onError?.Invoke("[DetectSquare3DClient] scene_meta is empty.");
                yield break;
            }
            if (rgbTexture == null)
            {
                onError?.Invoke("[DetectSquare3DClient] rgbTexture is null.");
                yield break;
            }
            if (depthPngBytes == null || depthPngBytes.Length == 0)
            {
                onError?.Invoke("[DetectSquare3DClient] depthPngBytes is empty.");
                yield break;
            }

            string url = $"{serverBaseUrl.TrimEnd('/')}{endpoint}";
            WWWForm form = new WWWForm();

            // Send scene metadata with intrinsics and camera pose.
            form.AddField("scene_meta", sceneMetaJson);

            // Send the depth image as a PNG file field.
            form.AddBinaryData("depth_image", depthPngBytes, "depth.png", "image/png");

            // Encode and send the RGB image as a JPG file field.
            byte[] rgbJpg = TextureUtils.TextureToJpgBytes(rgbTexture, 90, 1024);
            form.AddBinaryData("rgb_image", rgbJpg, "rgb.jpg", "image/jpeg");

            // Add inference and depth sampling parameters.
            form.AddField("conf", conf.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("topk", topk.ToString());
            form.AddField("iou", iou.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("imgsz", imgsz.ToString());

            form.AddField("depth_is_mm", depthIsMm ? "true" : "false");
            form.AddField("depth_scale", depthScale.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("sample_radius", sampleRadius.ToString());

            if (!string.IsNullOrEmpty(requestId))
                form.AddField("request_id", requestId);

            using (UnityWebRequest www = UnityWebRequest.Post(url, form))
            {
                www.timeout = timeoutSeconds;
                Debug.Log($"[DetectSquare3DClient] POST {url}");
                yield return www.SendWebRequest();

#if UNITY_2020_1_OR_NEWER
                // Modern Unity exposes request status through the result enum.
                bool ok = (www.result == UnityWebRequest.Result.Success);
#else
                // Earlier Unity versions expose network and HTTP errors as separate booleans.
                bool ok = !(www.isNetworkError || www.isHttpError);
#endif
                if (!ok)
                {
                    string msg = $"[DetectSquare3DClient] FAILED: {www.error}\nResponse: {www.downloadHandler?.text}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                string json = www.downloadHandler.text;
                Debug.Log($"[DetectSquare3DClient] Response: {json}");

                // Parse the JSON response into Unity serializable data classes.
                DetectSquare3DResponse resp = JsonUtility.FromJson<DetectSquare3DResponse>(json);
                onSuccess?.Invoke(resp);
            }
        }
        finally
        {
            // Always clear the busy flag after the request completes or exits early.
            _busy = false;
        }
    }

    // Expose the configured server URL to helper scripts.
    public string ServerBaseUrl => serverBaseUrl;
}
