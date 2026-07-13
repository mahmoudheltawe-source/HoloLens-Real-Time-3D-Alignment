using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file sends one JPG image to the Python server's 2D detection endpoints.
It supports bounding-box detection through /detect_square and segmentation detection through
/detect_shape, parses the JSON response into serializable classes, and exposes simple
convenience methods for testing with a Texture.
*/
public class DetectClient : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // Timeout for detection requests, which can be slower than normal HTTP calls.
    [SerializeField] private int timeoutSeconds = 120;

    // Prevents overlapping detection requests from this component.
    private bool _busy;

    [Serializable]
    // Image size returned by the server.
    public class ImgInfo { public int width; public int height; }

    [Serializable]
    // Bounding box in center x, center y, width, height form.
    public class BBox { public float cx, cy, w, h; }

    [Serializable]
    // 2D point used by segmentation outlines.
    public class Pt2 { public float x, y; }

    [Serializable]
    // Optional server debug information about raw model output.
    public class DebugInfo
    {
        public int num_boxes_raw;
        public float max_conf_seen;
        public bool has_masks_any;
        public string model_path;
    }

    [Serializable]
    // One detected object returned by the server.
    public class Detection
    {
        public string label;
        public int class_id;
        public float confidence;

        public BBox bbox_norm_xywh;
        public BBox bbox_px_xywh;

        public Pt2[] outline_norm_xy;
        public Pt2[] outline_px_xy;
    }

    [Serializable]
    // Saved file paths and URLs returned by the server.
    public class Saved
    {
        public string orig;
        public string bbox;
        public string anno_bbox;
        public string outline;
        public string json;

        public string orig_url;
        public string bbox_url;
        public string anno_bbox_url;
        public string outline_url;
        public string json_url;
    }

    [Serializable]
    // Full JSON response from /detect_square or /detect_shape.
    public class DetectResponse
    {
        public string request_id;
        public ImgInfo image;
        public float conf_threshold;

        public DebugInfo debug;
        public Detection[] detections;
        public Saved saved;
        public string warning;
    }

    // Send a JPG to the bounding-box detection endpoint.
    public IEnumerator DetectSquareCoroutine(
        byte[] jpgBytes,
        string requestId,
        Action<DetectResponse> onSuccess,
        Action<string> onError)
    {
        yield return DetectCoroutine($"{serverBaseUrl}/detect_square", jpgBytes, requestId, onSuccess, onError);
    }

    // Send a JPG to the segmentation endpoint.
    public IEnumerator DetectShapeCoroutine(
        byte[] jpgBytes,
        string requestId,
        Action<DetectResponse> onSuccess,
        Action<string> onError)
    {
        yield return DetectCoroutine($"{serverBaseUrl}/detect_shape", jpgBytes, requestId, onSuccess, onError);
    }

    // Shared implementation for both 2D detection endpoints.
    private IEnumerator DetectCoroutine(
        string url,
        byte[] jpgBytes,
        string requestId,
        Action<DetectResponse> onSuccess,
        Action<string> onError)
    {
        // Reject overlapping requests so one component cannot start multiple uploads at once.
        if (_busy)
        {
            onError?.Invoke("[DetectClient] Busy - skipping this request.");
            yield break;
        }

        _busy = true;

        try
        {
            // The server expects a non-empty image file field.
            if (jpgBytes == null || jpgBytes.Length == 0)
            {
                onError?.Invoke("[DetectClient] Empty JPG bytes.");
                yield break;
            }

            // Build the multipart form that FastAPI reads.
            WWWForm form = new WWWForm();
            form.AddBinaryData("file", jpgBytes, "frame.jpg", "image/jpeg");
            if (!string.IsNullOrEmpty(requestId))
                form.AddField("request_id", requestId);

            using (UnityWebRequest www = UnityWebRequest.Post(url, form))
            {
                www.timeout = timeoutSeconds;

                Debug.Log($"[DetectClient] POST {url}");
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
                    string msg = $"[DetectClient] FAILED: {www.error}\nResponse: {www.downloadHandler?.text}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                // Extract the JSON object before parsing because logs or BOM bytes can confuse JsonUtility.
                string raw = www.downloadHandler.text;
                string json = ExtractJsonObject(raw);

                DetectResponse resp;
                try
                {
                    resp = JsonUtility.FromJson<DetectResponse>(json);
                }
                catch (Exception e)
                {
                    string msg = $"[DetectClient] JSON parse error: {e.Message}\nRaw: {raw}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                // JsonUtility can silently return an empty object, so validate a required field.
                if (resp == null || string.IsNullOrEmpty(resp.request_id))
                {
                    string msg = $"[DetectClient] JSON parse produced empty response.\nRaw: {raw}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                // Print output URLs so saved files are easy to open from the console.
                if (resp.saved != null)
                {
                    string baseUrl = serverBaseUrl.TrimEnd('/');
                    if (!string.IsNullOrEmpty(resp.saved.orig_url))
                        Debug.Log($"[DetectClient] orig_url: {baseUrl}{resp.saved.orig_url}");
                    if (!string.IsNullOrEmpty(resp.saved.anno_bbox_url))
                        Debug.Log($"[DetectClient] anno_bbox_url: {baseUrl}{resp.saved.anno_bbox_url}");
                    if (!string.IsNullOrEmpty(resp.saved.outline_url))
                        Debug.Log($"[DetectClient] outline_url: {baseUrl}{resp.saved.outline_url}");
                    if (!string.IsNullOrEmpty(resp.saved.json_url))
                        Debug.Log($"[DetectClient] json_url: {baseUrl}{resp.saved.json_url}");
                }

                // Surface server warnings without failing the request.
                if (!string.IsNullOrEmpty(resp.warning))
                    Debug.LogWarning($"[DetectClient] warning: {resp.warning}");

                onSuccess?.Invoke(resp);
            }
        }
        finally
        {
            // Always unlock the client even if upload, parse, or callback code exits early.
            _busy = false;
        }
    }

    // Remove a BOM, trim text, and extract the first JSON object from a response string.
    private static string ExtractJsonObject(string s)
    {
        if (string.IsNullOrEmpty(s)) return s;

        s = s.Trim();

        // Remove UTF-8 BOM if present.
        if (s.Length > 0 && s[0] == '\uFEFF')
            s = s.Substring(1).Trim();

        // Keep only the outermost JSON object when extra text surrounds it.
        int i = s.IndexOf('{');
        int j = s.LastIndexOf('}');
        if (i >= 0 && j > i)
            return s.Substring(i, j - i + 1).Trim();

        return s;
    }

    // Encode a Texture and start a bounding-box request for quick inspector testing.
    public void DetectSquare(Texture texture)
    {
        if (texture == null) { Debug.LogError("[DetectClient] DetectSquare: texture is null"); return; }
        byte[] jpg = TextureUtils.TextureToJpgBytes(texture, 90, maxDim: 1024);
        StartCoroutine(DetectSquareCoroutine(jpg, DateTime.Now.ToString("HHmmss_fff"), null, Debug.LogError));
    }

    // Encode a Texture and start a segmentation request for quick inspector testing.
    public void DetectShape(Texture texture)
    {
        if (texture == null) { Debug.LogError("[DetectClient] DetectShape: texture is null"); return; }
        byte[] jpg = TextureUtils.TextureToJpgBytes(texture, 90, maxDim: 1024);
        StartCoroutine(DetectShapeCoroutine(jpg, DateTime.Now.ToString("HHmmss_fff"), null, Debug.LogError));
    }

    // Expose the configured server URL to helper scripts.
    public string ServerBaseUrl => serverBaseUrl;
}
