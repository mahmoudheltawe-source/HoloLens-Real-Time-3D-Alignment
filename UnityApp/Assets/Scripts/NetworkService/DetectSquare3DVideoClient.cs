using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file sends an RGB video, a depth sequence, and camera metadata to the server's
/detect_square_3d_video endpoint. The server detects objects frame by frame and returns
3D box-corner placements plus saved output URLs.
*/
[Serializable]
// One processed video frame returned by the 3D video endpoint.
public class Video3DFrame
{
    // Index of this frame in the uploaded RGB video.
    public int frame_index;

    // Objects detected and backprojected on this frame.
    public Square3DObject[] objects;
}

[Serializable]
// Full JSON response from /detect_square_3d_video.
public class DetectSquare3DVideoResponse
{
    // Server success flag and request id.
    public bool ok;
    public string request_id;

    // RGB video size and depth sequence size.
    public Square3DSize rgb_size;
    public Square3DSize depth_size;

    // Processing counters returned by the server.
    public int depth_frames_total;
    public int processed_frames;
    public int every_n;
    public int max_frames;

    // Per-frame detection and 3D object results.
    public Video3DFrame[] frames;

    // Saved output URLs returned by the server.
    public Square3DSaved saved;
}

// Client component that posts video 3D requests to the server.
public class DetectSquare3DVideoClient : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // Video 3D requests can be long, so this timeout is higher than photo requests.
    [SerializeField] private int timeoutSeconds = 300;

    [Header("Endpoint")]
    // Endpoint path for the 3D video request.
    [SerializeField] private string endpoint = "/detect_square_3d_video";

    // Prevents overlapping video uploads from this component.
    private bool _busy;

    // Build and send a multipart request containing metadata, RGB video, and one depth source.
    public IEnumerator PostDetectSquare3DVideo(
        string sceneMetaJson,
        byte[] rgbVideoBytes,
        byte[] depthNpzBytes = null,
        byte[] depthZipBytes = null,
        float conf = 0.25f,
        int topk = 2,
        float iou = 0.5f,
        int imgsz = 0,
        int maxFrames = 270,
        int everyN = 1,
        bool depthIsMm = true,
        float depthScale = 1.0f,
        int sampleRadius = 2,
        string requestId = null,
        Action<DetectSquare3DVideoResponse> onSuccess = null,
        Action<string> onError = null)
    {
        // Reject overlapping video requests because they are expensive.
        if (_busy)
        {
            onError?.Invoke("[DetectSquare3DVideoClient] Busy - skipping.");
            yield break;
        }
        _busy = true;

        try
        {
            // Validate required metadata, RGB video, and depth sequence before upload.
            if (string.IsNullOrEmpty(sceneMetaJson))
            {
                onError?.Invoke("[DetectSquare3DVideoClient] scene_meta is empty.");
                yield break;
            }
            if (rgbVideoBytes == null || rgbVideoBytes.Length == 0)
            {
                onError?.Invoke("[DetectSquare3DVideoClient] rgbVideoBytes is empty.");
                yield break;
            }
            if ((depthNpzBytes == null || depthNpzBytes.Length == 0) && (depthZipBytes == null || depthZipBytes.Length == 0))
            {
                onError?.Invoke("[DetectSquare3DVideoClient] Provide depth_npz OR depth_zip.");
                yield break;
            }

            string url = $"{serverBaseUrl.TrimEnd('/')}{endpoint}";
            WWWForm form = new WWWForm();

            // Metadata gives the server camera calibration and pose information.
            form.AddField("scene_meta", sceneMetaJson);

            // Send either a NumPy depth archive or a zip of depth PNG frames.
            if (depthNpzBytes != null && depthNpzBytes.Length > 0)
                form.AddBinaryData("depth_npz", depthNpzBytes, "depth.npz", "application/octet-stream");
            else
                form.AddBinaryData("depth_zip", depthZipBytes, "depth.zip", "application/zip");

            // Send the RGB video that aligns with the depth sequence.
            form.AddBinaryData("rgb_video", rgbVideoBytes, "rgb.mp4", "video/mp4");

            // Add inference parameters.
            form.AddField("conf", conf.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("topk", topk.ToString());
            form.AddField("iou", iou.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("imgsz", imgsz.ToString());

            // Add video processing parameters.
            form.AddField("max_frames", maxFrames.ToString());
            form.AddField("every_n", everyN.ToString());

            // Add depth interpretation parameters.
            form.AddField("depth_is_mm", depthIsMm ? "true" : "false");
            form.AddField("depth_scale", depthScale.ToString(System.Globalization.CultureInfo.InvariantCulture));
            form.AddField("sample_radius", sampleRadius.ToString());

            if (!string.IsNullOrEmpty(requestId))
                form.AddField("request_id", requestId);

            using (UnityWebRequest www = UnityWebRequest.Post(url, form))
            {
                www.timeout = timeoutSeconds;
                Debug.Log($"[DetectSquare3DVideoClient] POST {url}");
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
                    string msg = $"[DetectSquare3DVideoClient] FAILED: {www.error}\nResponse: {www.downloadHandler?.text}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                string json = www.downloadHandler.text;
                Debug.Log($"[DetectSquare3DVideoClient] Response: {json}");

                // Parse the JSON response into Unity serializable data classes.
                DetectSquare3DVideoResponse resp = JsonUtility.FromJson<DetectSquare3DVideoResponse>(json);
                onSuccess?.Invoke(resp);
            }
        }
        finally
        {
            // Always clear the busy flag after the request completes or exits early.
            _busy = false;
        }
    }
}
