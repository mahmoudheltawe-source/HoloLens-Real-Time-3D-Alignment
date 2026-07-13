using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file uploads an MP4 video to the Python server's /detect_shape_video endpoint.
The server processes selected frames, writes an annotated output video, and returns
JSON containing saved output URLs.
*/
public class DetectVideoClient : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // Video processing can take time, so this timeout is longer than photo detection.
    [SerializeField] private int timeoutSeconds = 300;

    [Header("Endpoint")]
    // Endpoint path for video segmentation.
    [SerializeField] private string detectShapeVideoEndpoint = "/detect_shape_video";

    [Serializable]
    // Saved video and JSON paths returned by the server.
    public class VideoOutput
    {
        public string input_video;
        public string annotated_video;
        public string json;

        public string input_video_url;
        public string annotated_video_url;
        public string json_url;
    }

    [Serializable]
    // Parsed JSON response from /detect_shape_video.
    public class DetectShapeVideoResponse
    {
        public bool ok;
        public string request_id;
        public VideoOutput output;
    }

    // Upload one MP4 video and parse the server response.
    public IEnumerator DetectShapeVideoCoroutine(
        byte[] mp4Bytes,
        string requestId,
        int maxFrames,
        int everyN,
        float conf,
        float iou,
        int imgsz,
        Action<DetectShapeVideoResponse> onSuccess,
        Action<string> onError
    )
    {
        // The server requires non-empty video bytes.
        if (mp4Bytes == null || mp4Bytes.Length == 0)
        {
            onError?.Invoke("[DetectVideoClient] Empty video bytes.");
            yield break;
        }

        // Build the endpoint URL and multipart form.
        string url = serverBaseUrl.TrimEnd('/') + detectShapeVideoEndpoint;

        WWWForm form = new WWWForm();
        form.AddBinaryData("file", mp4Bytes, "input.mp4", "video/mp4");
        form.AddField("request_id", requestId ?? "");
        form.AddField("max_frames", Mathf.Max(1, maxFrames).ToString());
        form.AddField("every_n", Mathf.Max(1, everyN).ToString());
        form.AddField("conf", conf.ToString(System.Globalization.CultureInfo.InvariantCulture));
        form.AddField("iou", iou.ToString(System.Globalization.CultureInfo.InvariantCulture));
        form.AddField("imgsz", Mathf.Max(64, imgsz).ToString());

        using (UnityWebRequest req = UnityWebRequest.Post(url, form))
        {
            req.timeout = timeoutSeconds;

#if UNITY_2020_2_OR_NEWER
            // Modern Unity uses SendWebRequest for asynchronous requests.
            yield return req.SendWebRequest();
#else
            // Earlier Unity versions use Send for the same operation.
            yield return req.Send();
#endif

            bool ok =
#if UNITY_2020_2_OR_NEWER
                req.result == UnityWebRequest.Result.Success;
#else
                !req.isNetworkError && !req.isHttpError;
#endif

            // Capture the response body once so success and error handling can reuse it.
            string body = req.downloadHandler != null ? req.downloadHandler.text : "";

            if (!ok)
            {
                onError?.Invoke($"[DetectVideoClient] HTTP ERROR: {req.responseCode}\n{req.error}\n{body}");
                yield break;
            }

            if (string.IsNullOrWhiteSpace(body))
            {
                onError?.Invoke("[DetectVideoClient] Empty JSON response.");
                yield break;
            }

            try
            {
                // Parse the response and deliver it to the caller.
                var resp = JsonUtility.FromJson<DetectShapeVideoResponse>(body);
                if (resp == null)
                {
                    onError?.Invoke("[DetectVideoClient] Failed parsing JSON (resp=null). Raw:\n" + body);
                    yield break;
                }
                onSuccess?.Invoke(resp);
            }
            catch (Exception e)
            {
                onError?.Invoke("[DetectVideoClient] JSON parse exception: " + e + "\nRaw:\n" + body);
            }
        }
    }
}
