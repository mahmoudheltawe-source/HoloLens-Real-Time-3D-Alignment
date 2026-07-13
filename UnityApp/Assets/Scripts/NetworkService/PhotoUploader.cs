using System;
using System.Collections;
using System.Globalization;
using UnityEngine;
using UnityEngine.Networking;

/*
This file uploads a captured JPG photo to the Python server.
It chooses either /detect_shape or /detect_square, sends the image with a request id and
confidence threshold, and optionally forwards the raw JSON response to YoloCoordinator.
*/
public class PhotoUploader : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // True sends to /detect_shape; false sends to /detect_square.
    [SerializeField] private bool useDetectShape = true;

    // Confidence value sent as a form field for the server.
    [SerializeField] private float confThreshold = 0.25f;

    // Timeout for the upload and inference request.
    [SerializeField] private int timeoutSeconds = 60;

    // When true, add a request id so saved server files are traceable.
    [SerializeField] private bool sendRequestId = true;

    [Header("Optional callback")]
    // Coordinator receives the server response for projection into Unity world space.
    [SerializeField] private YoloCoordinator coordinator;

    // Upload overload used by callers that only have image bytes.
    public void Upload(byte[] imageBytes)
    {
        Upload(imageBytes, null);
    }

    // Upload overload used by PhotoCaptureManager when it also has a local saved path.
    public void Upload(byte[] imageBytes, string localFilePath)
    {
        StartCoroutine(UploadCoroutine(imageBytes, localFilePath));
    }

    // Build the multipart request, send it, and dispatch the response.
    private IEnumerator UploadCoroutine(byte[] imageBytes, string localFilePath)
    {
        // The server requires non-empty image bytes.
        if (imageBytes == null || imageBytes.Length == 0)
        {
            Debug.LogError("[PhotoUploader] imageBytes is null or empty.");
            yield break;
        }

        // Choose the server endpoint based on inspector settings.
        string endpoint = useDetectShape ? "/detect_shape" : "/detect_square";
        string url = $"{serverBaseUrl.TrimEnd('/')}{endpoint}";

        // Build the form fields expected by FastAPI.
        WWWForm form = new WWWForm();
        form.AddBinaryData("file", imageBytes, "hololens_photo.jpg", "image/jpeg");

        if (sendRequestId)
        {
            string rid = SystemInfo.deviceUniqueIdentifier + "_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff");
            form.AddField("request_id", rid);
        }

        // Send confidence using invariant formatting so decimal points are stable across locales.
        form.AddField("conf_threshold", confThreshold.ToString(CultureInfo.InvariantCulture));

        using (UnityWebRequest www = UnityWebRequest.Post(url, form))
        {
            www.timeout = timeoutSeconds;

            Debug.Log($"[PhotoUploader] POST {url} (bytes={imageBytes.Length})");
            yield return www.SendWebRequest();

            if (www.result != UnityWebRequest.Result.Success)
            {
                Debug.LogError($"[PhotoUploader] Upload failed: {www.error}\nResponse: {www.downloadHandler?.text}");
                yield break;
            }

            // Keep the raw JSON because the coordinator has its own response model.
            string json = www.downloadHandler.text;
            Debug.Log($"[PhotoUploader] Upload success. localFilePath={localFilePath}\n{json}");

            if (coordinator != null)
                coordinator.OnYoloResponse(json);
        }
    }
}
