using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file uploads optional scene data to the Python server's /scene endpoint.
It can send raw scene bytes, metadata JSON, and a screenshot in one multipart request.
The server stores these files for debugging and returns saved-file URLs.
*/
public class SceneUploader : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    [SerializeField] private string serverBaseUrl = "http://127.0.0.1:8000";

    // Timeout for scene upload requests.
    [SerializeField] private int timeoutSeconds = 30;

    // Prevents overlapping scene uploads from this component.
    private bool _busy;

    // Convenience method for callers that do not need custom callbacks.
    public void UploadScene(byte[] rawSceneBytes, string metaJson, byte[] screenshotBytes)
    {
        StartCoroutine(UploadSceneCoroutine(rawSceneBytes, metaJson, screenshotBytes, null, Debug.LogError));
    }

    // Upload one scene payload to /scene.
    public IEnumerator UploadSceneCoroutine(
        byte[] rawSceneBytes,
        string metaJson,
        byte[] screenshotBytes,
        Action<string> onSuccess,
        Action<string> onError)
    {
        // Skip overlapping uploads so scene files do not race each other.
        if (_busy)
        {
            onError?.Invoke("[SceneUploader] Busy - skipping this upload.");
            yield break;
        }

        _busy = true;

        try
        {
            // Build the server URL and multipart form.
            string url = $"{serverBaseUrl}/scene";
            WWWForm form = new WWWForm();

            // Add raw scene bytes when available.
            if (rawSceneBytes != null && rawSceneBytes.Length > 0)
                form.AddBinaryData("scene_raw", rawSceneBytes, "scene.su", "application/octet-stream");

            // Add scene metadata when available.
            if (!string.IsNullOrEmpty(metaJson))
                form.AddField("scene_meta", metaJson);

            // Add an optional screenshot when available.
            if (screenshotBytes != null && screenshotBytes.Length > 0)
                form.AddBinaryData("scene_image", screenshotBytes, "scene.jpg", "image/jpeg");

            using (UnityWebRequest www = UnityWebRequest.Post(url, form))
            {
                www.timeout = timeoutSeconds;

                Debug.Log($"[SceneUploader] POST {url}");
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
                    string msg = $"[SceneUploader] FAILED: {www.error}\nResponse: {www.downloadHandler?.text}";
                    Debug.LogError(msg);
                    onError?.Invoke(msg);
                    yield break;
                }

                // Return the server response to callers that want to inspect saved paths.
                string resp = www.downloadHandler.text;
                Debug.Log($"[SceneUploader] Upload success: {resp}");
                onSuccess?.Invoke(resp);
            }
        }
        finally
        {
            // Always release the busy flag after the request finishes or exits early.
            _busy = false;
        }
    }

    // Expose the configured base URL to helper scripts.
    public string ServerBaseUrl => serverBaseUrl;
}
