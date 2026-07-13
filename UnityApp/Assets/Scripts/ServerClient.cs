using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

/*
This file provides a small reusable HTTP client for multipart requests.
Other Unity scripts can give it an endpoint, form, timeout, and callbacks instead of
duplicating UnityWebRequest setup code.
*/
public class ServerClient : MonoBehaviour
{
    [Header("Server")]
    // Base URL of the Python FastAPI server.
    public string serverBaseUrl = "http://127.0.0.1:8000";

    [Header("Timeouts")]
    // Timeout for scene upload requests.
    public int timeoutSecondsScene = 30;

    // Timeout for detection requests, which can take longer because YOLO inference runs on the server.
    public int timeoutSecondsDetect = 120;

    // Send a multipart POST request and report the response through callbacks.
    public IEnumerator PostMultipart(
        string endpoint,
        WWWForm form,
        int timeoutSeconds,
        Action<string> onSuccess,
        Action<string, string> onError
    )
    {
        // Combine the base URL and endpoint without double slashes.
        string url = serverBaseUrl.TrimEnd('/') + endpoint;

        using (UnityWebRequest req = UnityWebRequest.Post(url, form))
        {
            // Apply the caller-provided timeout before starting the request.
            req.timeout = timeoutSeconds;

            Debug.Log($"[ServerClient] POST {endpoint} -> {url}");
            yield return req.SendWebRequest();

#if UNITY_2020_1_OR_NEWER
            // Modern Unity exposes request status through the result enum.
            bool ok = (req.result == UnityWebRequest.Result.Success);
#else
            // Earlier Unity versions expose network and HTTP errors as separate booleans.
            bool ok = !(req.isNetworkError || req.isHttpError);
#endif

            if (!ok)
            {
                // Include the server response body because FastAPI often explains validation errors there.
                string body = req.downloadHandler != null ? req.downloadHandler.text : "";
                onError?.Invoke(req.error, body);
            }
            else
            {
                // Return the response text to the caller for JSON parsing.
                string body = req.downloadHandler != null ? req.downloadHandler.text : "";
                onSuccess?.Invoke(body);
            }
        }
    }
}
