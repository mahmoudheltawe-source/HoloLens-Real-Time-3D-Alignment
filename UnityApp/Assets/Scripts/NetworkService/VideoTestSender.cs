using System;
using System.Collections;
using System.IO;
using UnityEngine;

/*
This file is an editor-friendly test driver for /detect_shape_video.
It reads an MP4 from an absolute path or from StreamingAssets, sends it through DetectVideoClient,
and opens the annotated video URL when the server returns a saved result.
*/
public class VideoTestSender : MonoBehaviour
{
    // Client that performs the actual video upload request.
    [SerializeField] private DetectVideoClient videoClient;

    [Header("Video source")]
    [Tooltip("If this is NOT an absolute path, it is treated as a filename inside StreamingAssets (e.g. chickens.mp4).")]
    // Path or filename of the test MP4.
    [SerializeField] private string videoPathOrFileName = "1508541-hd_1920_1080_25fps.mp4";

    [Tooltip("If enabled, it will send automatically when you press Play.")]
    // When true, send the test video during Start.
    [SerializeField] private bool sendOnStart = true;

    [Header("Server params")]
    // Maximum number of frames the server should process.
    public int maxFrames = 120;

    // Process every Nth frame on the server.
    public int everyN = 3;

    // Detection confidence threshold sent to the server.
    public float conf = 0.15f;

    // Detection IoU threshold sent to the server.
    public float iou = 0.5f;

    // YOLO image size sent to the server.
    public int imgsz = 640;

    // Optionally send the video automatically when the scene starts.
    private void Start()
    {
        if (sendOnStart)
            StartCoroutine(SendOnce());
    }

    [ContextMenu("Send Test Video (Manual)")]
    // Manual context-menu entry for sending the test video on demand.
    public void SendManual()
    {
        StartCoroutine(SendOnce());
    }

    // Load the video bytes, send them to the server, and handle the response.
    private IEnumerator SendOnce()
    {
        if (videoClient == null)
        {
            Debug.LogError("[VideoTestSender] videoClient is not assigned.");
            yield break;
        }

        // Resolve either an absolute path or a StreamingAssets filename.
        string path = ResolvePath(videoPathOrFileName);

        if (!File.Exists(path))
        {
            Debug.LogError("[VideoTestSender] Video path not found:\n" + path +
                           "\nTip: Put the mp4 in Assets/StreamingAssets and write only the filename, e.g. chickens.mp4");
            yield break;
        }

        // Read the MP4 and create a request id for server output files.
        byte[] bytes = File.ReadAllBytes(path);
        string rid = "vid_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff");

        Debug.Log($"[VideoTestSender] Sending video: {path}  bytes={bytes.Length}  rid={rid}");

        // Send the request and open the annotated video when available.
        yield return StartCoroutine(videoClient.DetectShapeVideoCoroutine(
            bytes, rid, maxFrames, everyN, conf, iou, imgsz,
            onSuccess: (resp) =>
            {
                Debug.Log("[VideoTestSender] VIDEO OK. annotated_video_url=" + resp.output.annotated_video_url);
                if (!string.IsNullOrEmpty(resp.output.annotated_video_url))
                    Application.OpenURL(videoClient.gameObject.GetComponent<DetectVideoClient>() != null
                        ? ("http://127.0.0.1:8000" + resp.output.annotated_video_url)
                        : resp.output.annotated_video_url);
            },
            onError: (err) => Debug.LogError("[VideoTestSender] " + err)
        ));
    }

    // Resolve an absolute path directly, otherwise resolve the file inside StreamingAssets.
    private string ResolvePath(string input)
    {
        if (string.IsNullOrWhiteSpace(input))
            return "";

        if (Path.IsPathRooted(input))
            return input;

        return Path.Combine(Application.streamingAssetsPath, input);
    }
}
