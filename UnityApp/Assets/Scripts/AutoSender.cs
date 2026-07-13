using System.Collections;
using UnityEngine;

/*
This file implements an automatic 2D test sender for the Unity editor or a simple scene.
It can optionally upload scene data, capture or use a test image, and call the server's
2D detection endpoints on a repeating interval.

The active class does three things:
- It prepares optional scene files and one JPG image.
- It sends scene data through SceneUploader when uploadScene is enabled.
- It sends the JPG through DetectClient using either square detection or shape segmentation.
*/
public class AutoSender : MonoBehaviour
{
    // Detection mode decides which server endpoint is called after the optional scene upload.
    public enum DetectMode
    {
        None,
        DetectSquare,
        DetectShape
    }

    [Header("How often to run (seconds)")]
    // Seconds between automatic send attempts.
    public float intervalSeconds = 5f;

    [Header("What to do")]
    // When true, the script sends scene data before running detection.
    public bool uploadScene = true;

    // Selected 2D detection operation for each cycle.
    public DetectMode detectMode = DetectMode.DetectShape;

    [Header("References (drag from Hierarchy)")]
    // SceneUploader sends raw scene, metadata, and image data to the /scene endpoint.
    public SceneUploader sceneUploader;

    // DetectClient sends the test image to the selected 2D detection endpoint.
    public DetectClient detectClient;

    [Header("Optional Test Inputs (Editor)")]
    // Optional raw scene file to include in the scene upload.
    public TextAsset sceneRawFile;

    // Optional scene metadata JSON or text to include in the scene upload.
    public TextAsset sceneMetaJsonFile;

    // Optional test image. When this is empty, the current Game view is captured.
    public Texture2D testImage;

    [Header("JPG Settings")]
    // JPEG quality used when encoding the test image.
    [Range(10, 100)] public int jpgQuality = 90;

    [Tooltip("0 = no downscale. Recommended: 1024 or 720 for speed.")]
    // Maximum encoded image dimension. Lower values reduce upload and inference time.
    public int maxDim = 1024;

    // Prevents starting the loop more than once.
    private bool _running;

    // Start begins the repeating coroutine when the component becomes active.
    private void Start()
    {
        if (!_running)
            StartCoroutine(MainLoop());
    }

    // MainLoop repeats one send cycle, then waits before sending again.
    private IEnumerator MainLoop()
    {
        _running = true;

        while (true)
        {
            yield return RunOnce();
            yield return new WaitForSeconds(intervalSeconds);
        }
    }

    // RunOnce prepares inputs, uploads the optional scene, and runs the selected detector.
    private IEnumerator RunOnce()
    {
        // A scene uploader is required because the script can upload scene data.
        if (sceneUploader == null)
        {
            Debug.LogWarning("[AutoSender] sceneUploader is null (drag NetworkManager that has SceneUploader).");
            yield break;
        }

        // A detection client is required only when a detection mode is enabled.
        if (detectMode != DetectMode.None && detectClient == null)
        {
            Debug.LogWarning("[AutoSender] detectClient is null (drag NetworkManager that has DetectClient).");
            yield break;
        }

        // Prepare optional scene payloads from assigned TextAssets.
        byte[] rawBytes = (sceneRawFile != null) ? sceneRawFile.bytes : null;
        string metaJson = (sceneMetaJsonFile != null) ? sceneMetaJsonFile.text : null;

        // Use the assigned test image or capture the Game view when no image is assigned.
        byte[] jpgBytes = null;
        if (testImage != null)
            jpgBytes = TextureUtils.TextureToJpgBytes(testImage, jpgQuality, maxDim);
        else
            jpgBytes = TextureUtils.CaptureGameViewJpgBytes(jpgQuality, maxDim);

        // Stop early when there is no valid JPG to send.
        if (jpgBytes == null || jpgBytes.Length == 0)
        {
            Debug.LogError("[AutoSender] jpgBytes is empty. Provide Test Image or ensure Game view capture works.");
            yield break;
        }

        // Request id makes the server output filenames easier to connect to this send cycle.
        string requestId = System.DateTime.Now.ToString("HHmmss_fff");

        // Upload scene data first when the test cycle is configured to do so.
        if (uploadScene)
        {
            yield return sceneUploader.UploadSceneCoroutine(
                rawBytes, metaJson, jpgBytes,
                onSuccess: _ => { },
                onError: err => Debug.LogError(err)
            );
        }

        // Run the selected 2D detector and report the number of detections.
        if (detectMode != DetectMode.None)
        {
            DetectClient.DetectResponse last = null;

            IEnumerator routine =
                (detectMode == DetectMode.DetectSquare)
                    ? detectClient.DetectSquareCoroutine(jpgBytes, requestId, r => last = r, err => Debug.LogError(err))
                    : detectClient.DetectShapeCoroutine(jpgBytes, requestId, r => last = r, err => Debug.LogError(err));

            yield return routine;

            int n = (last?.detections?.Length ?? 0);
            Debug.Log($"[AutoSender] Detect done. detections={n}");

            if (n == 0)
            {
                Debug.LogWarning("[AutoSender] No detections. This usually means: model found nothing OR image bytes were wrong OR threshold too high.");
            }
        }
    }
}
