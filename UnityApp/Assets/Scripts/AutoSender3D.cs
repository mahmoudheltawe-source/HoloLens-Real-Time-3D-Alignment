using System;
using System.Collections;
using System.IO;
using UnityEngine;

/*
This file implements an automatic 3D test sender for the Unity editor or a simple scene.
It can send one RGB image plus a depth PNG to the server's photo 3D endpoint, or send an
RGB video plus a depth zip to the server's video 3D endpoint.

The class is mainly for local testing:
- It reads scene metadata from a TextAsset.
- It optionally uploads scene raw data and a screenshot through SceneUploader.
- It reads test depth and video files from StreamingAssets.
- It calls DetectSquare3DClient or DetectSquare3DVideoClient depending on the selected mode.
*/
public class AutoSender3D : MonoBehaviour
{
    // Available 3D test flows.
    public enum DetectMode3D
    {
        DetectSquare3DPhoto,
        DetectSquare3DVideo
    }

    [Header("How often to run (seconds)")]
    // Seconds between automatic 3D send attempts.
    public float intervalSeconds = 5f;

    [Header("What to do")]
    // When true, send scene raw/meta/image data before running 3D detection.
    public bool uploadScene = false;

    // Selected 3D detection operation for each cycle.
    public DetectMode3D detectMode = DetectMode3D.DetectSquare3DPhoto;

    [Header("References (drag from Hierarchy)")]
    // Optional scene uploader used before the 3D detection request.
    public SceneUploader sceneUploader;

    // Client for one-photo RGB plus depth detection.
    public DetectSquare3DClient detect3DClient;

    // Client for RGB-video plus depth-sequence detection.
    public DetectSquare3DVideoClient detect3DVideoClient;

    [Header("Editor Test Inputs")]
    // Scene metadata must include camera intrinsics and camera-to-world data for 3D work.
    public TextAsset sceneMetaJsonFile;

    [Tooltip("If you can't capture real depth yet, put depth.png into Assets/StreamingAssets and write its filename here.")]
    // Depth PNG filename used by the photo mode.
    public string depthPngFromStreamingAssets = "depth.png";

    [Tooltip("RGB image to send in Editor mode (drag any Texture2D, e.g. bird). If empty, it captures a screenshot.")]
    // Optional RGB texture for photo mode. When empty, a screenshot is captured.
    public Texture rgbTestTexture;

    [Header("Optional: scene raw (if you already have it)")]
    // Optional raw scene file included when uploadScene is enabled.
    public TextAsset sceneRawFile;

    [Header("Optional: video test (only used when DetectMode3DVideo)")]
    // RGB video and depth zip filenames used by video mode.
    public string rgbVideoPathInStreamingAssets = "rgb.mp4";
    public string depthZipPathInStreamingAssets = "depth.zip";

    // Running coroutine for the repeated send loop.
    private Coroutine _loop;

    // Start the repeated 3D test loop when the component is enabled.
    void OnEnable()
    {
        _loop = StartCoroutine(LoopCoroutine());
    }

    // Stop the repeated test loop when the component is disabled.
    void OnDisable()
    {
        if (_loop != null) StopCoroutine(_loop);
        _loop = null;
    }

    // Loop forever and run one 3D request cycle at the configured interval.
    IEnumerator LoopCoroutine()
    {
        while (true)
        {
            yield return RunOnce();
            yield return new WaitForSeconds(Mathf.Max(0.1f, intervalSeconds));
        }
    }

    // Run one configured 3D request cycle.
    IEnumerator RunOnce()
    {
        // SceneUploader is only required when scene upload is enabled.
        if (sceneUploader == null && uploadScene)
        {
            Debug.LogError("[AutoSender3D] sceneUploader is null.");
            yield break;
        }

        // Scene metadata is required because 3D endpoints need camera calibration.
        string sceneMeta = sceneMetaJsonFile != null ? sceneMetaJsonFile.text : null;
        if (string.IsNullOrEmpty(sceneMeta))
        {
            Debug.LogError("[AutoSender3D] sceneMetaJsonFile is missing/empty.");
            yield break;
        }

        // Optionally upload scene raw data, metadata, and a snapshot for reference.
        if (uploadScene && sceneUploader != null)
        {
            byte[] raw = (sceneRawFile != null) ? sceneRawFile.bytes : null;

            Texture snapTex = rgbTestTexture != null ? rgbTestTexture : ScreenCapture.CaptureScreenshotAsTexture();
            byte[] snapJpg = TextureUtils.TextureToJpgBytes(snapTex, 90, 1024);
            if (rgbTestTexture == null) Destroy(snapTex);

            yield return sceneUploader.UploadSceneCoroutine(raw, sceneMeta, snapJpg,
                onSuccess: (resp) => Debug.Log("[AutoSender3D] Scene uploaded OK."),
                onError: (err) => Debug.LogError(err)
            );
        }

        if (detectMode == DetectMode3D.DetectSquare3DPhoto)
        {
            // Photo mode needs the photo 3D client.
            if (detect3DClient == null)
            {
                Debug.LogError("[AutoSender3D] detect3DClient is null.");
                yield break;
            }

            // Use the assigned texture or capture a screenshot for the RGB input.
            Texture rgb = rgbTestTexture != null ? rgbTestTexture : ScreenCapture.CaptureScreenshotAsTexture();

            // Load the matching depth PNG from StreamingAssets.
            byte[] depthBytes = LoadStreamingBytes(depthPngFromStreamingAssets);
            if (depthBytes == null || depthBytes.Length == 0)
            {
                Debug.LogError("[AutoSender3D] depth PNG bytes missing. Put depth.png into StreamingAssets or change filename.");
                if (rgbTestTexture == null) Destroy(rgb);
                yield break;
            }

            // Send the photo 3D request and log the number of returned objects.
            yield return detect3DClient.PostDetectSquare3D(
                sceneMetaJson: sceneMeta,
                rgbTexture: rgb,
                depthPngBytes: depthBytes,
                conf: 0.25f,
                topk: 2,
                iou: 0.5f,
                imgsz: 0,
                depthIsMm: true,
                depthScale: 1.0f,
                sampleRadius: 2,
                requestId: "auto3d_photo",
                onSuccess: (resp) =>
                {
                    Debug.Log($"[AutoSender3D] 3D PHOTO OK. objects={(resp.objects != null ? resp.objects.Length : 0)}");
                },
                onError: (err) => Debug.LogError(err)
            );

            // Destroy temporary screenshots so editor memory does not keep growing.
            if (rgbTestTexture == null) Destroy(rgb);
        }
        else
        {
            // Video mode needs the video 3D client.
            if (detect3DVideoClient == null)
            {
                Debug.LogError("[AutoSender3D] detect3DVideoClient is null.");
                yield break;
            }

            // Load RGB video and depth sequence bytes from StreamingAssets.
            byte[] rgbVideo = LoadStreamingBytes(rgbVideoPathInStreamingAssets);
            byte[] depthZip = LoadStreamingBytes(depthZipPathInStreamingAssets);

            if (rgbVideo == null || rgbVideo.Length == 0)
            {
                Debug.LogError("[AutoSender3D] rgb.mp4 missing in StreamingAssets.");
                yield break;
            }
            if (depthZip == null || depthZip.Length == 0)
            {
                Debug.LogError("[AutoSender3D] depth.zip missing in StreamingAssets (or use NPZ).");
                yield break;
            }

            // Send the video 3D request and log the number of processed frames.
            yield return detect3DVideoClient.PostDetectSquare3DVideo(
                sceneMetaJson: sceneMeta,
                rgbVideoBytes: rgbVideo,
                depthZipBytes: depthZip,
                conf: 0.25f,
                topk: 2,
                iou: 0.5f,
                imgsz: 0,
                maxFrames: 120,
                everyN: 1,
                depthIsMm: true,
                depthScale: 1.0f,
                sampleRadius: 2,
                requestId: "auto3d_video",
                onSuccess: (resp) =>
                {
                    Debug.Log($"[AutoSender3D] 3D VIDEO OK. frames={(resp.frames != null ? resp.frames.Length : 0)}");
                },
                onError: (err) => Debug.LogError(err)
            );
        }
    }

    // Load a binary test file from StreamingAssets for editor and desktop targets.
    private static byte[] LoadStreamingBytes(string filename)
    {
        if (string.IsNullOrEmpty(filename)) return null;
        string path = Path.Combine(Application.streamingAssetsPath, filename);

#if UNITY_ANDROID && !UNITY_EDITOR
        // Android packages StreamingAssets differently, so this desktop helper does not read it directly.
        return null;
#else
        // Return null with a warning when the requested test file is not present.
        if (!File.Exists(path))
        {
            Debug.LogWarning($"[AutoSender3D] StreamingAssets file not found: {path}");
            return null;
        }
        return File.ReadAllBytes(path);
#endif
    }
}
