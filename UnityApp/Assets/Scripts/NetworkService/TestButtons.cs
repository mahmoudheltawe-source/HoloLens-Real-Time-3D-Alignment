using UnityEngine;

/*
This file provides simple inspector-callable methods for testing server communication.
UI buttons can call these methods to upload a scene or run one detection request from
assigned test assets.
*/
public class TestButtons : MonoBehaviour
{
    [Header("References")]
    // Scene uploader used by SendSceneOnce.
    public SceneUploader sceneUploader;

    // Detection client used by DetectSquareOnce and DetectShapeOnce.
    public DetectClient detectClient;

    [Header("Fake/Test Inputs (Editor)")]
    // Optional raw scene file used for scene upload testing.
    public TextAsset rawFile;

    // Optional scene metadata file used for scene upload testing.
    public TextAsset metaFile;

    // Optional image used for scene upload and detection testing.
    public Texture2D testImage;

    // Upload the assigned test scene data one time.
    public void SendSceneOnce()
    {
        if (sceneUploader == null) { Debug.LogError("sceneUploader missing"); return; }

        // Prepare optional raw, metadata, and image payloads.
        byte[] raw = rawFile != null ? rawFile.bytes : null;
        string meta = metaFile != null ? metaFile.text : null;
        byte[] jpg = testImage != null ? TextureUtils.EncodeToJpgSafe(testImage, 90) : null;

        sceneUploader.UploadScene(raw, meta, jpg);
    }

    // Run one bounding-box detection request with the assigned test image.
    public void DetectSquareOnce()
    {
        if (detectClient == null) { Debug.LogError("detectClient missing"); return; }
        detectClient.DetectSquare(testImage);
    }

    // Run one segmentation detection request with the assigned test image.
    public void DetectShapeOnce()
    {
        if (detectClient == null) { Debug.LogError("detectClient missing"); return; }
        detectClient.DetectShape(testImage);
    }
}
