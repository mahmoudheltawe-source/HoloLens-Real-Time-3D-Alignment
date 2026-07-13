using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Windows.WebCam;

/*
This file captures one photo with the HoloLens photo-video camera.
It records the camera matrices that belong to the photo, converts the image to JPG,
saves a local copy for debugging, sends the capture context to YoloCoordinator, and
passes the JPG bytes to PhotoUploader.
*/
public class PhotoCaptureManager : MonoBehaviour
{
    // Unity photo capture object used for the active camera session.
    private PhotoCapture photoCaptureObject = null;

    // Chosen camera resolution for the current photo session.
    private Resolution cameraResolution;

    // Coordinator receives camera matrices so detections can be projected into world space.
    [SerializeField] private YoloCoordinator coordinator;

    // Uploader sends the captured JPG bytes to the server.
    [SerializeField] private PhotoUploader uploader;

    [Header("Encoding")]
    // JPEG quality used for the captured image.
    [SerializeField] private int jpgQuality = 90;

    // Maximum image dimension used when encoding the JPG.
    [SerializeField] private int maxDim = 1024;

    // Start an asynchronous photo capture session.
    public void CapturePhoto()
    {
        PhotoCapture.CreateAsync(false, OnPhotoCaptureCreated);
    }

    // Configure camera resolution and begin photo mode after Unity creates the capture object.
    private void OnPhotoCaptureCreated(PhotoCapture captureObject)
    {
        photoCaptureObject = captureObject;

        // Pick the largest supported resolution for the photo.
        cameraResolution = PhotoCapture.SupportedResolutions
            .OrderByDescending(res => res.width * res.height)
            .First();

        // Request a BGRA image without hologram rendering.
        CameraParameters c = new CameraParameters
        {
            hologramOpacity = 0.0f,
            cameraResolutionWidth = cameraResolution.width,
            cameraResolutionHeight = cameraResolution.height,
            pixelFormat = CapturePixelFormat.BGRA32
        };

        photoCaptureObject.StartPhotoModeAsync(c, OnPhotoModeStarted);
    }

    // Capture the photo once photo mode is ready.
    private void OnPhotoModeStarted(PhotoCapture.PhotoCaptureResult result)
    {
        if (!result.success)
        {
            Debug.LogError("[PhotoCaptureManager] Unable to start photo mode!");
            Cleanup();
            return;
        }

        photoCaptureObject.TakePhotoAsync(OnCapturedPhotoToMemory);
    }

    // Convert the captured frame into matrices, JPG bytes, and an upload request.
    private void OnCapturedPhotoToMemory(PhotoCapture.PhotoCaptureResult result, PhotoCaptureFrame frame)
    {
        if (!result.success)
        {
            Debug.LogError("[PhotoCaptureManager] Failed to capture photo to memory");
            StopAndCleanup();
            return;
        }

        // Camera-to-world matrix places image rays into Unity world space.
        if (!frame.TryGetCameraToWorldMatrix(out Matrix4x4 cameraToWorld))
        {
            Debug.LogError("[PhotoCaptureManager] TryGetCameraToWorldMatrix failed");
            StopAndCleanup();
            return;
        }

        // Projection matrix reconstructs rays from image coordinates.
        if (!frame.TryGetProjectionMatrix(out Matrix4x4 projection))
        {
            Debug.LogError("[PhotoCaptureManager] TryGetProjectionMatrix failed");
            StopAndCleanup();
            return;
        }

        // Send capture matrices to the coordinator before the server response returns.
        var ctx = new YoloProjector.CaptureContext
        {
            width = cameraResolution.width,
            height = cameraResolution.height,
            cameraToWorld = cameraToWorld,
            projection = projection
        };

        if (coordinator != null) coordinator.SetCaptureContext(ctx);

        // Copy camera pixels into a Texture2D for encoding.
        Texture2D tex = new Texture2D(cameraResolution.width, cameraResolution.height, TextureFormat.BGRA32, false);
        frame.UploadImageDataToTexture(tex);

        // Encode with the shared texture helper so large images can be downscaled.
        byte[] jpg = TextureUtils.TextureToJpgBytes(tex, jpgQuality, maxDim);
        Destroy(tex);

        if (jpg == null || jpg.Length == 0)
        {
            Debug.LogError("[PhotoCaptureManager] Failed to encode JPG.");
            StopAndCleanup();
            return;
        }

        // Save a copy locally to make capture debugging easier.
        string filename = $"Captured_{Time.time:F3}.jpg";
        string path = Path.Combine(Application.persistentDataPath, filename);
        File.WriteAllBytes(path, jpg);
        Debug.Log($"[PhotoCaptureManager] Saved: {path} bytes={jpg.Length}");

        // Send the JPG to the upload workflow when an uploader is assigned.
        if (uploader != null) uploader.Upload(jpg, path);

        StopAndCleanup();
    }

    // Stop photo mode before releasing the capture object.
    private void StopAndCleanup()
    {
        if (photoCaptureObject != null)
            photoCaptureObject.StopPhotoModeAsync(_ => Cleanup());
        else
            Cleanup();
    }

    // Dispose the Unity capture object and clear the reference.
    private void Cleanup()
    {
        if (photoCaptureObject != null)
        {
            photoCaptureObject.Dispose();
            photoCaptureObject = null;
        }
        Debug.Log("[PhotoCaptureManager] Cleaned up.");
    }
}
