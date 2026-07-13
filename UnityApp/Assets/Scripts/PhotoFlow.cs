#if false

using UnityEngine;

/*
This file contains a disabled prototype that connected photo capture directly to upload.
The #if false wrapper means Unity does not compile this class right now.
*/
public class PhotoFlow : MonoBehaviour
{
    // Component responsible for capturing a photo from the device camera.
    [SerializeField] private PhotoCaptureManager captureManager;

    // Component responsible for sending the captured photo to the server.
    [SerializeField] private PhotoUploader uploader;

    // Wire the photo-captured event to the upload function when this prototype is enabled.
    private void Awake()
    {
        captureManager.OnPhotoCaptured += uploader.Upload;
    }

    // Start the capture flow from a UI button or another script.
    public void CaptureAndUpload()
    {
        captureManager.CapturePhoto();
    }
}
#endif
