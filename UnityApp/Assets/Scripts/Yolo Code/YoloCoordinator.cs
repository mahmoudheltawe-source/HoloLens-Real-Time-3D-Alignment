using UnityEngine;

/*
This file coordinates the photo-based YOLO flow.
It stores the camera capture context from the photo step, parses the server JSON response,
and passes both pieces of information to YoloProjector for 3D projection.
*/
public class YoloCoordinator : MonoBehaviour
{
    // Projector that turns parsed detections into world-space markers and optional model alignment.
    [SerializeField] private YoloProjector projector;

    // Last camera context captured with the image that was sent to the server.
    private YoloProjector.CaptureContext lastCtx;

    // Store the camera matrices that belong to the most recent captured photo.
    public void SetCaptureContext(YoloProjector.CaptureContext ctx)
    {
        lastCtx = ctx;
    }

    // Parse the server response and project all detections using the saved capture context.
    public void OnYoloResponse(string responseText)
    {
        YoloResponse resp = JsonUtility.FromJson<YoloResponse>(responseText);
        projector.ProjectAll(resp, lastCtx);
    }
}
