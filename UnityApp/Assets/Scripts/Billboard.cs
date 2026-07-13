using UnityEngine;

/*
This file contains a simple billboard component.
Attach it to a label or marker so the object always rotates to face the main camera.
It is useful for detection labels in AR because text stays readable as the user moves.
*/
public class BillboardToCamera : MonoBehaviour
{
    // LateUpdate runs after normal Update calls so the label follows the final camera pose for the frame.
    void LateUpdate()
    {
        // Use the active main camera as the viewer that the label should face.
        var cam = Camera.main;
        if (cam == null) return;

        // Point the object's forward axis away from the camera so its front side faces the user.
        transform.forward = (transform.position - cam.transform.position).normalized;
    }
}
