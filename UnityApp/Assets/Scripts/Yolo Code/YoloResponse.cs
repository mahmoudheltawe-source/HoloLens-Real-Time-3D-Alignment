using System;

/*
This file defines the serializable response models used by the photo-based YOLO HTTP workflow.
Unity JsonUtility uses these classes to parse server JSON for images, saved files,
detections, bounding boxes, and segmentation outline points.
*/
[Serializable]
public class YoloResponse
{
    // Request id sent by Unity and echoed by the server.
    public string request_id;

    // Size of the image that the server processed.
    public ImageInfo image;

    // Confidence threshold used by the server for this response.
    public float conf_threshold;

    // All detections returned for the image.
    public Detection[] detections;

    // Saved output paths or URLs returned by the server.
    public SavedFiles saved;

    // Optional warning text returned by the server.
    public string warning;
}

[Serializable]
// Image size block from the server response.
public class ImageInfo
{
    // Processed image width in pixels.
    public int width;

    // Processed image height in pixels.
    public int height;
}

[Serializable]
// Output file fields returned by the server.
public class SavedFiles
{
    // Local or relative path to the original image.
    public string orig;

    // Local or relative path to the bounding-box image.
    public string bbox;

    // Local or relative path to the annotated bounding-box image.
    public string anno_bbox;

    // Local or relative path to the outline image.
    public string outline;

    // Local or relative path to the JSON response.
    public string json;

    // URL to the original image served by the Python server.
    public string orig_url;

    // URL to the bounding-box image served by the Python server.
    public string bbox_url;

    // URL to the annotated bounding-box image served by the Python server.
    public string anno_bbox_url;

    // URL to the outline image served by the Python server.
    public string outline_url;

    // URL to the JSON response served by the Python server.
    public string json_url;
}

[Serializable]
// One detected object with class, confidence, box, and optional segmentation outline.
public class Detection
{
    // Human-readable class name.
    public string label;

    // Numeric model class id.
    public int class_id;

    // Detection confidence score.
    public float confidence;

    // Normalized bounding box in center x, center y, width, height form.
    public BBoxNorm bbox_norm_xywh;

    // Pixel bounding box in center x, center y, width, height form.
    public BBoxPx bbox_px_xywh;

    // Normalized segmentation outline points for /detect_shape.
    public SegPoint[] outline_norm_xy;

    // Pixel segmentation outline points for /detect_shape.
    public SegPoint[] outline_px_xy;
}

[Serializable]
// Normalized bounding box values from 0 to 1.
public class BBoxNorm
{
    // Center x, center y, width, and height.
    public float cx, cy, w, h;
}

[Serializable]
// Pixel bounding box values.
public class BBoxPx
{
    // Center x, center y, width, and height.
    public float cx, cy, w, h;
}

[Serializable]
// One 2D point in either normalized or pixel coordinates.
public struct SegPoint
{
    // Horizontal coordinate.
    public float x;

    // Vertical coordinate.
    public float y;
}
