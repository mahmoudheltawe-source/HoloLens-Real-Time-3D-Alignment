// LiveOverlayRenderer.cs
using System;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

/*
This file renders live 2D segmentation outlines and labels on a Unity UI canvas.
It converts normalized server outline coordinates into positions inside the displayed video rect,
reuses UI line segments per tracked object, and hides visuals that were not used this frame.
*/
public class LiveOverlayRenderer : MonoBehaviour
{
    // This component draws 2D segmentation outlines and labels on a Unity UI canvas.
    [Header("References")]
    [Tooltip("Parent for overlay visuals (must be on same Canvas as the video).")]
    public RectTransform overlayRoot;

    [Tooltip("The RectTransform that actually displays the video (RawImage.rectTransform).")]
    public RectTransform videoRect;

    [Header("Style")]
    [Min(1f)] public float lineThickness = 8f;
    public TMP_FontAsset labelFont;
    [Min(8)] public int labelFontSize = 42;
    public bool showLabels = true;
    public bool showLabelBackground = true;
    public Color labelTextColor = Color.white;
    public Color labelBackgroundColor = new Color(0f, 0f, 0f, 0.75f);
    public Vector2 labelPadding = new Vector2(12f, 7f);

    [Tooltip("If server uses image coords with origin TOP-LEFT (OpenCV), keep this TRUE.")]
    public bool flipY = true;

    [Header("Coordinate Mapping")]
    [Tooltip("Keep the overlay mapped to the actual camera image area when the UI rect is wider or taller than the source frame.")]
    public bool fitSourceAspectInsideVideoRect = true;

    [Tooltip("Small manual correction for normalized outline scale. Use only for final headset calibration.")]
    public Vector2 normalizedScale = Vector2.one;

    [Tooltip("Small manual correction for normalized outline position. Use only for final headset calibration.")]
    public Vector2 normalizedOffset = Vector2.zero;

    [Serializable]
    public class Detection
    {
        // Detection is the small UI-only shape produced from server results.
        public int id;
        public string label;
        public float conf;
        public float[] outlineNormXY; // [x0,y0,x1,y1,...] normalized 0..1
    }

    private class OutlineVisual
    {
        // OutlineVisual owns the reusable UI objects for one tracked detection.
        public GameObject root;
        public List<Image> segments = new List<Image>();
        public Image labelBackground;
        public TextMeshProUGUI text;
        public bool usedThisFrame;
    }

    private readonly Dictionary<int, OutlineVisual> _outline = new Dictionary<int, OutlineVisual>();
    private static Sprite _whiteSprite;
    private int _sourceWidth;
    private int _sourceHeight;

    private void Awake()
    {
        // Use this RectTransform as the overlay root when no explicit root is assigned.
        if (overlayRoot == null) overlayRoot = GetComponent<RectTransform>();
        EnsureWhiteSprite();
        PurgeLegacyBBoxes();
    }

    public void SetVideoRect(RectTransform rt)
    {
        // The video rect defines where normalized image coordinates should be drawn.
        videoRect = rt;
    }

    public void SetSourceImageSize(int width, int height)
    {
        // The latest frame size lets the overlay compensate for letterboxing or pillarboxing.
        if (width <= 0 || height <= 0) return;
        _sourceWidth = width;
        _sourceHeight = height;
    }

    public void ForceOutlineOnlyMode()
    {
        // Remove box visuals so only segmentation outlines remain.
        PurgeLegacyBBoxes();
    }

    private void PurgeLegacyBBoxes()
    {
        // Clean up leftover BBox UI objects from previous versions of the scene.
        if (overlayRoot == null) return;

        var toDestroy = new List<GameObject>();
        for (int i = 0; i < overlayRoot.childCount; i++)
        {
            var ch = overlayRoot.GetChild(i);
            if (ch == null) continue;
            if (ch.name.StartsWith("BBox_", StringComparison.OrdinalIgnoreCase))
                toDestroy.Add(ch.gameObject);
        }

        for (int i = 0; i < toDestroy.Count; i++)
            Destroy(toDestroy[i]);
    }

    private void EnsureWhiteSprite()
    {
        // A 1x1 white sprite lets Image objects become colored line segments.
        if (_whiteSprite != null) return;
        var tex = new Texture2D(1, 1, TextureFormat.RGBA32, false);
        tex.SetPixel(0, 0, Color.white);
        tex.Apply();
        _whiteSprite = Sprite.Create(tex, new Rect(0, 0, 1, 1), new Vector2(0.5f, 0.5f));
    }

    public void RenderDetections(IReadOnlyList<Detection> detections)
    {
        // Mark all existing visuals unused, then reactivate only detections seen this frame.
        foreach (var kv in _outline) kv.Value.usedThisFrame = false;
        if (detections == null) return;

        // Compute the exact video rect in overlayRoot local space to avoid shifting and letterboxing errors.
        if (!TryGetVideoRectLocal(out Vector2 bl, out Vector2 tr))
            return;

        for (int i = 0; i < detections.Count; i++)
        {
            var d = detections[i];
            if (d == null || d.outlineNormXY == null || d.outlineNormXY.Length < 6) continue;

            var ov = GetOrCreateOutline(d.id);
            ov.usedThisFrame = true;

            DrawOutline(ov, d, ColorFromId(d.id), bl, tr);
        }

        foreach (var kv in _outline)
            if (!kv.Value.usedThisFrame && kv.Value.root != null)
                kv.Value.root.SetActive(false);
    }

    private bool TryGetVideoRectLocal(out Vector2 bottomLeft, out Vector2 topRight)
    {
        // Convert the displayed video rect from world space into overlay-local coordinates.
        bottomLeft = Vector2.zero;
        topRight = Vector2.zero;

        if (overlayRoot == null) return false;

        RectTransform target = (videoRect != null) ? videoRect : overlayRoot;

        Vector3[] corners = new Vector3[4];
        target.GetWorldCorners(corners);

        // Corners are ordered bottom-left, top-left, top-right, bottom-right in world space.
        Vector3 blW = corners[0];
        Vector3 trW = corners[2];

        Vector3 blL = overlayRoot.InverseTransformPoint(blW);
        Vector3 trL = overlayRoot.InverseTransformPoint(trW);

        bottomLeft = new Vector2(blL.x, blL.y);
        topRight = new Vector2(trL.x, trL.y);

        ApplySourceAspectFit(ref bottomLeft, ref topRight);
        return true;
    }

    private void ApplySourceAspectFit(ref Vector2 bottomLeft, ref Vector2 topRight)
    {
        // If the UI rect aspect differs from the source image, use the centered fitted image area.
        if (!fitSourceAspectInsideVideoRect || _sourceWidth <= 0 || _sourceHeight <= 0)
            return;

        float rectW = Mathf.Abs(topRight.x - bottomLeft.x);
        float rectH = Mathf.Abs(topRight.y - bottomLeft.y);
        if (rectW <= 1e-4f || rectH <= 1e-4f)
            return;

        float sourceAspect = (float)_sourceWidth / Mathf.Max(1, _sourceHeight);
        float rectAspect = rectW / rectH;

        if (rectAspect > sourceAspect)
        {
            float fittedW = rectH * sourceAspect;
            float pad = (rectW - fittedW) * 0.5f;
            bottomLeft.x += pad;
            topRight.x -= pad;
        }
        else if (rectAspect < sourceAspect)
        {
            float fittedH = rectW / sourceAspect;
            float pad = (rectH - fittedH) * 0.5f;
            bottomLeft.y += pad;
            topRight.y -= pad;
        }
    }

    private OutlineVisual GetOrCreateOutline(int id)
    {
        // Reuse UI objects for stable performance during live streaming.
        if (_outline.TryGetValue(id, out OutlineVisual existing) && existing.root != null)
        {
            existing.root.SetActive(true);
            return existing;
        }

        var rootGO = new GameObject("Outline_" + id, typeof(RectTransform));
        rootGO.transform.SetParent(overlayRoot, false);

        var ov = new OutlineVisual
        {
            root = rootGO,
            labelBackground = CreateLabelBackground("LabelBackground", rootGO.transform),
            text = CreateLabel("Label", rootGO.transform)
        };

        _outline[id] = ov;
        return ov;
    }

    private void DrawOutline(OutlineVisual ov, Detection d, Color color, Vector2 bl, Vector2 tr)
    {
        // Convert normalized outline points into UI line segments and a label.
        int nPairs = d.outlineNormXY.Length / 2;
        if (nPairs < 3) return;

        EnsureSegments(ov, nPairs);

        float W = tr.x - bl.x;
        float H = tr.y - bl.y;

        Vector2[] pts = new Vector2[nPairs];
        for (int i = 0; i < nPairs; i++)
        {
            float u = Mathf.Clamp01(d.outlineNormXY[i * 2 + 0]);
            float v = Mathf.Clamp01(d.outlineNormXY[i * 2 + 1]);

            ApplyNormalizedCalibration(ref u, ref v);
            if (flipY) v = 1f - v;

            // Map into the exact displayed video rect.
            pts[i] = new Vector2(bl.x + u * W, bl.y + v * H);
        }

        for (int i = 0; i < nPairs; i++)
        {
            Vector2 a = pts[i];
            Vector2 b = pts[(i + 1) % nPairs];
            DrawUISegment(ov.segments[i].rectTransform, a, b, lineThickness, color);
        }

        if (ov.text != null)
        {
            ov.text.gameObject.SetActive(showLabels);
            if (showLabels)
            {
                // Label size is measured before placement so it stays inside the video rect.
                if (labelFont != null) ov.text.font = labelFont;
                ov.text.fontSize = labelFontSize;
                ov.text.color = labelTextColor;
                ov.text.fontStyle = FontStyles.Bold;

                string conf = (d.conf > 0f) ? " " + d.conf.ToString("0.00") : "";
                ov.text.text = d.label + conf;

                float minX = pts[0].x;
                float maxY = pts[0].y;
                for (int i = 1; i < pts.Length; i++)
                {
                    minX = Mathf.Min(minX, pts[i].x);
                    maxY = Mathf.Max(maxY, pts[i].y);
                }

                Vector2 preferred = ov.text.GetPreferredValues(ov.text.text);
                Vector2 bgSize = new Vector2(
                    Mathf.Max(80f, preferred.x + labelPadding.x * 2f),
                    Mathf.Max(28f, preferred.y + labelPadding.y * 2f)
                );

                float labelX = Mathf.Clamp(minX, bl.x, tr.x - bgSize.x);
                float labelY = Mathf.Clamp(maxY + 6f, bl.y, tr.y - bgSize.y);

                var trt = ov.text.rectTransform;
                trt.anchorMin = new Vector2(0.5f, 0.5f);
                trt.anchorMax = new Vector2(0.5f, 0.5f);
                trt.pivot = new Vector2(0f, 0f);
                trt.localRotation = Quaternion.identity;

                trt.localPosition = new Vector3(labelX + labelPadding.x, labelY + labelPadding.y, 1f);
                trt.sizeDelta = preferred;

                if (ov.labelBackground != null)
                {
                    ov.labelBackground.gameObject.SetActive(showLabelBackground);
                    if (showLabelBackground)
                    {
                        RectTransform bg = ov.labelBackground.rectTransform;
                        bg.anchorMin = new Vector2(0.5f, 0.5f);
                        bg.anchorMax = new Vector2(0.5f, 0.5f);
                        bg.pivot = new Vector2(0f, 0f);
                        bg.localRotation = Quaternion.identity;
                        bg.localPosition = new Vector3(labelX, labelY, 0f);
                        bg.sizeDelta = bgSize;
                        ov.labelBackground.color = labelBackgroundColor;
                    }
                }
            }
            else if (ov.labelBackground != null)
            {
                ov.labelBackground.gameObject.SetActive(false);
            }
        }
    }

    private void ApplyNormalizedCalibration(ref float u, ref float v)
    {
        // Optional Inspector calibration can remove a consistent residual shift after aspect correction.
        Vector2 scale = new Vector2(
            Mathf.Max(0.01f, normalizedScale.x),
            Mathf.Max(0.01f, normalizedScale.y)
        );

        u = Mathf.Clamp01(0.5f + (u - 0.5f) * scale.x + normalizedOffset.x);
        v = Mathf.Clamp01(0.5f + (v - 0.5f) * scale.y + normalizedOffset.y);
    }

    private void EnsureSegments(OutlineVisual ov, int count)
    {
        // Match the number of reusable Image segments to the polygon point count.
        for (int i = 0; i < ov.segments.Count; i++)
            ov.segments[i].gameObject.SetActive(i < count);

        while (ov.segments.Count < count)
        {
            var img = CreateLine("Seg_" + ov.segments.Count, ov.root.transform);
            ov.segments.Add(img);
        }
    }

    private Image CreateLine(string name, Transform parent)
    {
        // Create one colored Image that will be rotated and stretched as a line.
        var go = new GameObject(name, typeof(RectTransform), typeof(Image));
        go.transform.SetParent(parent, false);

        var img = go.GetComponent<Image>();
        img.sprite = _whiteSprite;
        img.raycastTarget = false;
        return img;
    }

    private Image CreateLabelBackground(string name, Transform parent)
    {
        // Create the optional label backing box.
        var go = new GameObject(name, typeof(RectTransform), typeof(Image));
        go.transform.SetParent(parent, false);

        var img = go.GetComponent<Image>();
        img.sprite = _whiteSprite;
        img.color = labelBackgroundColor;
        img.raycastTarget = false;
        return img;
    }

    private TextMeshProUGUI CreateLabel(string name, Transform parent)
    {
        // Create the label text object for one detection.
        var go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);

        var text = go.AddComponent<TextMeshProUGUI>();
        text.raycastTarget = false;
        text.enableWordWrapping = false;
        text.alignment = TextAlignmentOptions.TopLeft;
        return text;
    }

    private void DrawUISegment(RectTransform rt, Vector2 a, Vector2 b, float thickness, Color color)
    {
        // Draw a line by positioning, rotating, and stretching a UI Image.
        Vector2 mid = (a + b) * 0.5f;
        Vector2 dir = (b - a);
        float len = dir.magnitude;
        float ang = Mathf.Atan2(dir.y, dir.x) * Mathf.Rad2Deg;

        // Keep everything in overlayRoot local space.
        rt.anchorMin = new Vector2(0.5f, 0.5f);
        rt.anchorMax = new Vector2(0.5f, 0.5f);
        rt.pivot = new Vector2(0.5f, 0.5f);

        rt.localPosition = new Vector3(mid.x, mid.y, 0f);
        rt.sizeDelta = new Vector2(Mathf.Max(1f, len), Mathf.Max(1f, thickness));
        rt.localRotation = Quaternion.Euler(0, 0, ang);

        rt.GetComponent<Image>().color = color;
    }

    private Color ColorFromId(int id)
    {
        // Generate a deterministic color from the track id.
        float hue = (id * 0.1618f) % 1f;
        return Color.HSVToRGB(hue, 0.9f, 1f);
    }
}


