using UnityEngine;

/*
This file contains texture encoding helpers shared by upload and detection scripts.
It converts Unity Texture objects into readable JPG byte arrays, supports optional downscaling,
and can capture the Game view as JPG bytes for editor testing.
*/
public static class TextureUtils
{
    // Convert any Unity Texture into JPG bytes, even when the source texture is not CPU-readable.
    public static byte[] TextureToJpgBytes(Texture source, int quality = 90, int maxDim = 0)
    {
        if (source == null) return null;

        // Start with the source dimensions, then optionally scale them down.
        int w = source.width;
        int h = source.height;

        if (maxDim > 0)
        {
            float s = Mathf.Min(1f, (float)maxDim / Mathf.Max(w, h));
            w = Mathf.Max(1, Mathf.RoundToInt(w * s));
            h = Mathf.Max(1, Mathf.RoundToInt(h * s));
        }

        // RenderTexture makes GPU-only or compressed textures readable through ReadPixels.
        RenderTexture rt = RenderTexture.GetTemporary(
            w, h, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);

        RenderTexture prev = RenderTexture.active;
        try
        {
            // Copy the source texture into the temporary render target.
            Graphics.Blit(source, rt);
            RenderTexture.active = rt;

            // Read the render target into a CPU-readable Texture2D.
            Texture2D readable = new Texture2D(w, h, TextureFormat.RGBA32, false);
            readable.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            readable.Apply(false, false);

            // Encode to JPG and destroy the temporary readable copy.
            byte[] jpg = readable.EncodeToJPG(quality);
            Object.Destroy(readable);
            return jpg;
        }
        finally
        {
            // Restore the previously active render target and release the temporary one.
            RenderTexture.active = prev;
            RenderTexture.ReleaseTemporary(rt);
        }
    }

    // Compatibility wrapper for scripts that call this helper by another name.
    public static byte[] EncodeToJpgSafe(Texture texture, int quality = 90)
    {
        return TextureToJpgBytes(texture, quality, maxDim: 0);
    }

    // Capture the current Game view and encode it as JPG bytes.
    public static byte[] CaptureGameViewJpgBytes(int quality = 90, int maxDim = 0)
    {
        Texture2D tex = ScreenCapture.CaptureScreenshotAsTexture();
        if (tex == null) return null;

        byte[] jpg = TextureToJpgBytes(tex, quality, maxDim);
        Object.Destroy(tex);
        return jpg;
    }
}
