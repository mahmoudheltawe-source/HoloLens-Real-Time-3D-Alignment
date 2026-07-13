using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

/*
This file captures photo-video camera frames for the live HoloLens stream.
In the Unity editor it captures the Game view, and on HoloLens UWP it uses MediaCapture.
It encodes frames as JPEG, estimates or reports camera intrinsics, keeps preview UI updated,
and raises OnFrameReady for StreamingBootstrap.
*/

#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
using System.Threading;
using System.Threading.Tasks;
using Windows.Media.Capture;
using Windows.Media.Capture.Frames;
using Windows.Media.MediaProperties;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;
using Windows.Foundation;
#endif

public class PVFrameProvider : MonoBehaviour
{
    // This component captures camera frames and exposes them as JPEG payloads for streaming.
    [Header("Capture")]
    public int targetFps = 30;
    public int sendEveryN = 2;
    public int maxEncodeWidth = 512;
    [Range(10, 95)] public int jpgQuality = 45;
    public bool autoStart = true;

    
    [Header("HoloLens Tuning")]
    [Tooltip("Hard cap for HoloLens camera frames sent to the server. Keep this low for real-time stability.")]
    public int hololensMaxFps = 5;
    [Tooltip("Hard cap for HoloLens JPEG width before sending. 640-960 is a practical live range.")]
    public int hololensMaxEncodeWidth = 512;
    [Tooltip("How many encoded HoloLens frames may wait for Unity's main thread. 1 keeps the overlay live.")]
    public int maxPendingHoloLensFrames = 1;

    [Header("Preview (UI)")]
    public RawImage previewImage;
    public AspectRatioFitter previewAspect;

    [Header("Debug")]
    public bool logFrames = false;

    public event Action<FrameData> OnFrameReady;

    [Serializable]
    public class FrameData
    {
        // FrameData is the transport object passed from camera capture to StreamingBootstrap.
        public long frameIndex;
        public double timestampSec;
        public int width;
        public int height;
        public byte[] jpegBytes;

        public int rotationDeg;
        public bool verticallyMirrored;

        public float fx, fy, cx, cy;
        public float fovYDeg;
        public Transform cameraTransform;
    }

    private long _frameIndex = -1;


#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
    private MediaCapture _mediaCapture;
    private MediaFrameReader _frameReader;
    private bool _uwpRunning;
    
    private readonly object _uwpPendingLock = new object();
    private readonly Queue<UwpPendingFrame> _uwpPendingFrames = new Queue<UwpPendingFrame>();
    private int _uwpEncoding;
    private long _uwpLastAcceptedTicks;

    private class UwpPendingFrame
    {
        public long frameIndex;
        public int width;
        public int height;
        public byte[] jpegBytes;
    }

    private class UwpEncodedFrame
    {
        public int width;
        public int height;
        public byte[] jpegBytes;
    }
#else
    private WebCamTexture _webcam;
    private Color32[] _pixelBuffer;
    private Texture2D _scratchTex;
    private RenderTexture _rt;
    private Texture2D _rtReadTex;
    private Coroutine _loop;
#endif

    private void Start()
    {
        // Auto-start lets the HoloLensStreaming scene begin streaming without a button press.
        if (autoStart) StartCapture();
    }

    public void StartCapture()
    {
        // Use MediaCapture on HoloLens and WebCamTexture inside the editor or standalone builds.

#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
        _ = StartUwpCaptureAsync();
#else
        StartWebCamTextureCapture();
#endif
    }

    public void StopCapture()
    {
        // Stop whichever capture backend is active for this platform.

#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
        _ = StopUwpCaptureAsync();
#else
        StopWebCamTextureCapture();
#endif
    }

    private void OnDisable() => StopCapture();
    private void OnDestroy() => StopCapture();

    private void Update()
    {
#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
        // HoloLens frame callbacks run off the Unity thread, so frames are dispatched here.
        DispatchUwpFramesOnMainThread();
#endif
    }

    // =========================
    // PC/EDITOR: WebCamTexture
    // =========================

#if !((UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR))

    private void StartWebCamTextureCapture()
    {
        // The editor path uses the first available PC webcam for local testing.
        StopWebCamTextureCapture();

        var devices = WebCamTexture.devices;
        if (devices == null || devices.Length == 0)
        {
            Debug.LogError("[PVFrameProvider] No webcam devices found (PC).");
            return;
        }

        _webcam = new WebCamTexture(devices[0].name, 1280, 720, targetFps);
        _webcam.Play();

        if (previewImage != null)
        {
            previewImage.texture = _webcam;
            previewImage.color = Color.white;
        }

        _loop = StartCoroutine(CaptureLoop());
        Debug.Log($"[PVFrameProvider] PC WebCamTexture started: {devices[0].name}");
    }

    private void StopWebCamTextureCapture()
    {
        // Release all temporary textures so repeated Play sessions do not leak resources.
        if (_loop != null) StopCoroutine(_loop);
        _loop = null;

        if (_webcam != null)
        {
            if (_webcam.isPlaying) _webcam.Stop();
            Destroy(_webcam);
            _webcam = null;
        }

        _pixelBuffer = null;

        if (_scratchTex != null) Destroy(_scratchTex);
        _scratchTex = null;

        if (_rt != null) _rt.Release();
        _rt = null;

        if (_rtReadTex != null) Destroy(_rtReadTex);
        _rtReadTex = null;
    }

    private IEnumerator CaptureLoop()
    {
        // Wait until WebCamTexture reports a real resolution.
        while (_webcam != null && _webcam.isPlaying && _webcam.width <= 16)
            yield return null;

        UpdatePreviewAspect(_webcam.width, _webcam.height);

        while (_webcam != null && _webcam.isPlaying)
        {
            // Only encode fresh camera frames and skip according to sendEveryN.
            if (!_webcam.didUpdateThisFrame)
            {
                yield return null;
                continue;
            }

            _frameIndex++;
            if (sendEveryN > 1 && (_frameIndex % sendEveryN != 0))
            {
                yield return null;
                continue;
            }

            var jpeg = EncodeWebcamToJpeg(_webcam, maxEncodeWidth, jpgQuality, out int w, out int h);
            if (jpeg == null || jpeg.Length == 0) { yield return null; continue; }

            int rotDeg = _webcam.videoRotationAngle;
            bool mir = _webcam.videoVerticallyMirrored;

            float fovY = Camera.main != null ? Camera.main.fieldOfView : 60f;
            ComputeApproxIntrinsics(w, h, fovY, out float fx, out float fy, out float cx, out float cy);

            // The frame event includes both image bytes and approximate camera metadata.
            var fd = new FrameData
            {
                frameIndex = _frameIndex,
                timestampSec = Time.realtimeSinceStartupAsDouble,
                width = w,
                height = h,
                jpegBytes = jpeg,
                rotationDeg = rotDeg,
                verticallyMirrored = mir,
                fx = fx,
                fy = fy,
                cx = cx,
                cy = cy,
                fovYDeg = fovY,
                cameraTransform = Camera.main != null ? Camera.main.transform : transform
            };

            if (logFrames)
                Debug.Log($"[PVFrameProvider] PC frame {_frameIndex} jpeg={jpeg.Length} ({w}x{h})");

            OnFrameReady?.Invoke(fd);
            yield return null;
        }
    }

    private byte[] EncodeWebcamToJpeg(WebCamTexture cam, int maxW, int quality, out int outW, out int outH)
    {
        // Copy webcam pixels into a Texture2D before optional downscale and JPEG encoding.
        outW = cam.width;
        outH = cam.height;

        int needed = cam.width * cam.height;
        if (_pixelBuffer == null || _pixelBuffer.Length != needed)
            _pixelBuffer = new Color32[needed];

        cam.GetPixels32(_pixelBuffer);

        if (_scratchTex == null || _scratchTex.width != cam.width || _scratchTex.height != cam.height)
        {
            if (_scratchTex != null) Destroy(_scratchTex);
            _scratchTex = new Texture2D(cam.width, cam.height, TextureFormat.RGBA32, false);
        }

        _scratchTex.SetPixels32(_pixelBuffer);
        _scratchTex.Apply(false);

        if (maxW > 0 && _scratchTex.width > maxW)
        {
            // Downscale on the GPU to reduce network payload size.
            float scale = (float)maxW / _scratchTex.width;
            int newW = maxW;
            int newH = Mathf.Max(1, Mathf.RoundToInt(_scratchTex.height * scale));

            if (_rt == null || _rt.width != newW || _rt.height != newH)
            {
                if (_rt != null) _rt.Release();
                _rt = new RenderTexture(newW, newH, 0, RenderTextureFormat.ARGB32);

                if (_rtReadTex != null) Destroy(_rtReadTex);
                _rtReadTex = new Texture2D(newW, newH, TextureFormat.RGBA32, false);
            }

            Graphics.Blit(_scratchTex, _rt);
            var prev = RenderTexture.active;
            RenderTexture.active = _rt;

            _rtReadTex.ReadPixels(new Rect(0, 0, newW, newH), 0, 0);
            _rtReadTex.Apply(false);

            RenderTexture.active = prev;

            outW = newW;
            outH = newH;
            return _rtReadTex.EncodeToJPG(quality);
        }

        return _scratchTex.EncodeToJPG(quality);
    }

#endif // PC/editor capture path

    // =========================
    // HOLOLENS: MediaCapture
    // =========================

#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)

    private async Task StartUwpCaptureAsync()
    {
        // Start HoloLens camera capture using MediaCapture's color frame source.
        if (_uwpRunning) return;
        _uwpRunning = true;

        try
        {
            _mediaCapture = new MediaCapture();

            var settings = new MediaCaptureInitializationSettings
            {
                StreamingCaptureMode = StreamingCaptureMode.Video,
                MemoryPreference = MediaCaptureMemoryPreference.Cpu,
                
                SharingMode = MediaCaptureSharingMode.SharedReadOnly
            };

            await _mediaCapture.InitializeAsync(settings);

            var source = _mediaCapture.FrameSources.Values;
            MediaFrameSource colorSource = null;

            // Choose the first color source because the app only streams RGB frames.
            foreach (var s in source)
            {
                if (s.Info.SourceKind == MediaFrameSourceKind.Color)
                {
                    colorSource = s;
                    break;
                }
            }

            if (colorSource == null)
            {
                Debug.LogError("[PVFrameProvider] No color MediaFrameSource found on HoloLens.");
                return;
            }

            _frameReader = await _mediaCapture.CreateFrameReaderAsync(
                colorSource,
                MediaEncodingSubtypes.Bgra8);

            _frameReader.FrameArrived += OnUwpFrameArrived;
            
            MediaFrameReaderStartStatus startStatus = await _frameReader.StartAsync();
            if (startStatus != MediaFrameReaderStartStatus.Success)
            {
                Debug.LogError("[PVFrameProvider] HoloLens MediaFrameReader failed to start: " + startStatus);
                return;
            }

            Debug.Log("[PVFrameProvider] HoloLens MediaCapture started.");
        }
        catch (Exception e)
        {
            Debug.LogError("[PVFrameProvider] MediaCapture start failed: " + e);
        }
    }

    private async Task StopUwpCaptureAsync()
    {
        // Stop HoloLens capture and detach frame callbacks.
        _uwpRunning = false;

        try
        {
            if (_frameReader != null)
            {
                _frameReader.FrameArrived -= OnUwpFrameArrived;
                await _frameReader.StopAsync();
                _frameReader.Dispose();
                _frameReader = null;
            }

            if (_mediaCapture != null)
            {
                _mediaCapture.Dispose();
                _mediaCapture = null;
            }
        }
        catch { }
    }

    private async void OnUwpFrameArrived(MediaFrameReader sender, MediaFrameArrivedEventArgs args)
    {
        // Keep this callback lightweight: throttle, encode, then queue for the main thread.
        if (!_uwpRunning) return;
        if (!ShouldAcceptUwpFrame()) return;
        if (Interlocked.Exchange(ref _uwpEncoding, 1) == 1) return;

        SoftwareBitmap converted = null;
        try
        {
            using (var frame = sender.TryAcquireLatestFrame())
            {
                if (frame?.VideoMediaFrame?.SoftwareBitmap == null) return;

                SoftwareBitmap sb = frame.VideoMediaFrame.SoftwareBitmap;

                // Convert to BGRA8 when the camera stack delivers another format.
                if (sb.BitmapPixelFormat != BitmapPixelFormat.Bgra8 || sb.BitmapAlphaMode != BitmapAlphaMode.Ignore)
                {
                    converted = SoftwareBitmap.Convert(sb, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);
                    sb = converted;
                }

                int sourceW = sb.PixelWidth;
                int sourceH = sb.PixelHeight;

                // sendEveryN is applied after FPS throttling to reduce encoded payloads further.
                long frameIndex = Interlocked.Increment(ref _frameIndex);
                if (sendEveryN > 1 && (frameIndex % sendEveryN != 0)) return;

                int encodeMaxWidth = GetHoloLensEncodeMaxWidth();
                UwpEncodedFrame encoded = await SoftwareBitmapToJpegAsync(sb, jpgQuality, encodeMaxWidth);
                if (encoded == null || encoded.jpegBytes == null || encoded.jpegBytes.Length == 0) return;

                lock (_uwpPendingLock)
                {
                    // Keep only the newest frames so Unity sees live results instead of backlog.
                    int maxPending = Math.Max(1, maxPendingHoloLensFrames);
                    while (_uwpPendingFrames.Count >= maxPending)
                        _uwpPendingFrames.Dequeue();

                    _uwpPendingFrames.Enqueue(new UwpPendingFrame
                    {
                        frameIndex = frameIndex,
                        width = encoded.width,
                        height = encoded.height,
                        jpegBytes = encoded.jpegBytes
                    });
                }

                if (logFrames)
                    Debug.Log($"[PVFrameProvider] HL encoded frame {frameIndex} source={sourceW}x{sourceH} sent={encoded.width}x{encoded.height} jpeg={encoded.jpegBytes.Length}");
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning("[PVFrameProvider] HoloLens frame encode failed: " + e.Message);
        }
        finally
        {
            converted?.Dispose();
            Interlocked.Exchange(ref _uwpEncoding, 0);
        }
    }

    private bool ShouldAcceptUwpFrame()
    {
        // Limit camera callbacks before encoding, which is the expensive step on HoloLens.
        int fpsLimit = targetFps;
        if (hololensMaxFps > 0)
            fpsLimit = Math.Min(fpsLimit, hololensMaxFps);
        fpsLimit = Math.Max(1, fpsLimit);

        long now = DateTime.UtcNow.Ticks;
        long minTicks = TimeSpan.TicksPerSecond / fpsLimit;
        long last = Interlocked.Read(ref _uwpLastAcceptedTicks);

        if (last != 0 && now - last < minTicks)
            return false;

        Interlocked.Exchange(ref _uwpLastAcceptedTicks, now);
        return true;
    }

    private int GetHoloLensEncodeMaxWidth()
    {
        // Apply both general and HoloLens-specific width caps.
        int maxW = maxEncodeWidth;
        if (hololensMaxEncodeWidth > 0)
            maxW = maxW > 0 ? Math.Min(maxW, hololensMaxEncodeWidth) : hololensMaxEncodeWidth;
        return maxW;
    }

    private void DispatchUwpFramesOnMainThread()
    {
        // Convert queued encoded frames into FrameData events on Unity's main thread.
        while (true)
        {
            UwpPendingFrame pending = null;
            lock (_uwpPendingLock)
            {
                if (_uwpPendingFrames.Count > 0)
                    pending = _uwpPendingFrames.Dequeue();
            }

            if (pending == null)
                break;

            UpdatePreviewAspect(pending.width, pending.height);

            float fovY = Camera.main != null ? Camera.main.fieldOfView : 60f;
            ComputeApproxIntrinsics(pending.width, pending.height, fovY, out float fx, out float fy, out float cx, out float cy);

            var fd = new FrameData
            {
                frameIndex = pending.frameIndex,
                timestampSec = Time.realtimeSinceStartupAsDouble,
                width = pending.width,
                height = pending.height,
                jpegBytes = pending.jpegBytes,
                rotationDeg = 0,
                verticallyMirrored = false,
                fx = fx,
                fy = fy,
                cx = cx,
                cy = cy,
                fovYDeg = fovY,
                cameraTransform = Camera.main != null ? Camera.main.transform : transform
            };

            if (logFrames)
                Debug.Log($"[PVFrameProvider] HL frame {pending.frameIndex} jpeg={pending.jpegBytes.Length} ({pending.width}x{pending.height})");

            OnFrameReady?.Invoke(fd);
        }
    }

    
    private static async Task<UwpEncodedFrame> SoftwareBitmapToJpegAsync(SoftwareBitmap sb, int quality, int maxWidth)
    {
        // Encode the HoloLens SoftwareBitmap directly into JPEG bytes.
        int sourceW = sb.PixelWidth;
        int sourceH = sb.PixelHeight;
        int outW = sourceW;
        int outH = sourceH;

        if (maxWidth > 0 && sourceW > maxWidth)
        {
            // Use BitmapEncoder scaling so the full-size frame is never copied back to Unity.
            float scale = maxWidth / (float)sourceW;
            outW = maxWidth;
            outH = Math.Max(1, (int)Math.Round(sourceH * scale));
        }

        using (var ms = new InMemoryRandomAccessStream())
        {
            var encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.JpegEncoderId, ms);
            try
            {
                var props = new BitmapPropertySet();
                double q = Math.Max(0.1, Math.Min(0.95, quality / 100.0));
                props.Add("ImageQuality", new BitmapTypedValue((float)q, PropertyType.Single));
                await encoder.BitmapProperties.SetPropertiesAsync(props);
            }
            catch
            {
                // Some UWP camera stacks ignore JPEG quality; width cap still keeps live payloads small.
            }
            encoder.SetSoftwareBitmap(sb);

            if (outW != sourceW || outH != sourceH)
            {
                encoder.BitmapTransform.ScaledWidth = (uint)outW;
                encoder.BitmapTransform.ScaledHeight = (uint)outH;
                encoder.BitmapTransform.InterpolationMode = BitmapInterpolationMode.Fant;
            }

            await encoder.FlushAsync();

            byte[] bytes = new byte[ms.Size];
            using (var reader = new DataReader(ms.GetInputStreamAt(0)))
            {
                await reader.LoadAsync((uint)ms.Size);
                reader.ReadBytes(bytes);
            }

            return new UwpEncodedFrame
            {
                width = outW,
                height = outH,
                jpegBytes = bytes
            };
        }
    }

#endif // UWP/HoloLens capture path

    private static void ComputeApproxIntrinsics(int w, int h, float fovYDeg, out float fx, out float fy, out float cx, out float cy)
    {
        // Approximate pinhole intrinsics from Unity camera FOV when PV calibration is unavailable.
        float fovYRad = Mathf.Deg2Rad * Mathf.Max(1f, fovYDeg);
        fy = (h * 0.5f) / Mathf.Tan(fovYRad * 0.5f);
        fx = fy * (w / (float)h);
        cx = w * 0.5f;
        cy = h * 0.5f;
    }

    private void UpdatePreviewAspect(int w, int h)
    {
        // Keep the optional preview image from stretching the camera feed.
        if (previewAspect != null && w > 0 && h > 0)
            previewAspect.aspectRatio = (float)w / h;
    }
}


