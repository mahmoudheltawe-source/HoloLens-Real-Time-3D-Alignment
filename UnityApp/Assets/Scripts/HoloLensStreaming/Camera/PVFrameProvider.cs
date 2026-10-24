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
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading;
using System.Threading.Tasks;
using Windows.Media.Capture;
using Windows.Media.Capture.Frames;
using Windows.Media.Devices.Core;
using Windows.Media.MediaProperties;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;
using Windows.Foundation;
using Windows.Perception.Spatial;
using Microsoft.MixedReality.OpenXR;
#endif

public class PVFrameProvider : MonoBehaviour
{
    // This component captures camera frames and exposes them as JPEG payloads for streaming.
    [Header("Capture")]
    public int targetFps = 20;
    public int sendEveryN = 1;
    public int maxEncodeWidth = 384;
    [Range(10, 95)] public int jpgQuality = 40;
    public bool autoStart = true;

    
    [Header("HoloLens Tuning")]
    [Tooltip("Hard cap for HoloLens camera frames sent to the server. Keep this low for real-time stability.")]
    public int hololensMaxFps = 20;
    [Tooltip("Requested HoloLens camera and JPEG width. 384 reduces capture-to-overlay delay while normalized coordinates preserve alignment size.")]
    public int hololensMaxEncodeWidth = 384;
    [Tooltip("How many encoded HoloLens frames may wait for Unity's main thread. 1 keeps the overlay live.")]
    public int maxPendingHoloLensFrames = 1;
    [Tooltip("Send resized HoloLens frames as raw BGRA8 to avoid the slow per-frame JPEG encoder. JPEG remains the fallback when camera-side resize is unavailable.")]
    public bool useRawBgraOnHoloLens = true;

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
        public string imageFormat = "jpeg";
        public int rowStride;

        public int rotationDeg;
        public bool verticallyMirrored;

        public float fx, fy, cx, cy;
        public float fovYDeg;
        public Transform cameraTransform;
        public float[] cameraToWorld;
        public int unprojectionGridCols;
        public int unprojectionGridRows;
        public float[] unprojectionGridXY;
    }

    private long _frameIndex = -1;


#if (UNITY_WSA && ENABLE_WINMD_SUPPORT && !UNITY_EDITOR) || (WINDOWS_UWP && !UNITY_EDITOR)
    private MediaCapture _mediaCapture;
    private MediaFrameReader _frameReader;
    private bool _uwpRunning;
    private SpatialCoordinateSystem _unityWorldCoordinateSystem;
    
    private readonly object _uwpPendingLock = new object();
    private readonly Queue<UwpPendingFrame> _uwpPendingFrames = new Queue<UwpPendingFrame>();
    private int _uwpEncoding;
    private long _uwpLastAcceptedTicks;
    private System.Diagnostics.Stopwatch _captureClock;
    private double _captureClockStartUnitySec;
    private readonly object _uwpTimestampLock = new object();
    private bool _uwpTimestampMapped;
    private long _uwpTimestampBaseTicks;
    private double _uwpTimestampBaseUnitySec;

    private class UwpPendingFrame
    {
        public long frameIndex;
        public double timestampSec;
        public int width;
        public int height;
        public byte[] jpegBytes;
        public string imageFormat;
        public int rowStride;
        public float fx, fy, cx, cy;
        public float[] cameraToWorld;
        public int unprojectionGridCols;
        public int unprojectionGridRows;
        public float[] unprojectionGridXY;
    }

    private class UwpEncodedFrame
    {
        public int width;
        public int height;
        public byte[] jpegBytes;
        public string imageFormat;
        public int rowStride;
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
        // Map a thread-safe monotonic clock to Unity time before camera callbacks leave the main thread.
        _captureClockStartUnitySec = Time.realtimeSinceStartupAsDouble;
        _captureClock = System.Diagnostics.Stopwatch.StartNew();
        Interlocked.Exchange(ref _uwpLastAcceptedTicks, 0);
        lock (_uwpTimestampLock)
        {
            _uwpTimestampMapped = false;
            _uwpTimestampBaseTicks = 0;
            _uwpTimestampBaseUnitySec = 0.0;
        }
        TryRefreshUnityWorldCoordinateSystem();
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
        TryRefreshUnityWorldCoordinateSystem();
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
                imageFormat = "jpeg",
                rowStride = 0,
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

            _frameReader = await CreateRealtimeColorFrameReaderAsync(colorSource);
            _frameReader.AcquisitionMode = MediaFrameReaderAcquisitionMode.Realtime;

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

    private async Task<MediaFrameReader> CreateRealtimeColorFrameReaderAsync(MediaFrameSource colorSource)
    {
        // Request the transmit resolution from MediaFrameReader so HoloLens does not convert
        // and JPEG-encode a full-resolution PV frame merely to downscale it afterward.
        int requestedWidth = Math.Max(160, GetHoloLensEncodeMaxWidth());
        uint sourceWidth = colorSource.CurrentFormat?.VideoFormat?.Width ?? 0;
        uint sourceHeight = colorSource.CurrentFormat?.VideoFormat?.Height ?? 0;

        if (sourceWidth > 0 && sourceHeight > 0 && requestedWidth < sourceWidth)
        {
            int requestedHeight = Math.Max(
                2,
                (int)Math.Round(sourceHeight * requestedWidth / (double)sourceWidth));
            if ((requestedHeight & 1) != 0)
                requestedHeight--;

            try
            {
                var outputSize = new BitmapSize
                {
                    Width = (uint)requestedWidth,
                    Height = (uint)requestedHeight
                };
                MediaFrameReader resizedReader = await _mediaCapture.CreateFrameReaderAsync(
                    colorSource,
                    MediaEncodingSubtypes.Bgra8,
                    outputSize);
                Debug.Log($"[PVFrameProvider] Requested real-time PV frames at {requestedWidth}x{requestedHeight}.");
                return resizedReader;
            }
            catch (Exception e)
            {
                Debug.LogWarning("[PVFrameProvider] Camera-side resize is unavailable; using the source format: " + e.Message);
            }
        }

        return await _mediaCapture.CreateFrameReaderAsync(
            colorSource,
            MediaEncodingSubtypes.Bgra8);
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
        finally
        {
            _captureClock?.Stop();
            _captureClock = null;
        }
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

                // Use the frame's sensor timestamp, mapped to Unity's realtime clock, so result age
                // includes camera-pipeline delay instead of starting at the callback time.
                double captureTimestampSec = GetUwpCaptureTimestampSec(frame);

                SoftwareBitmap sb = frame.VideoMediaFrame.SoftwareBitmap;

                // Convert to BGRA8 when the camera stack delivers another format.
                if (sb.BitmapPixelFormat != BitmapPixelFormat.Bgra8 || sb.BitmapAlphaMode != BitmapAlphaMode.Ignore)
                {
                    converted = SoftwareBitmap.Convert(sb, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);
                    sb = converted;
                }

                int sourceW = sb.PixelWidth;
                int sourceH = sb.PixelHeight;

                // Read calibration and pose from this MediaFrameReference before encoding adds latency.
                float sourceFx = 0f;
                float sourceFy = 0f;
                float sourceCx = 0f;
                float sourceCy = 0f;
                int intrinsicW = sourceW;
                int intrinsicH = sourceH;
                const int gridCols = 9;
                const int gridRows = 5;
                float[] unprojectionGridXY = null;
                var intrinsics = frame.VideoMediaFrame.CameraIntrinsics;
                if (intrinsics != null)
                {
                    sourceFx = intrinsics.FocalLength.X;
                    sourceFy = intrinsics.FocalLength.Y;
                    sourceCx = intrinsics.PrincipalPoint.X;
                    sourceCy = intrinsics.PrincipalPoint.Y;
                    intrinsicW = Math.Max(1, (int)intrinsics.ImageWidth);
                    intrinsicH = Math.Max(1, (int)intrinsics.ImageHeight);
                    unprojectionGridXY = BuildUnprojectionGrid(intrinsics, gridCols, gridRows);
                }

                float[] cameraToWorld = TryGetFrameCameraToWorld(frame);

                // sendEveryN is applied after FPS throttling to reduce encoded payloads further.
                long frameIndex = Interlocked.Increment(ref _frameIndex);
                if (sendEveryN > 1 && (frameIndex % sendEveryN != 0)) return;

                int encodeMaxWidth = GetHoloLensEncodeMaxWidth();
                bool canSendRaw = useRawBgraOnHoloLens &&
                                  sb.BitmapPixelFormat == BitmapPixelFormat.Bgra8 &&
                                  (encodeMaxWidth <= 0 || sourceW <= encodeMaxWidth);
                UwpEncodedFrame encoded = canSendRaw
                    ? SoftwareBitmapToRawBgra(sb)
                    : await SoftwareBitmapToJpegAsync(sb, jpgQuality, encodeMaxWidth);
                if (encoded == null || encoded.jpegBytes == null || encoded.jpegBytes.Length == 0) return;

                float scaleX = encoded.width / (float)Math.Max(1, intrinsicW);
                float scaleY = encoded.height / (float)Math.Max(1, intrinsicH);
                float fx = sourceFx > 0f ? sourceFx * scaleX : 0f;
                float fy = sourceFy > 0f ? sourceFy * scaleY : 0f;
                float cx = sourceFx > 0f ? sourceCx * scaleX : 0f;
                float cy = sourceFy > 0f ? sourceCy * scaleY : 0f;

                lock (_uwpPendingLock)
                {
                    // Keep only the newest frames so Unity sees live results instead of backlog.
                    int maxPending = Math.Max(1, maxPendingHoloLensFrames);
                    while (_uwpPendingFrames.Count >= maxPending)
                        _uwpPendingFrames.Dequeue();

                    _uwpPendingFrames.Enqueue(new UwpPendingFrame
                    {
                        frameIndex = frameIndex,
                        timestampSec = captureTimestampSec,
                        width = encoded.width,
                        height = encoded.height,
                        jpegBytes = encoded.jpegBytes,
                        imageFormat = encoded.imageFormat,
                        rowStride = encoded.rowStride,
                        fx = fx,
                        fy = fy,
                        cx = cx,
                        cy = cy,
                        cameraToWorld = cameraToWorld,
                        unprojectionGridCols = unprojectionGridXY != null ? gridCols : 0,
                        unprojectionGridRows = unprojectionGridXY != null ? gridRows : 0,
                        unprojectionGridXY = unprojectionGridXY
                    });
                }

                if (logFrames)
                    Debug.Log($"[PVFrameProvider] HL frame {frameIndex} source={sourceW}x{sourceH} sent={encoded.width}x{encoded.height} format={encoded.imageFormat} bytes={encoded.jpegBytes.Length}");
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

    private double GetUwpCaptureTimestampSec(MediaFrameReference frame)
    {
        // Camera callbacks cannot call Unity APIs, so map the camera's monotonic timestamp to
        // the Stopwatch/Unity clock pair captured on the main thread.
        var clock = _captureClock;
        double callbackTimeSec = clock != null
            ? _captureClockStartUnitySec + clock.Elapsed.TotalSeconds
            : 0.0;

        TimeSpan? systemRelativeTime = frame?.SystemRelativeTime;
        if (!systemRelativeTime.HasValue)
            return callbackTimeSec;

        lock (_uwpTimestampLock)
        {
            if (!_uwpTimestampMapped)
            {
                _uwpTimestampMapped = true;
                _uwpTimestampBaseTicks = systemRelativeTime.Value.Ticks;
                _uwpTimestampBaseUnitySec = callbackTimeSec;
            }

            return _uwpTimestampBaseUnitySec +
                   (systemRelativeTime.Value.Ticks - _uwpTimestampBaseTicks) / (double)TimeSpan.TicksPerSecond;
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
            float fx = pending.fx;
            float fy = pending.fy;
            float cx = pending.cx;
            float cy = pending.cy;
            if (fx <= 0f || fy <= 0f)
                ComputeApproxIntrinsics(pending.width, pending.height, fovY, out fx, out fy, out cx, out cy);

            var fd = new FrameData
            {
                frameIndex = pending.frameIndex,
                timestampSec = pending.timestampSec > 0.0
                    ? pending.timestampSec
                    : Time.realtimeSinceStartupAsDouble,
                width = pending.width,
                height = pending.height,
                jpegBytes = pending.jpegBytes,
                imageFormat = string.IsNullOrEmpty(pending.imageFormat) ? "jpeg" : pending.imageFormat,
                rowStride = pending.rowStride,
                rotationDeg = 0,
                verticallyMirrored = false,
                fx = fx,
                fy = fy,
                cx = cx,
                cy = cy,
                fovYDeg = fovY,
                cameraTransform = Camera.main != null ? Camera.main.transform : transform,
                cameraToWorld = pending.cameraToWorld,
                unprojectionGridCols = pending.unprojectionGridCols,
                unprojectionGridRows = pending.unprojectionGridRows,
                unprojectionGridXY = pending.unprojectionGridXY
            };

            if (logFrames)
                Debug.Log($"[PVFrameProvider] HL dispatch {pending.frameIndex} format={fd.imageFormat} bytes={pending.jpegBytes.Length} ({pending.width}x{pending.height})");

            OnFrameReady?.Invoke(fd);
        }
    }

    private void TryRefreshUnityWorldCoordinateSystem()
    {
        // OpenXR exposes the coordinate system at Unity scene origin for capture-time pose conversion.
        if (_unityWorldCoordinateSystem != null) return;

        try
        {
            _unityWorldCoordinateSystem =
                PerceptionInterop.GetSceneCoordinateSystem(Pose.identity) as SpatialCoordinateSystem;
        }
        catch
        {
            _unityWorldCoordinateSystem = null;
        }
    }

    private float[] TryGetFrameCameraToWorld(MediaFrameReference frame)
    {
        // MediaFrameReference.CoordinateSystem is fixed at the PV camera pose when the frame was captured.
        if (frame == null || frame.CoordinateSystem == null || _unityWorldCoordinateSystem == null)
            return null;

        try
        {
            System.Numerics.Matrix4x4? frameToWorld =
                frame.CoordinateSystem.TryGetTransformTo(_unityWorldCoordinateSystem);
            if (!frameToWorld.HasValue)
                return null;

            return SpatialMatrixToUnityFloat16(frameToWorld.Value);
        }
        catch
        {
            return null;
        }
    }

    private static float[] SpatialMatrixToUnityFloat16(System.Numerics.Matrix4x4 m)
    {
        // Transpose System.Numerics row-vector layout and flip Z from Windows RH to Unity LH space.
        return new float[]
        {
             m.M11,  m.M21, -m.M31,  m.M41,
             m.M12,  m.M22, -m.M32,  m.M42,
            -m.M13, -m.M23,  m.M33, -m.M43,
             m.M14,  m.M24, -m.M34,  m.M44
        };
    }

    private static float[] BuildUnprojectionGrid(CameraIntrinsics intrinsics, int cols, int rows)
    {
        // Windows applies the calibrated lens model here. A small grid lets the server
        // reproduce those exact rays with bilinear interpolation for arbitrary contour points.
        if (intrinsics == null || cols < 2 || rows < 2 || intrinsics.ImageWidth == 0 || intrinsics.ImageHeight == 0)
            return null;

        try
        {
            float[] grid = new float[cols * rows * 2];
            double maxX = Math.Max(0, (int)intrinsics.ImageWidth - 1);
            double maxY = Math.Max(0, (int)intrinsics.ImageHeight - 1);

            for (int row = 0; row < rows; row++)
            {
                double y = maxY * row / (rows - 1.0);
                for (int col = 0; col < cols; col++)
                {
                    double x = maxX * col / (cols - 1.0);
                    System.Numerics.Vector2 ray = intrinsics.UnprojectAtUnitDepth(
                        new Windows.Foundation.Point(x, y));
                    int index = (row * cols + col) * 2;
                    grid[index] = ray.X;
                    grid[index + 1] = ray.Y;
                }
            }

            return grid;
        }
        catch
        {
            return null;
        }
    }

    private static UwpEncodedFrame SoftwareBitmapToRawBgra(SoftwareBitmap sb)
    {
        // Copying the already-resized camera buffer avoids BitmapEncoder's large per-frame cost.
        int width = sb.PixelWidth;
        int height = sb.PixelHeight;
        int rowStride = checked(width * 4);
        byte[] bytes = new byte[checked(rowStride * height)];
        sb.CopyToBuffer(bytes.AsBuffer());

        return new UwpEncodedFrame
        {
            width = width,
            height = height,
            jpegBytes = bytes,
            imageFormat = "bgra8",
            rowStride = rowStride
        };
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
                jpegBytes = bytes,
                imageFormat = "jpeg",
                rowStride = 0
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


