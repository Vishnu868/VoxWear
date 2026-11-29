package com.visionbeat.hal

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.resume

private const val TAG = "VisionBeatHal"

/**
 * Phone stand-in for the glasses' RGB camera: the rear (world-facing) camera, 4:3, about 640x480.
 * Use the rear camera, never the selfie camera: the glasses camera is world-facing, and the
 * sign model expects the same (non-mirrored) view.
 */
class PhoneCameraSource(private val context: Context) : FrameSource {
    override val name = "phone-rear"
    override val infrared = false

    private val executor: ExecutorService = Executors.newSingleThreadExecutor()
    private var provider: ProcessCameraProvider? = null
    private var imageCapture: ImageCapture? = null

    override fun start(owner: LifecycleOwner, onFrame: (CameraFrame) -> Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val p = future.get()
            provider = p
            val selector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(executor) { proxy ->
                try {
                    onFrame(CameraFrame(upright(proxy), proxy.imageInfo.timestamp, infrared = false))
                } catch (e: Exception) {
                    Log.e(TAG, "frame processing failed", e)
                } finally {
                    proxy.close()
                }
            }
            val capture = ImageCapture.Builder()
                .setResolutionSelector(ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY).build())
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            imageCapture = capture
            p.unbindAll()
            p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis, capture)
        }, ContextCompat.getMainExecutor(context))
    }

    override fun stop() {
        ContextCompat.getMainExecutor(context).execute { provider?.unbindAll() }
        imageCapture = null
    }

    override suspend fun captureStill(): ByteArray? {
        val capture = imageCapture ?: return null
        val file = File.createTempFile("still", ".jpg", context.cacheDir)
        return suspendCancellableCoroutine { cont ->
            capture.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), executor,
                object : ImageCapture.OnImageSavedCallback {
                    override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                        val bytes = file.readBytes().also { file.delete() }
                        cont.resume(bytes)
                    }

                    override fun onError(exception: ImageCaptureException) {
                        Log.e(TAG, "still capture failed", exception)
                        file.delete()
                        cont.resume(null)
                    }
                })
        }
    }

    private fun upright(proxy: ImageProxy): Bitmap {
        val bmp = proxy.toBitmap()
        val rotation = proxy.imageInfo.rotationDegrees
        if (rotation == 0) return bmp
        val m = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }
}

/** On the phone the "lens" is drawn on screen by the app; the UI observes [state]. */
class PreviewLensDisplay : LensDisplay {
    private val _state = MutableStateFlow(LensContent())
    val state: StateFlow<LensContent> = _state.asStateFlow()
    override fun show(content: LensContent) {
        _state.value = content
    }
}

/** Public audio goes to a connected Bluetooth speaker if there is one, else the phone speaker. */
class PhoneAudioRouter(context: Context) : AudioRouter {
    private val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager

    override fun publicDevice(): AudioDeviceInfo? =
        audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS).firstOrNull { d ->
            d.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && d.type == AudioDeviceInfo.TYPE_BLE_SPEAKER)
        }

    override fun privateDevice(): AudioDeviceInfo? = null
}

/** Wake button on screen (and the volume key) on the phone; a hardware button on the glasses. */
class SoftwareWakeSource : WakeSource {
    private val _awake = MutableStateFlow(false)
    override val awake: StateFlow<Boolean> = _awake.asStateFlow()
    override fun setAwake(value: Boolean) {
        _awake.value = value
    }
}
