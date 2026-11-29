package com.visionbeat.vision

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.visionbeat.signcore.FrameFeatures
import java.io.Closeable

/**
 * MediaPipe Hand Landmarker (21 points, up to 2 hands) for the RGB path.
 * The model file hand_landmarker.task is downloaded into the app's assets at build time.
 */
class HandTracker(
    context: Context,
    modelAsset: String = "hand_landmarker.task",
    preferGpu: Boolean = true,
) : Closeable {
    private val landmarker: HandLandmarker
    private var lastTimestampMs = -1L
    val delegate: String

    init {
        var created: HandLandmarker? = null
        var used = "CPU"
        if (preferGpu) {
            try {
                created = build(context, modelAsset, Delegate.GPU)
                used = "GPU"
            } catch (e: Exception) {
                Log.w(TAG, "GPU delegate unavailable, using CPU", e)
            }
        }
        landmarker = created ?: build(context, modelAsset, Delegate.CPU)
        delegate = used
    }

    private fun build(context: Context, asset: String, delegate: Delegate): HandLandmarker {
        val base = BaseOptions.builder().setModelAssetPath(asset).setDelegate(delegate).build()
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.VIDEO)
            .setNumHands(2)
            .setMinHandDetectionConfidence(0.5f)
            .setMinHandPresenceConfidence(0.5f)
            .setMinTrackingConfidence(0.5f)
            .build()
        return HandLandmarker.createFromOptions(context, options)
    }

    /** Detect hands in an upright frame. Timestamps must increase; equal ones are nudged. */
    fun detect(bitmap: Bitmap, timestampMs: Long): List<FrameFeatures.DetectedHand> {
        val ts = if (timestampMs <= lastTimestampMs) lastTimestampMs + 1 else timestampMs
        lastTimestampMs = ts
        val result = landmarker.detectForVideo(BitmapImageBuilder(bitmap).build(), ts)
        val handedness = result.handedness()
        return result.landmarks().mapIndexed { i, points ->
            val arr = FloatArray(FrameFeatures.NUM_LANDMARKS * 3)
            points.forEachIndexed { j, p ->
                arr[j * 3] = p.x()
                arr[j * 3 + 1] = p.y()
                arr[j * 3 + 2] = p.z()
            }
            FrameFeatures.DetectedHand(arr, handedness.getOrNull(i)?.firstOrNull()?.categoryName())
        }
    }

    override fun close() = landmarker.close()

    private companion object {
        const val TAG = "HandTracker"
    }
}
