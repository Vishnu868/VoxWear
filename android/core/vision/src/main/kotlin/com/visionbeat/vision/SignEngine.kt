package com.visionbeat.vision

import com.visionbeat.hal.CameraFrame
import com.visionbeat.signcore.FrameFeatures
import com.visionbeat.signcore.SignDecoder
import com.visionbeat.signcore.WindowBuffer

/**
 * Camera frames -> hand tracking -> features -> sign classifier -> sign events.
 *
 * Power saving: while no hand has been seen for [idleAfterS], frames are processed at only
 * [idleFps] (enough to notice a hand appearing). Once a hand is seen, every frame is processed
 * and the classifier runs every `stride_frames` frames.
 *
 * Call [process] from one thread (the camera's analysis thread).
 */
class SignEngine(
    private val tracker: HandTracker,
    private val model: SignModel?,
    private val listener: Listener,
    private val idleFps: Double = 5.0,
    private val idleAfterS: Double = 2.0,
) {
    interface Listener {
        fun onStats(handsVisible: Int, fps: Float, active: Boolean)
        fun onSign(event: SignDecoder.Event)
    }

    private val buffer = WindowBuffer(
        model?.meta?.window_frames ?: WindowBuffer.WINDOW_FRAMES,
        model?.meta?.window_seconds ?: WindowBuffer.WINDOW_SECONDS,
    )
    private val decoder = model?.let {
        SignDecoder(it.meta.classes, it.meta.decoder.threshold, it.meta.decoder.min_consecutive, it.meta.window_seconds)
    }
    private val stride = model?.meta?.decoder?.stride_frames ?: 6
    private val features = FloatArray(FrameFeatures.FRAME_FEATURES)
    private var window: Array<FloatArray>? = null
    private var lastProcessedS = -1.0
    private var lastHandS = -100.0
    private var active = false
    private var framesSinceClassify = 0
    private var fpsWindowStart = -1.0
    private var fpsCount = 0
    private var fps = 0f

    fun reset() {
        buffer.clear()
        decoder?.reset()
        active = false
    }

    fun process(frame: CameraFrame) {
        val t = frame.timestampNs / 1e9
        if (!active && lastProcessedS >= 0 && t - lastProcessedS < 1.0 / idleFps) return
        lastProcessedS = t

        val hands = tracker.detect(frame.bitmap, (frame.timestampNs / 1_000_000L))
        if (hands.isNotEmpty()) {
            lastHandS = t
            active = true
        } else if (active && t - lastHandS > idleAfterS) {
            reset()
        }
        FrameFeatures.compute(FrameFeatures.assignSlots(hands), frame.aspect, features)
        buffer.add(t, features)
        updateFps(t)
        listener.onStats(hands.size, fps, active)

        if (model == null || decoder == null || !active) return
        if (++framesSinceClassify < stride) return
        framesSinceClassify = 0
        val w = buffer.window(t, window ?: Array(buffer.frames) { FloatArray(FrameFeatures.FRAME_FEATURES) }.also { window = it })
        decoder.update(t, model.predict(w))?.let(listener::onSign)
    }

    private fun updateFps(t: Double) {
        if (fpsWindowStart < 0) fpsWindowStart = t
        fpsCount++
        if (t - fpsWindowStart >= 1.0) {
            fps = (fpsCount / (t - fpsWindowStart)).toFloat()
            fpsWindowStart = t
            fpsCount = 0
        }
    }
}
