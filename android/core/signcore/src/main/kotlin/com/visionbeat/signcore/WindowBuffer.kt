package com.visionbeat.signcore

/**
 * Recent frame features with timestamps, resampled into fixed model windows.
 * MIRROR OF ml/visionbeat_ml/windows.py ("sample and hold").
 */
class WindowBuffer(
    val frames: Int = WINDOW_FRAMES,
    val seconds: Double = WINDOW_SECONDS,
    private val featureSize: Int = FrameFeatures.FRAME_FEATURES,
) {
    private val times = ArrayDeque<Double>()
    private val feats = ArrayDeque<FloatArray>()

    val size: Int get() = times.size

    fun clear() {
        times.clear()
        feats.clear()
    }

    /** Add a frame. Timestamps must not go backwards. The array is copied. */
    fun add(timestampS: Double, features: FloatArray) {
        require(features.size == featureSize)
        if (times.isNotEmpty() && timestampS < times.last()) return
        times.addLast(timestampS)
        feats.addLast(features.copyOf())
        // keep one frame older than the window so the first sample can hold it
        while (times.size > 2 && times[1] < timestampS - seconds - 0.5) {
            times.removeFirst()
            feats.removeFirst()
        }
    }

    /** Window ending at [tEnd]: [frames] rows of [featureSize] values. */
    fun window(tEnd: Double, out: Array<FloatArray> = Array(frames) { FloatArray(featureSize) }): Array<FloatArray> {
        val step = seconds / (frames - 1)
        var idx = -1
        for (k in 0 until frames) {
            val t = tEnd - seconds + step * k + 1e-6
            while (idx + 1 < times.size && times[idx + 1] <= t) idx++
            if (idx >= 0) feats[idx].copyInto(out[k]) else out[k].fill(0f)
        }
        return out
    }

    companion object {
        const val WINDOW_FRAMES = 48
        const val WINDOW_SECONDS = 2.0

        /** Stateless version used by the golden test. */
        fun resample(times: DoubleArray, features: Array<FloatArray>, tEnd: Double, frames: Int, seconds: Double): Array<FloatArray> {
            val b = WindowBuffer(frames, seconds, features.firstOrNull()?.size ?: 0)
            for (i in times.indices) b.add(times[i], features[i])
            return b.window(tEnd)
        }
    }
}
