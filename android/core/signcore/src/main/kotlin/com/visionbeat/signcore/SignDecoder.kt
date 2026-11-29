package com.visionbeat.signcore

/**
 * Stream of window predictions -> sign events. MIRROR OF ml/visionbeat_ml/streaming.py.
 *
 * Emits a sign once when the same non-background class wins with probability >= threshold for
 * [minConsecutive] evaluations in a row; holding the sign does not repeat it.
 */
class SignDecoder(
    private val numClasses: Int,
    private val threshold: Float = 0.6f,
    private val minConsecutive: Int = 2,
    private val windowSeconds: Double = WindowBuffer.WINDOW_SECONDS,
) {
    data class Event(
        val classId: Int,
        val confidence: Float,
        val top3: List<Pair<Int, Float>>,
        val startS: Double,
        val endS: Double,
    )

    private var runClass = -1
    private var runStart = 0.0
    private var runCount = 0
    private var runEmitted = false
    private val runSum = DoubleArray(numClasses)

    fun reset() {
        runClass = -1
    }

    fun update(tEnd: Double, probs: FloatArray): Event? {
        require(probs.size == numClasses)
        var top = 0
        for (i in 1 until numClasses) if (probs[i] > probs[top]) top = i
        if (top == BACKGROUND || probs[top] < threshold) {
            runClass = -1
            return null
        }
        if (runClass != top) {
            runClass = top
            runStart = tEnd - windowSeconds
            runCount = 0
            runEmitted = false
            runSum.fill(0.0)
        }
        runCount++
        for (i in 0 until numClasses) runSum[i] += probs[i].toDouble()
        if (runEmitted || runCount < minConsecutive) return null
        runEmitted = true
        val mean = DoubleArray(numClasses) { runSum[it] / runCount }
        val top3 = mean.indices.filter { it != BACKGROUND }
            .sortedWith(compareByDescending<Int> { mean[it] }.thenBy { it })
            .take(3)
            .map { it to mean[it].toFloat() }
        return Event(top, mean[top].toFloat(), top3, runStart, tEnd)
    }

    companion object {
        const val BACKGROUND = 0
    }
}
