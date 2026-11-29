package com.visionbeat.signcore

/**
 * Collects recognised signs into one utterance. The utterance is complete when the wearer pauses
 * (no new sign for [pauseSeconds]) or it reaches [maxSigns]. The glasses then turn it into a
 * sentence and speak it.
 */
class UtteranceBuilder(
    private val pauseSeconds: Double = 1.5,
    private val maxSigns: Int = 12,
) {
    private val signs = mutableListOf<Int>()
    private var lastS = 0.0

    val current: List<Int> get() = signs.toList()

    fun add(classId: Int, timeS: Double): List<Int>? {
        signs += classId
        lastS = timeS
        return if (signs.size >= maxSigns) take() else null
    }

    /** Call regularly; returns the finished utterance once the wearer has paused. */
    fun poll(nowS: Double): List<Int>? =
        if (signs.isNotEmpty() && nowS - lastS >= pauseSeconds) take() else null

    fun undoLast(): Boolean = signs.removeLastOrNull() != null

    fun clear() = signs.clear()

    private fun take(): List<Int> = signs.toList().also { signs.clear() }
}
