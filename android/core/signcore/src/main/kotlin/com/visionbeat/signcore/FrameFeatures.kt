package com.visionbeat.signcore

import kotlin.math.sqrt

/**
 * Per-frame hand features. MIRROR OF ml/visionbeat_ml/features.py: change both together and
 * re-export the golden vectors (`visionbeat-ml golden`).
 *
 * A hand is 21 landmarks as a FloatArray(63) of (x, y, z) in normalised image coordinates.
 * Slot 0 = "Left", slot 1 = "Right" for a world-facing (non-mirrored) camera.
 */
object FrameFeatures {
    const val NUM_LANDMARKS = 21
    const val WRIST = 0
    const val MIDDLE_MCP = 9
    const val HAND_FEATURES = 66
    const val FRAME_FEATURES = HAND_FEATURES * 2 + 2
    const val LEFT = 0
    const val RIGHT = 1
    private const val EPS = 1e-6f
    private const val INTER_HAND_SCALE = 0.1f

    class DetectedHand(val points: FloatArray, val label: String?) {
        init { require(points.size == NUM_LANDMARKS * 3) }
        val wristX: Float get() = points[WRIST * 3]
    }

    /** Put up to two detected hands into the (Left, Right) slots; null = no hand in that slot. */
    fun assignSlots(hands: List<DetectedHand>): Array<FloatArray?> {
        val slots = arrayOfNulls<FloatArray>(2)
        val h = hands.take(2)
        when (h.size) {
            0 -> Unit
            1 -> slots[if (h[0].label == "Right") RIGHT else LEFT] = h[0].points
            else -> {
                val labels = setOf(h[0].label, h[1].label)
                val firstSlot = if (labels == setOf("Left", "Right")) {
                    if (h[0].label == "Left") LEFT else RIGHT
                } else {
                    if (h[0].wristX <= h[1].wristX) LEFT else RIGHT
                }
                slots[firstSlot] = h[0].points
                slots[1 - firstSlot] = h[1].points
            }
        }
        return slots
    }

    /** slots from [assignSlots], aspect = image width / height. */
    fun compute(slots: Array<FloatArray?>, aspect: Float, out: FloatArray = FloatArray(FRAME_FEATURES)): FloatArray {
        out.fill(0f)
        val scales = FloatArray(2)
        val wristX = FloatArray(2)
        val wristY = FloatArray(2)
        for (s in 0..1) {
            val pts = slots[s] ?: continue
            val base = s * HAND_FEATURES
            out[base] = 1f
            out[base + 1] = pts[WRIST * 3] - 0.5f
            out[base + 2] = pts[WRIST * 3 + 1] - 0.5f
            val wx = pts[WRIST * 3] * aspect
            val wy = pts[WRIST * 3 + 1]
            val wz = pts[WRIST * 3 + 2] * aspect
            val dx = pts[MIDDLE_MCP * 3] * aspect - wx
            val dy = pts[MIDDLE_MCP * 3 + 1] - wy
            val scale = sqrt(dx * dx + dy * dy) + EPS
            for (i in 0 until NUM_LANDMARKS) {
                out[base + 3 + i * 3] = (pts[i * 3] * aspect - wx) / scale
                out[base + 3 + i * 3 + 1] = (pts[i * 3 + 1] - wy) / scale
                out[base + 3 + i * 3 + 2] = (pts[i * 3 + 2] * aspect - wz) / scale
            }
            scales[s] = scale
            wristX[s] = wx
            wristY[s] = wy
        }
        if (slots[LEFT] != null && slots[RIGHT] != null) {
            val mean = 0.5f * (scales[LEFT] + scales[RIGHT])
            out[HAND_FEATURES * 2] = (wristX[RIGHT] - wristX[LEFT]) / mean * INTER_HAND_SCALE
            out[HAND_FEATURES * 2 + 1] = (wristY[RIGHT] - wristY[LEFT]) / mean * INTER_HAND_SCALE
        }
        return out
    }
}
