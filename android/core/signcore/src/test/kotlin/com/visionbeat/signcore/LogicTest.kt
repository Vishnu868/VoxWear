package com.visionbeat.signcore

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LogicTest {
    private fun hand(x: Float) = FrameFeatures.DetectedHand(FloatArray(63) { if (it % 3 == 0) x else 0.5f }, null)

    @Test
    fun slotsUseLabelsThenPosition() {
        val a = FrameFeatures.DetectedHand(FloatArray(63) { 0.3f }, "Right")
        val b = FrameFeatures.DetectedHand(FloatArray(63) { 0.7f }, "Left")
        val s = FrameFeatures.assignSlots(listOf(a, b))
        assertArrayEquals(b.points, s[0], 0f)
        assertArrayEquals(a.points, s[1], 0f)
        val byPos = FrameFeatures.assignSlots(listOf(hand(0.8f), hand(0.2f)))
        assertEquals(0.2f, byPos[0]!![0], 0f)
        assertNull(FrameFeatures.assignSlots(emptyList())[0])
    }

    @Test
    fun utterancesCompleteOnPause() {
        val u = UtteranceBuilder(pauseSeconds = 1.0)
        assertNull(u.add(5, 0.0))
        assertNull(u.add(7, 0.5))
        assertNull(u.poll(1.2))
        assertEquals(listOf(5, 7), u.poll(1.6))
        assertNull(u.poll(5.0))
    }

    @Test
    fun labelsFallBackToEnglishThenGloss() {
        val labels = ModelBundle.parseLabels(
            """{"labels":[{"id":0,"gloss":"_background","text":{}},
               {"id":1,"gloss":"WATER","category":"need","text":{"en":"water","te":"నీళ్ళు","hi":""}},
               {"id":2,"gloss":"THANK_YOU","text":{}}]}"""
        )
        assertEquals("నీళ్ళు", labels.word(1, "te"))
        assertEquals("water", labels.word(1, "hi"))
        assertEquals("thank you", labels.word(2, "en"))
    }
}
