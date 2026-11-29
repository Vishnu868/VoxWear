package com.visionbeat.signcore

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/** Compares the Kotlin port against golden vectors produced by the Python pipeline. */
class GoldenTest {
    private fun load(name: String): JsonObject {
        val text = javaClass.getResource("/golden/$name")!!.readText()
        return Json.parseToJsonElement(text).jsonObject
    }

    private fun JsonElement.floats(): FloatArray = jsonArray.map { it.jsonPrimitive.double.toFloat() }.toFloatArray()

    @Test
    fun featuresMatchPython() {
        for (case in load("features.json")["cases"]!!.jsonArray) {
            val c = case.jsonObject
            val lm = c["landmarks"]!!.jsonArray
            val present = c["present"]!!.jsonArray.map { it.jsonPrimitive.boolean }
            val slots = arrayOfNulls<FloatArray>(2)
            for (s in 0..1) {
                if (present[s]) slots[s] = lm[s].jsonArray.flatMap { p -> p.jsonArray.map { it.jsonPrimitive.double.toFloat() } }.toFloatArray()
            }
            val got = FrameFeatures.compute(slots, c["aspect"]!!.jsonPrimitive.double.toFloat())
            val want = c["features"]!!.floats()
            assertEquals(want.size, got.size)
            for (i in want.indices) assertEquals("feature $i", want[i], got[i], 2e-4f + 1e-4f * kotlin.math.abs(want[i]))
        }
    }

    @Test
    fun windowMatchesPython() {
        val w = load("window.json")
        val times = w["timestamps"]!!.jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
        val feats = w["features"]!!.jsonArray.map { it.floats() }.toTypedArray()
        val got = WindowBuffer.resample(times, feats, w["t_end"]!!.jsonPrimitive.double,
            w["frames"]!!.jsonPrimitive.int, w["seconds"]!!.jsonPrimitive.double)
        val want = w["window"]!!.jsonArray.map { it.floats() }
        for (k in want.indices) for (j in want[k].indices) assertEquals("row $k col $j", want[k][j], got[k][j], 1e-5f)
    }

    @Test
    fun decoderMatchesPython() {
        val d = load("decoder.json")
        val dec = SignDecoder(d["num_classes"]!!.jsonPrimitive.int, d["threshold"]!!.jsonPrimitive.double.toFloat(),
            d["min_consecutive"]!!.jsonPrimitive.int, d["window_seconds"]!!.jsonPrimitive.double)
        for (step in d["steps"]!!.jsonArray) {
            val s = step.jsonObject
            val ev = dec.update(s["t"]!!.jsonPrimitive.double, s["probs"]!!.floats())
            val want = s["event"]
            if (want == null || want is JsonNull) {
                assertNull(ev)
            } else {
                val wo = want.jsonObject
                assertNotNull(ev)
                assertEquals(wo["class_id"]!!.jsonPrimitive.int, ev!!.classId)
                assertEquals(wo["confidence"]!!.jsonPrimitive.double.toFloat(), ev.confidence, 1e-4f)
                assertEquals(wo["start_s"]!!.jsonPrimitive.double, ev.startS, 1e-6)
                assertEquals(wo["end_s"]!!.jsonPrimitive.double, ev.endS, 1e-6)
                val top3 = (wo["top3"] as JsonArray).map { it.jsonArray[0].jsonPrimitive.int }
                assertEquals(top3, ev.top3.map { it.first })
            }
        }
    }
}
