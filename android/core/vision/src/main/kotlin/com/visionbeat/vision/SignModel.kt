package com.visionbeat.vision

import android.content.Context
import android.util.Log
import com.visionbeat.signcore.ModelBundle
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * The trained sign classifier (visionbeat_sign.tflite + labels.json + model_meta.json) on LiteRT.
 *
 * Loaded from the app's files directory first (models/<camera>/, so a newer model can be
 * delivered as an update without reinstalling), then from assets (models/<camera>/).
 */
class SignModel private constructor(
    model: ByteBuffer,
    val labels: ModelBundle.Labels,
    val meta: ModelBundle.Meta,
    numThreads: Int,
) : Closeable {
    private val interpreter = Interpreter(model, Interpreter.Options().setNumThreads(numThreads))
    private val input = Array(1) { Array(meta.window_frames) { FloatArray(meta.features) } }
    private val output = Array(1) { FloatArray(meta.classes) }

    init {
        val outShape = interpreter.getOutputTensor(0).shape()
        require(outShape.last() == meta.classes) { "model has ${outShape.last()} classes, meta says ${meta.classes}" }
    }

    /** window: [window_frames][features] -> class probabilities. Not thread-safe. */
    fun predict(window: Array<FloatArray>): FloatArray {
        for (i in window.indices) window[i].copyInto(input[0][i])
        interpreter.run(input, output)
        return output[0].copyOf()
    }

    override fun close() = interpreter.close()

    companion object {
        private const val TAG = "SignModel"
        private const val MODEL = "visionbeat_sign.tflite"

        fun load(context: Context, camera: String = "rgb", numThreads: Int = 2): SignModel? {
            val dir = File(context.filesDir, "models/$camera")
            return try {
                if (File(dir, MODEL).exists()) {
                    fromParts(mapFile(File(dir, MODEL)), File(dir, "labels.json").readText(),
                        File(dir, "model_meta.json").readText(), numThreads)
                } else {
                    val base = "models/$camera"
                    val assets = context.assets
                    if (assets.list(base)?.contains(MODEL) != true) return null
                    val bytes = assets.open("$base/$MODEL").use { it.readBytes() }
                    val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
                    buffer.rewind()
                    fromParts(buffer, assets.open("$base/labels.json").bufferedReader().readText(),
                        assets.open("$base/model_meta.json").bufferedReader().readText(), numThreads)
                }
            } catch (e: Exception) {
                Log.e(TAG, "could not load sign model for $camera", e)
                null
            }
        }

        private fun fromParts(model: ByteBuffer, labels: String, meta: String, numThreads: Int): SignModel {
            val m = ModelBundle.parseMeta(meta)
            m.checkCompatible()
            return SignModel(model, ModelBundle.parseLabels(labels), m, numThreads)
        }

        private fun mapFile(f: File): MappedByteBuffer =
            FileInputStream(f).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }
    }
}
