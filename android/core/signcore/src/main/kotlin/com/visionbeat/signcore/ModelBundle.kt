package com.visionbeat.signcore

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** labels.json and model_meta.json written by `visionbeat-ml export`. */
object ModelBundle {
    private val json = Json { ignoreUnknownKeys = true }

    @Serializable
    data class Label(val id: Int, val gloss: String, val category: String = "", val text: Map<String, String> = emptyMap())

    @Serializable
    data class Labels(val labels: List<Label>) {
        fun gloss(id: Int): String = labels.getOrNull(id)?.gloss ?: "?"

        /** Word for a sign in a language, falling back to English, then the gloss. */
        fun word(id: Int, language: String): String {
            val l = labels.getOrNull(id) ?: return "?"
            return l.text[language]?.takeIf { it.isNotBlank() }
                ?: l.text["en"]?.takeIf { it.isNotBlank() }
                ?: l.gloss.lowercase().replace('_', ' ')
        }
    }

    @Serializable
    data class Decoder(val threshold: Float = 0.6f, val min_consecutive: Int = 2, val stride_frames: Int = 6)

    @Serializable
    data class Meta(
        val format_version: Int,
        val feature_version: Int,
        val model_name: String = "",
        val camera: String = "rgb",
        val window_frames: Int,
        val window_seconds: Double,
        val features: Int,
        val classes: Int,
        val decoder: Decoder = Decoder(),
    ) {
        fun checkCompatible() {
            require(format_version == FORMAT_VERSION) { "unsupported model format $format_version" }
            require(feature_version == FEATURE_VERSION) { "model expects feature version $feature_version" }
            require(features == FrameFeatures.FRAME_FEATURES) { "model expects $features features" }
        }
    }

    const val FORMAT_VERSION = 1
    const val FEATURE_VERSION = 1

    fun parseLabels(text: String): Labels = json.decodeFromString(Labels.serializer(), text)
    fun parseMeta(text: String): Meta = json.decodeFromString(Meta.serializer(), text)
}
