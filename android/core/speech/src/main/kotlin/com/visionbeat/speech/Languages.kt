package com.visionbeat.speech

import java.util.Locale

/** VisionBeat languages, in product order. */
enum class Language(val code: String, val tag: String, val displayName: String) {
    ENGLISH("en", "en-IN", "English"),
    TELUGU("te", "te-IN", "తెలుగు"),
    HINDI("hi", "hi-IN", "हिन्दी");

    val locale: Locale get() = Locale.forLanguageTag(tag)

    companion object {
        fun fromCode(code: String?): Language = entries.firstOrNull { it.code == code } ?: ENGLISH
    }
}
