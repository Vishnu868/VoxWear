package com.visionbeat.app

import android.content.Context
import com.visionbeat.speech.Language

/** User settings. The device key identifies this install to the VisionBeat cloud API. */
class AppSettings(context: Context) {
    private val prefs = context.getSharedPreferences("visionbeat", Context.MODE_PRIVATE)

    var language: Language
        get() = Language.fromCode(prefs.getString("language", "en"))
        set(value) = prefs.edit().putString("language", value.code).apply()

    var serverUrl: String
        get() = prefs.getString("server_url", "").orEmpty()
        set(value) = prefs.edit().putString("server_url", value.trim()).apply()

    var deviceKey: String
        get() = prefs.getString("device_key", "").orEmpty()
        set(value) = prefs.edit().putString("device_key", value.trim()).apply()

    val cloudConfigured: Boolean get() = serverUrl.isNotBlank() && deviceKey.isNotBlank()
}
