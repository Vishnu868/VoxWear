package com.visionbeat.cloud

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.util.Base64
import java.util.concurrent.TimeUnit

/** Client for the VisionBeat cloud API (backend/). All calls are safe to make from any thread. */
class VisionBeatApi(
    baseUrl: String,
    private val deviceKey: String,
    private val http: OkHttpClient = defaultClient(),
) {
    private val base = baseUrl.trimEnd('/')

    @Serializable
    data class Turn(val speaker: String, val text: String)

    @Serializable
    private data class ComposeRequest(val glosses: List<String>, val language: String, val recent: List<Turn>)

    @Serializable
    private data class TranslateRequest(val text: String, val target: String)

    @Serializable
    private data class DescribeRequest(val image_base64: String, val media_type: String, val language: String, val mode: String)

    @Serializable
    private data class TextResponse(val text: String)

    class ApiException(val status: Int, message: String) : IOException(message)

    /** Sign glosses -> a natural sentence in [language] ("en" / "te" / "hi"). */
    suspend fun compose(glosses: List<String>, language: String, recent: List<Turn> = emptyList()): Result<String> =
        post("/v1/compose", json.encodeToString(ComposeRequest(glosses, language, recent.takeLast(10))))

    suspend fun translate(text: String, target: String): Result<String> =
        post("/v1/translate", json.encodeToString(TranslateRequest(text, target)))

    /** mode = "scene" (describe surroundings) or "read_text". */
    suspend fun describe(jpeg: ByteArray, language: String, mode: String): Result<String> =
        post("/v1/describe", json.encodeToString(
            DescribeRequest(Base64.getEncoder().encodeToString(jpeg), "image/jpeg", language, mode)))

    private suspend fun post(path: String, body: String): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val request = Request.Builder()
                .url(base + path)
                .header("X-Device-Key", deviceKey)
                .post(body.toRequestBody(JSON))
                .build()
            http.newCall(request).execute().use { response ->
                val text = response.body?.string().orEmpty()
                if (!response.isSuccessful) throw ApiException(response.code, "HTTP ${response.code}")
                json.decodeFromString<TextResponse>(text).text
            }
        }
    }

    companion object {
        private val JSON = "application/json".toMediaType()
        private val json = Json { ignoreUnknownKeys = true }

        fun defaultClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(45, TimeUnit.SECONDS)
            .build()
    }
}
