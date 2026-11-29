package com.visionbeat.speech

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.MediaPlayer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.Closeable
import java.io.File
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.resume

/**
 * Text-to-speech in English, Telugu and Hindi, routed to a chosen output device.
 *
 * Android's TTS cannot pick an output device, so for a specific device (e.g. the clip-on speaker
 * that speaks for the wearer) the speech is synthesised to a file and played with MediaPlayer on
 * that device. With no device it plays on the default output.
 */
class SpeechOutput(context: Context) : Closeable {
    private val ready = CompletableDeferred<Boolean>()
    private val pending = ConcurrentHashMap<String, CompletableDeferred<Boolean>>()
    private val dir = File(context.cacheDir, "tts").apply { mkdirs() }
    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        ready.complete(status == TextToSpeech.SUCCESS)
    }

    init {
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String) {}
            override fun onDone(utteranceId: String) {
                pending.remove(utteranceId)?.complete(true)
            }

            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String) {
                pending.remove(utteranceId)?.complete(false)
            }

            override fun onError(utteranceId: String, errorCode: Int) {
                pending.remove(utteranceId)?.complete(false)
            }
        })
    }

    /** True if the phone / glasses has a voice installed for [language]. */
    suspend fun supports(language: Language): Boolean {
        if (!ready.await()) return false
        return tts.isLanguageAvailable(language.locale) >= TextToSpeech.LANG_AVAILABLE
    }

    /** Speak and suspend until finished. Returns false if speech failed. */
    suspend fun speak(text: String, language: Language, device: AudioDeviceInfo? = null): Boolean {
        if (text.isBlank() || !ready.await()) return false
        tts.language = language.locale
        val id = UUID.randomUUID().toString()
        val done = CompletableDeferred<Boolean>().also { pending[id] = it }
        if (device == null) {
            tts.speak(text, TextToSpeech.QUEUE_ADD, null, id)
            return done.await()
        }
        val file = File(dir, "$id.wav")
        tts.synthesizeToFile(text, null, file, id)
        if (!done.await()) return false
        return try {
            play(file, device)
        } finally {
            file.delete()
        }
    }

    private suspend fun play(file: File, device: AudioDeviceInfo): Boolean = suspendCancellableCoroutine { cont ->
        val player = MediaPlayer()
        try {
            player.setAudioAttributes(AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            player.setDataSource(file.path)
            player.setPreferredDevice(device)
            player.setOnCompletionListener { it.release(); if (cont.isActive) cont.resume(true) }
            player.setOnErrorListener { mp, _, _ -> mp.release(); if (cont.isActive) cont.resume(false); true }
            player.prepare()
            player.start()
            cont.invokeOnCancellation { runCatching { player.stop(); player.release() } }
        } catch (e: Exception) {
            Log.e("SpeechOutput", "playback failed", e)
            player.release()
            cont.resume(false)
        }
    }

    fun stop() {
        tts.stop()
    }

    override fun close() {
        tts.shutdown()
    }
}
