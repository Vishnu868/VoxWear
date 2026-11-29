package com.visionbeat.speech

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer

/**
 * Continuous speech-to-text for live captions of the people around the wearer.
 * Uses the platform recogniser (on-device where the phone / glasses supports it).
 * Must be created and used on the main thread.
 */
class SpeechInput(
    context: Context,
    private val onText: (text: String, isFinal: Boolean) -> Unit,
    private val onError: (code: Int) -> Unit = {},
) {
    private val recognizer: SpeechRecognizer? =
        if (SpeechRecognizer.isRecognitionAvailable(context)) SpeechRecognizer.createSpeechRecognizer(context) else null
    private val handler = Handler(Looper.getMainLooper())
    private var language = Language.ENGLISH
    private var listening = false

    val available: Boolean get() = recognizer != null

    init {
        recognizer?.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onEvent(eventType: Int, params: Bundle?) {}

            override fun onPartialResults(partialResults: Bundle?) {
                first(partialResults)?.let { onText(it, false) }
            }

            override fun onResults(results: Bundle?) {
                first(results)?.let { onText(it, true) }
                restart(0)
            }

            override fun onError(error: Int) {
                if (error != SpeechRecognizer.ERROR_NO_MATCH && error != SpeechRecognizer.ERROR_SPEECH_TIMEOUT) onError(error)
                restart(if (error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY) 500 else 150)
            }
        })
    }

    fun start(language: Language) {
        this.language = language
        listening = true
        listen()
    }

    fun stop() {
        listening = false
        handler.removeCallbacksAndMessages(null)
        recognizer?.cancel()
    }

    fun destroy() {
        stop()
        recognizer?.destroy()
    }

    private fun restart(delayMs: Long) {
        if (listening) handler.postDelayed({ if (listening) listen() }, delayMs)
    }

    private fun listen() {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, language.tag)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        }
        recognizer?.startListening(intent)
    }

    private fun first(b: Bundle?): String? =
        b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.takeIf { it.isNotBlank() }
}
