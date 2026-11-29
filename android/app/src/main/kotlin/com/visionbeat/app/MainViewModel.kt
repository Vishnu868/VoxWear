package com.visionbeat.app

import android.app.Application
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import com.visionbeat.cloud.VisionBeatApi
import com.visionbeat.hal.HardwareFactory
import com.visionbeat.hal.LensContent
import com.visionbeat.hal.PreviewLensDisplay
import com.visionbeat.signcore.SignDecoder
import com.visionbeat.signcore.UtteranceBuilder
import com.visionbeat.speech.Language
import com.visionbeat.speech.SpeechInput
import com.visionbeat.speech.SpeechOutput
import com.visionbeat.vision.HandTracker
import com.visionbeat.vision.SignEngine
import com.visionbeat.vision.SignModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class Mode(val title: String) {
    SIGN("Sign → Voice"),     // wearer signs, glasses speak for them
    CAPTIONS("Captions"),     // others speak, wearer reads captions in the lens
    SEE("See for me"),        // describe the scene or read text aloud
}

data class UiState(
    val awake: Boolean = false,
    val mode: Mode = Mode.SIGN,
    val language: Language = Language.ENGLISH,
    val handsVisible: Int = 0,
    val fps: Float = 0f,
    val tracking: Boolean = false,
    val status: String = "Loading…",
    val signModelLoaded: Boolean = false,
    val currentSigns: List<String> = emptyList(),
    val history: List<VisionBeatApi.Turn> = emptyList(),
    val busy: Boolean = false,
    val cloudConfigured: Boolean = false,
    val serverUrl: String = "",
    val deviceKey: String = "",
)

/**
 * Wires the hardware layer, sign engine, speech and cloud together. All state changes happen on
 * the main thread except [onStats], which only updates the observable state.
 */
class MainViewModel(app: Application) : AndroidViewModel(app), SignEngine.Listener {
    private val settings = AppSettings(app)
    private val hardware = HardwareFactory.create(app)
    val lens: StateFlow<LensContent> = (hardware.display as PreviewLensDisplay).state

    private val _ui = MutableStateFlow(
        UiState(language = settings.language, cloudConfigured = settings.cloudConfigured,
            serverUrl = settings.serverUrl, deviceKey = settings.deviceKey)
    )
    val ui: StateFlow<UiState> = _ui.asStateFlow()

    private val speechOut = SpeechOutput(app)
    private var speechIn: SpeechInput? = null
    private var tracker: HandTracker? = null
    private var model: SignModel? = null
    @Volatile private var engine: SignEngine? = null
    private val utterance = UtteranceBuilder()
    private var owner: LifecycleOwner? = null
    private var cameraAllowed = false
    private var cameraRunning = false
    private var api: VisionBeatApi? = buildApi()

    init {
        viewModelScope.launch {
            val (t, m) = withContext(Dispatchers.Default) {
                runCatching { HandTracker(app) }.getOrNull() to SignModel.load(app, "rgb")
            }
            tracker = t
            model = m
            if (t != null) engine = SignEngine(t, m, this@MainViewModel)
            val status = when {
                t == null -> "Hand tracker failed to load"
                m == null -> "No sign model installed yet: hand tracking only"
                else -> "Ready · ${m.meta.classes - 1} signs · ${t.delegate}"
            }
            _ui.update { it.copy(status = status, signModelLoaded = m != null) }
            showIdle()
            refreshCamera()
        }
        viewModelScope.launch {
            while (isActive) {
                delay(200)
                utterance.poll(nowS())?.let { finishUtterance(it) }
            }
        }
        viewModelScope.launch {
            hardware.wake.awake.collect { awake ->
                _ui.update { it.copy(awake = awake) }
                refreshCamera()
                refreshCaptions()
                if (!awake) {
                    utterance.clear()
                    _ui.update { it.copy(currentSigns = emptyList(), handsVisible = 0, tracking = false) }
                }
                showIdle()
            }
        }
    }

    // ---- lifecycle -------------------------------------------------------------------------

    fun attach(owner: LifecycleOwner) {
        this.owner = owner
        refreshCamera()
    }

    fun detach(owner: LifecycleOwner) {
        if (this.owner === owner) {
            stopCamera()
            this.owner = null
        }
    }

    fun onPermissions(camera: Boolean, microphone: Boolean) {
        cameraAllowed = camera
        if (!microphone) _ui.update { it.copy(status = "Microphone permission is needed for captions") }
        refreshCamera()
    }

    override fun onCleared() {
        stopCamera()
        speechIn?.destroy()
        speechOut.close()
        tracker?.close()
        model?.close()
    }

    // ---- user actions ----------------------------------------------------------------------

    fun toggleWake() = hardware.wake.toggle()

    fun setMode(mode: Mode) {
        _ui.update { it.copy(mode = mode) }
        utterance.clear()
        refreshCamera()
        refreshCaptions()
        showIdle()
    }

    fun setLanguage(language: Language) {
        settings.language = language
        _ui.update { it.copy(language = language) }
        refreshCaptions(restart = true)
        viewModelScope.launch {
            if (!speechOut.supports(language)) {
                show("No ${language.displayName} voice installed. Install it in Android text-to-speech settings.")
            }
        }
    }

    fun saveCloudSettings(url: String, key: String) {
        settings.serverUrl = url
        settings.deviceKey = key
        api = buildApi()
        _ui.update { it.copy(cloudConfigured = settings.cloudConfigured, serverUrl = settings.serverUrl, deviceKey = settings.deviceKey) }
    }

    fun undoLastSign() {
        utterance.undoLast()
        publishCurrentSigns()
    }

    fun clearSigns() {
        utterance.clear()
        publishCurrentSigns()
    }

    /** "See for me": mode = "scene" or "read_text". */
    fun describe(mode: String) = viewModelScope.launch {
        val client = api ?: return@launch show("Add the cloud server in Settings to use this.")
        if (!_ui.value.awake) return@launch show("Wake the glasses first.")
        _ui.update { it.copy(busy = true) }
        show(if (mode == "scene") "Looking…" else "Reading…")
        val jpeg = hardware.camera.captureStill()
        val language = _ui.value.language
        val text = if (jpeg == null) "The camera is not ready." else
            client.describe(jpeg, language.code, mode).getOrElse { "Sorry, I could not do that right now." }
        show(text)
        speechOut.speak(text, language, hardware.audio.privateDevice())
        _ui.update { it.copy(busy = false) }
    }

    // ---- sign engine callbacks -------------------------------------------------------------

    override fun onStats(handsVisible: Int, fps: Float, active: Boolean) {
        _ui.update { it.copy(handsVisible = handsVisible, fps = fps, tracking = active) }
    }

    override fun onSign(event: SignDecoder.Event) {
        viewModelScope.launch {
            if (_ui.value.mode != Mode.SIGN || !_ui.value.awake) return@launch
            utterance.add(event.classId, nowS())?.let { finishUtterance(it) }
            publishCurrentSigns()
        }
    }

    // ---- internals -------------------------------------------------------------------------

    private fun finishUtterance(ids: List<Int>) {
        val m = model ?: return
        viewModelScope.launch {
            val language = _ui.value.language
            val glosses = ids.map { m.labels.gloss(it) }
            val offline = ids.joinToString(" ") { m.labels.word(it, language.code) }
            _ui.update { it.copy(busy = true, currentSigns = emptyList()) }
            val sentence = api?.compose(glosses, language.code, _ui.value.history)?.getOrNull() ?: offline
            hardware.display.show(LensContent(primary = sentence, status = "speaking"))
            addTurn("wearer", sentence)
            speechOut.speak(sentence, language, hardware.audio.publicDevice())
            _ui.update { it.copy(busy = false) }
        }
    }

    private fun publishCurrentSigns() {
        val m = model ?: return
        val words = utterance.current.map { m.labels.word(it, _ui.value.language.code) }
        _ui.update { it.copy(currentSigns = words) }
        hardware.display.show(LensContent(primary = words.joinToString(" "), status = if (words.isEmpty()) "" else "signing…"))
    }

    private fun onCaption(text: String, isFinal: Boolean) {
        hardware.display.show(LensContent(primary = text, status = if (isFinal) "" else "…"))
        if (isFinal) addTurn("other", text)
    }

    private fun addTurn(speaker: String, text: String) {
        _ui.update { it.copy(history = (it.history + VisionBeatApi.Turn(speaker, text)).takeLast(20)) }
    }

    private fun refreshCamera() {
        val s = _ui.value
        val want = s.awake && s.mode != Mode.CAPTIONS && cameraAllowed && owner != null && engine != null
        if (want && !cameraRunning) {
            val e = engine ?: return
            engine?.reset()
            hardware.camera.start(owner!!) { frame -> e.process(frame) }
            cameraRunning = true
        } else if (!want && cameraRunning) {
            stopCamera()
        }
    }

    private fun stopCamera() {
        if (cameraRunning) hardware.camera.stop()
        cameraRunning = false
    }

    private fun refreshCaptions(restart: Boolean = false) {
        val s = _ui.value
        val want = s.awake && s.mode == Mode.CAPTIONS
        if (want) {
            val input = speechIn ?: SpeechInput(getApplication<Application>(), ::onCaption) { code ->
                _ui.update { it.copy(status = "Speech recognition error $code") }
            }.also { speechIn = it }
            if (!input.available) return show("Speech recognition is not available on this device.")
            if (restart) input.stop()
            input.start(s.language)
        } else {
            speechIn?.stop()
        }
    }

    private fun showIdle() {
        val s = _ui.value
        val text = when {
            !s.awake -> "Sleeping · press Wake"
            s.mode == Mode.SIGN && !s.signModelLoaded -> "Hand tracking on · no sign model yet"
            s.mode == Mode.SIGN -> "Ready · sign in front of your chest"
            s.mode == Mode.CAPTIONS -> "Listening…"
            else -> "Tap Describe or Read text"
        }
        hardware.display.show(LensContent(primary = "", status = text))
    }

    private fun show(text: String) = hardware.display.show(LensContent(primary = text))

    private fun buildApi(): VisionBeatApi? =
        if (settings.cloudConfigured) VisionBeatApi(settings.serverUrl, settings.deviceKey) else null

    private fun nowS(): Double = SystemClock.elapsedRealtime() / 1000.0
}
