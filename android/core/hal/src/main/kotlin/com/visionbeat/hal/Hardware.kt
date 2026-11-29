package com.visionbeat.hal

import android.content.Context
import android.graphics.Bitmap
import android.media.AudioDeviceInfo
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.flow.StateFlow

/**
 * Hardware abstraction layer.
 *
 * The rest of VisionBeat never talks to a camera, display or speaker directly; it uses these
 * interfaces. Today they are implemented with the phone's hardware (Phone*.kt). When the glasses
 * arrive, add Glasses* implementations (Camera2 RGB + IR paths, the in-lens display, the temple
 * and clip-on speakers, the wake button) and return them from [HardwareFactory]. Nothing else
 * needs to change.
 */

/** One camera frame, already rotated upright. */
class CameraFrame(
    val bitmap: Bitmap,
    val timestampNs: Long,
    val infrared: Boolean,
) {
    val aspect: Float get() = bitmap.width.toFloat() / bitmap.height
}

interface FrameSource {
    val name: String
    val infrared: Boolean

    /** Start delivering frames (about 640x480, 4:3) on a background thread. */
    fun start(owner: LifecycleOwner, onFrame: (CameraFrame) -> Unit)
    fun stop()

    /** A full-resolution still photo as JPEG, for scene description and text reading. */
    suspend fun captureStill(): ByteArray?
}

/** What is shown inside the lens (single colour, single lens on the glasses). */
data class LensContent(
    val primary: String = "",
    val secondary: String = "",
    val status: String = "",
)

interface LensDisplay {
    fun show(content: LensContent)
    fun clear() = show(LensContent())
}

/** Where audio goes. Public = heard by the people around (clip-on speaker). Private = wearer only. */
interface AudioRouter {
    fun publicDevice(): AudioDeviceInfo?
    fun privateDevice(): AudioDeviceInfo?
}

/** The camera only runs while the glasses are awake (wake button, wake gesture or voice). */
interface WakeSource {
    val awake: StateFlow<Boolean>
    fun setAwake(value: Boolean)
    fun toggle() = setAwake(!awake.value)
}

class Hardware(
    val camera: FrameSource,
    val irCamera: FrameSource?,
    val display: LensDisplay,
    val audio: AudioRouter,
    val wake: WakeSource,
)

object HardwareFactory {
    fun create(context: Context): Hardware {
        val app = context.applicationContext
        // TODO(glasses): detect the VisionBeat glasses (e.g. Build.MODEL) and return Glasses* here.
        return Hardware(
            camera = PhoneCameraSource(app),
            irCamera = null,
            display = PreviewLensDisplay(),
            audio = PhoneAudioRouter(app),
            wake = SoftwareWakeSource(),
        )
    }
}
