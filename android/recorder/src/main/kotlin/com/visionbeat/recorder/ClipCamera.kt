package com.visionbeat.recorder

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Range
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.io.File

/**
 * Rear camera, 4:3 (same as the glasses), 30 FPS, no audio. Records fixed-length clips.
 */
class ClipCamera(private val context: Context) {
    private var videoCapture: VideoCapture<Recorder>? = null
    private var recording: Recording? = null
    private val main = Handler(Looper.getMainLooper())

    fun bind(owner: LifecycleOwner, previewView: PreviewView) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val recorder = Recorder.Builder()
                .setQualitySelector(QualitySelector.from(Quality.HD, FallbackStrategy.lowerQualityOrHigherThan(Quality.SD)))
                .setAspectRatio(AspectRatio.RATIO_4_3)
                .build()
            val capture = VideoCapture.Builder(recorder).setTargetFrameRate(Range(30, 30)).build()
            videoCapture = capture
            provider.unbindAll()
            provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, capture)
        }, ContextCompat.getMainExecutor(context))
    }

    /** Record [seconds] of video to [file]; [onDone] gets true if the clip was saved. */
    fun record(file: File, seconds: Double, onDone: (Boolean) -> Unit) {
        val capture = videoCapture ?: return onDone(false)
        if (recording != null) return onDone(false)
        recording = capture.output
            .prepareRecording(context, FileOutputOptions.Builder(file).build())
            .start(ContextCompat.getMainExecutor(context)) { event ->
                if (event is VideoRecordEvent.Finalize) {
                    recording = null
                    val ok = !event.hasError() && file.exists() && file.length() > 0
                    if (!ok) file.delete()
                    onDone(ok)
                }
            }
        main.postDelayed({ recording?.stop() }, (seconds * 1000).toLong())
    }

    fun cancel() {
        main.removeCallbacksAndMessages(null)
        recording?.stop()
    }
}
