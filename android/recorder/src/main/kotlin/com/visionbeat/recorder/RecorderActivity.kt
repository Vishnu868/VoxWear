package com.visionbeat.recorder

import android.Manifest
import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import kotlinx.coroutines.delay

/**
 * VisionBeat dataset recorder.
 *
 * Mount the phone at the temple (or on a cap brim) with the REAR camera facing forward, like the
 * glasses camera. Sign with your hands in front of your chest. Each tap of Record gives a
 * 3-2-1 countdown, then records one clip of the selected sign.
 */
class RecorderActivity : ComponentActivity() {
    private lateinit var dataset: Dataset
    private lateinit var camera: ClipCamera
    private var cameraGranted by mutableStateOf(false)

    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { cameraGranted = it }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        dataset = Dataset(this)
        camera = ClipCamera(this)
        permission.launch(Manifest.permission.CAMERA)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize(), color = Color(0xFF101214)) {
                    var session by remember { mutableStateOf<Session?>(null) }
                    val s = session
                    if (s == null) SetupScreen(onStart = { session = it }, onExport = ::export, total = dataset.totalClips())
                    else if (cameraGranted) RecordScreen(s, onDone = { session = null })
                    else Text("Camera permission is needed.", Modifier.padding(24.dp))
                }
            }
        }
    }

    override fun onPause() {
        camera.cancel()
        super.onPause()
    }

    private fun export() {
        Toast.makeText(this, "Preparing zip…", Toast.LENGTH_SHORT).show()
        Thread {
            val zip = dataset.exportZip()
            runOnUiThread {
                val uri = FileProvider.getUriForFile(this, "$packageName.files", zip)
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "application/zip"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(send, "Upload clips"))
            }
        }.start()
    }

    @Composable
    private fun SetupScreen(onStart: (Session) -> Unit, onExport: () -> Unit, total: Int) {
        var signer by remember { mutableStateOf("") }
        var consentId by remember { mutableStateOf("") }
        var consent by remember { mutableStateOf(false) }
        var lighting by remember { mutableStateOf("indoor") }
        var hand by remember { mutableStateOf("right") }
        Column(Modifier.fillMaxSize().padding(24.dp).verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("VisionBeat Recorder", fontSize = 24.sp, fontWeight = FontWeight.Bold)
            Text("$total clips recorded on this phone", color = Color.Gray)
            OutlinedTextField(signer, { signer = it }, label = { Text("Signer ID (e.g. S012, no names)") }, singleLine = true)
            OutlinedTextField(consentId, { consentId = it }, label = { Text("Consent form number") }, singleLine = true)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(consent, { consent = it })
                Text("The signer has read and signed the consent form")
            }
            Choice("Lighting", listOf("indoor", "outdoor", "low_light", "dark_ir"), lighting) { lighting = it }
            Choice("Dominant hand", listOf("right", "left"), hand) { hand = it }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Button(
                    onClick = { onStart(Session(signer.trim(), consentId.trim(), lighting, hand)) },
                    enabled = signer.isNotBlank() && consentId.isNotBlank() && consent,
                ) { Text("Start recording") }
                OutlinedButton(onClick = onExport, enabled = total > 0) { Text("Export all clips (zip)") }
            }
        }
    }

    @Composable
    private fun Choice(title: String, options: List<String>, selected: String, onSelect: (String) -> Unit) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, Modifier.width(120.dp))
            options.forEach { o -> FilterChip(o == selected, { onSelect(o) }, label = { Text(o) }) }
        }
    }

    @Composable
    private fun RecordScreen(session: Session, onDone: () -> Unit) {
        val signs = remember { dataset.loadSigns() }
        var index by remember { mutableIntStateOf(1) }
        var countdown by remember { mutableIntStateOf(0) }
        var recording by remember { mutableStateOf(false) }
        var refresh by remember { mutableIntStateOf(0) }
        var message by remember { mutableStateOf("") }
        val sign = signs[index]
        val done = remember(index, refresh) { dataset.count(session.signerId, sign.gloss) }

        LaunchedEffect(countdown) {
            if (countdown > 0) {
                delay(1000)
                countdown -= 1
                if (countdown == 0) {
                    recording = true
                    val file = dataset.newClipFile(session, sign.gloss)
                    camera.record(file, CLIP_SECONDS) { ok ->
                        recording = false
                        if (ok) dataset.writeSidecar(file, session, sign.gloss, CLIP_SECONDS)
                        message = if (ok) "Saved" else "Not saved (camera not ready?), try again"
                        refresh++
                    }
                }
            }
        }

        Row(Modifier.fillMaxSize()) {
            Box(Modifier.weight(1f).fillMaxHeight()) {
                AndroidView(factory = { ctx -> PreviewView(ctx).also { camera.bind(this@RecorderActivity, it) } },
                    modifier = Modifier.fillMaxSize())
                // guide: the lower-middle region where hands should be (in front of the chest)
                Box(Modifier.align(Alignment.BottomCenter).padding(bottom = 24.dp).fillMaxWidth(0.7f).fillMaxHeight(0.6f)
                    .border(2.dp, Color(0x886CFF8C)))
                if (countdown > 0) Text("$countdown", Modifier.align(Alignment.Center), fontSize = 96.sp, color = Color.White)
                if (recording) Text("● REC", Modifier.align(Alignment.TopStart).padding(16.dp), color = Color.Red, fontSize = 22.sp)
            }
            Column(Modifier.width(300.dp).fillMaxHeight().background(Color(0xFF181B1E)).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("${index}/${signs.size - 1} · ${sign.category}", color = Color.Gray)
                Text(sign.gloss, fontSize = 28.sp, fontWeight = FontWeight.Bold)
                Text(listOf(sign.en, sign.te, sign.hi).filter { it.isNotBlank() }.joinToString(" · "), fontSize = 16.sp)
                Text("Recorded: $done / $TARGET_PER_SIGN", color = if (done >= TARGET_PER_SIGN) Color(0xFF6CFF8C) else Color.White)
                Button(
                    onClick = { message = ""; countdown = 3 },
                    enabled = countdown == 0 && !recording,
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFC62828)),
                    modifier = Modifier.fillMaxWidth(),
                ) { Text("Record") }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { if (index > 1) index-- }, enabled = !recording) { Text("◀ Prev") }
                    OutlinedButton(onClick = { if (index < signs.size - 1) index++ }, enabled = !recording) { Text("Next ▶") }
                }
                OutlinedButton(onClick = { index = 0 }, enabled = !recording, modifier = Modifier.fillMaxWidth()) {
                    Text("Background clip (no sign)")
                }
                if (message.isNotEmpty()) Text(message, color = Color.Gray)
                OutlinedButton(onClick = onDone, enabled = !recording, modifier = Modifier.fillMaxWidth()) { Text("Finish session") }
            }
        }
    }

    companion object {
        const val CLIP_SECONDS = 3.0
        const val TARGET_PER_SIGN = 15
    }
}
