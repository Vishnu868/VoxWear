package com.visionbeat.app

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.visionbeat.hal.LensContent
import com.visionbeat.speech.Language

private val LensGreen = Color(0xFF6CFF8C)

@Composable
fun VisionBeatScreen(vm: MainViewModel) {
    val state by vm.ui.collectAsState()
    val lens by vm.lens.collectAsState()
    var showSettings by remember { mutableStateOf(false) }

    MaterialTheme(colorScheme = darkColorScheme()) {
        Surface(Modifier.fillMaxSize(), color = Color(0xFF101214)) {
            Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Header(state, onSettings = { showSettings = true })
                LensView(lens)
                ChipRow(Mode.entries, state.mode, { it.title }, vm::setMode)
                ChipRow(Language.entries, state.language, { it.displayName }, vm::setLanguage)
                Controls(state, vm)
                Text("Conversation", style = MaterialTheme.typography.titleSmall, color = Color.Gray)
                LazyColumn(Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(state.history.reversed()) { turn ->
                        val mine = turn.speaker == "wearer"
                        Text(
                            (if (mine) "You: " else "Them: ") + turn.text,
                            color = if (mine) LensGreen else Color.White,
                            fontSize = 15.sp,
                        )
                    }
                }
            }
        }
        if (showSettings) {
            SettingsDialog(state, onDismiss = { showSettings = false }, onSave = { url, key ->
                vm.saveCloudSettings(url, key)
                showSettings = false
            })
        }
    }
}

@Composable
private fun Header(state: UiState, onSettings: () -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Column {
            Text("VisionBeat", fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color.White)
            Text(state.status, fontSize = 12.sp, color = Color.Gray)
            val tracking = if (state.awake && state.mode != Mode.CAPTIONS)
                "hands ${state.handsVisible} · ${"%.0f".format(state.fps)} fps · ${if (state.tracking) "active" else "idle"}"
            else ""
            if (tracking.isNotEmpty()) Text(tracking, fontSize = 12.sp, color = Color.Gray)
            if (!state.cloudConfigured) Text("Offline: cloud not set up", fontSize = 12.sp, color = Color(0xFFFFB74D))
        }
        TextButton(onClick = onSettings) { Text("Settings") }
    }
}

/** Phone preview of the single-colour in-lens display. */
@Composable
private fun LensView(lens: LensContent) {
    Box(
        Modifier.fillMaxWidth().heightIn(min = 140.dp)
            .background(Color.Black, RoundedCornerShape(16.dp))
            .border(1.dp, Color(0xFF2A2F33), RoundedCornerShape(16.dp))
            .padding(16.dp)
    ) {
        Column {
            Text(lens.primary, color = LensGreen, fontSize = 24.sp, fontFamily = FontFamily.Monospace)
            if (lens.secondary.isNotEmpty()) Text(lens.secondary, color = LensGreen.copy(alpha = 0.7f), fontSize = 16.sp)
            Spacer(Modifier.height(8.dp))
            Text(lens.status, color = LensGreen.copy(alpha = 0.5f), fontSize = 13.sp, fontFamily = FontFamily.Monospace)
        }
    }
}

@Composable
private fun <T> ChipRow(options: List<T>, selected: T, label: (T) -> String, onSelect: (T) -> Unit) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        options.forEach { option ->
            FilterChip(selected = option == selected, onClick = { onSelect(option) }, label = { Text(label(option)) })
        }
    }
}

@Composable
private fun Controls(state: UiState, vm: MainViewModel) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
            onClick = vm::toggleWake,
            colors = ButtonDefaults.buttonColors(containerColor = if (state.awake) Color(0xFF2E7D32) else Color(0xFF455A64)),
        ) { Text(if (state.awake) "Awake · Sleep" else "Wake") }
        when (state.mode) {
            Mode.SIGN -> {
                OutlinedButton(onClick = vm::undoLastSign, enabled = state.currentSigns.isNotEmpty()) { Text("Undo sign") }
                OutlinedButton(onClick = vm::clearSigns, enabled = state.currentSigns.isNotEmpty()) { Text("Clear") }
            }
            Mode.SEE -> {
                OutlinedButton(onClick = { vm.describe("scene") }, enabled = !state.busy) { Text("Describe") }
                OutlinedButton(onClick = { vm.describe("read_text") }, enabled = !state.busy) { Text("Read text") }
            }
            Mode.CAPTIONS -> Unit
        }
    }
}

@Composable
private fun SettingsDialog(state: UiState, onDismiss: () -> Unit, onSave: (String, String) -> Unit) {
    var url by remember { mutableStateOf(state.serverUrl) }
    var key by remember { mutableStateOf(state.deviceKey) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Cloud server") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Needed for natural sentences, translation and See for me. Sign recognition works offline.",
                    fontSize = 13.sp)
                OutlinedTextField(url, { url = it }, label = { Text("Server URL") }, singleLine = true)
                OutlinedTextField(key, { key = it }, label = { Text("Device key") }, singleLine = true)
            }
        },
        confirmButton = { TextButton(onClick = { onSave(url, key) }) { Text("Save") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}
