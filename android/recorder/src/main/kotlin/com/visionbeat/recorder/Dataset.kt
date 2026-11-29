package com.visionbeat.recorder

import android.content.Context
import android.os.Build
import android.os.Environment
import org.json.JSONObject
import java.io.File
import java.time.LocalDate
import java.time.OffsetDateTime
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class Sign(val gloss: String, val category: String, val en: String, val te: String, val hi: String)

data class Session(
    val signerId: String,
    val consentId: String,
    val lighting: String,
    val dominantHand: String,
    val session: String = LocalDate.now().toString(),
)

/**
 * Clip storage. Layout (matches what `visionbeat-ml extract` expects):
 *   <app files>/Movies/VisionBeat/<signer>/<GLOSS>__<signer>__<session>__<timestamp>.mp4
 *   ... plus a .json sidecar with the same name.
 */
class Dataset(private val context: Context) {
    val root: File = File(context.getExternalFilesDir(Environment.DIRECTORY_MOVIES), "VisionBeat").apply { mkdirs() }

    fun loadSigns(): List<Sign> {
        val lines = context.assets.open("vocab_v1.csv").bufferedReader(Charsets.UTF_8).readLines()
        val signs = lines.drop(1).filter { it.isNotBlank() }.map { line ->
            val c = line.split(",")
            Sign(c[0].trim(), c.getOrElse(1) { "" }.trim(), c.getOrElse(2) { "" }.trim(),
                c.getOrElse(3) { "" }.trim(), c.getOrElse(4) { "" }.trim())
        }
        return listOf(Sign(BACKGROUND, "background", "no sign (hands resting / moving naturally)", "", "")) + signs
    }

    fun newClipFile(session: Session, gloss: String): File {
        val dir = File(root, safe(session.signerId)).apply { mkdirs() }
        val stamp = OffsetDateTime.now().toString().replace(":", "").replace(".", "")
        return File(dir, "${gloss}__${safe(session.signerId)}__${session.session}__$stamp.mp4")
    }

    fun writeSidecar(video: File, session: Session, gloss: String, seconds: Double) {
        val meta = JSONObject()
            .put("clip_id", video.nameWithoutExtension)
            .put("label", gloss)
            .put("signer_id", session.signerId)
            .put("camera", "rgb")
            .put("fps", 30)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("mount", "phone_at_temple")
            .put("lighting", session.lighting)
            .put("dominant_hand", session.dominantHand)
            .put("session", session.session)
            .put("recorded_at", OffsetDateTime.now().toString())
            .put("consent_id", session.consentId)
            .put("duration_s", seconds)
        File(video.parentFile, video.nameWithoutExtension + ".json").writeText(meta.toString(1))
    }

    fun count(signerId: String, gloss: String): Int =
        File(root, safe(signerId)).listFiles { f -> f.name.startsWith("${gloss}__") && f.extension == "mp4" }?.size ?: 0

    fun totalClips(): Int = root.walkTopDown().count { it.extension == "mp4" }

    /** Zip every clip and sidecar for upload (e.g. to Google Drive) from the share sheet. */
    fun exportZip(): File {
        val out = File(context.cacheDir, "exports").apply { mkdirs() }
        val zip = File(out, "visionbeat_clips_${LocalDate.now()}.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { zos ->
            root.walkTopDown().filter { it.isFile }.forEach { f ->
                zos.putNextEntry(ZipEntry(f.relativeTo(root).path))
                f.inputStream().use { it.copyTo(zos) }
                zos.closeEntry()
            }
        }
        return zip
    }

    private fun safe(s: String) = s.trim().replace(Regex("[^A-Za-z0-9_-]"), "_")

    companion object {
        const val BACKGROUND = "_background"
    }
}
