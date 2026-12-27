package com.shealert.app

import android.content.Context
import android.media.AudioManager
import android.os.PowerManager
import java.io.BufferedWriter
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Score diary (testing aid, 2026-12-21): one CSV row per detector window, NUMBERS ONLY (no audio, no location),
 * kept on the phone in files/diary/diary_YYYYMMDD.csv for at most [KEEP_DAYS] days.
 * It lets the alarm rules be replayed and re-tuned on the laptop with real-life scores
 * (shealert_audio_pipeline/analysis/replay_score_diary.py). Copy it with:
 *   adb exec-out run-as com.shealert.app cat files/diary/diary_YYYYMMDD.csv > diary.csv
 *
 * Columns: wall_ms, t_s (seconds since boot), kind (A = audio window every 0.5 s, M = motion window every 1 s),
 * voice (A: passed the voice check), p_raw (A: judge p(Distress), empty if no voice), p_smooth (A: smoothed p used
 * by the rules), p_motion (M: 1 - P(Normal)), screen_on, media (the phone itself is playing sound),
 * call (in a phone or VoIP call), decision (the policy's output for this window: NONE / CHECK / SOS / PAUSED),
 * near (M: proximity sensor covered = 1, uncovered = 0, unknown = empty; motion counts only when put away),
 * p_scream (A: scream check, YAMNet "Screaming"; empty if no voice), scream (A: 1 = the scream rule fired here).
 */
class ScoreDiary(context: Context) {
    companion object {
        const val KEEP_DAYS = 14
        const val HEADER = "wall_ms,t_s,kind,voice,p_raw,p_smooth,p_motion,screen_on,media,call,decision,near,p_scream,scream"
    }

    private val dir = File(context.filesDir, "diary").apply { mkdirs() }
    private val pm = context.getSystemService(PowerManager::class.java)
    private val am = context.getSystemService(AudioManager::class.java)
    private val io = Executors.newSingleThreadExecutor()
    private var writer: BufferedWriter? = null
    private var day = ""
    private var rows = 0

    init {
        io.execute {
            val cutoff = System.currentTimeMillis() - KEEP_DAYS * 86_400_000L
            dir.listFiles()?.filter { it.lastModified() < cutoff }?.forEach { it.delete() }
        }
    }

    fun audio(t: Double, voice: Boolean, pRaw: Double?, pSmooth: Double?, decision: String, pScream: Double? = null, scream: Boolean = false) =
        row(t, "A", if (voice) "1" else "0", fmt(pRaw), fmt(pSmooth), "", decision, "", fmt(pScream), if (scream) "1" else "0")

    fun motion(t: Double, pMotion: Double, near: Boolean?, decision: String) =
        row(t, "M", "", "", "", fmt(pMotion), decision, near?.let { if (it) "1" else "0" } ?: "")

    private fun row(t: Double, kind: String, voice: String, pRaw: String, pSmooth: String, pMotion: String, decision: String, near: String,
                    pScream: String = "", scream: String = "") {
        val wall = System.currentTimeMillis()
        val screen = runCatching { if (pm.isInteractive) "1" else "0" }.getOrDefault("")
        val media = runCatching { if (am.isMusicActive) "1" else "0" }.getOrDefault("")
        val call = runCatching { if (am.mode == AudioManager.MODE_IN_CALL || am.mode == AudioManager.MODE_IN_COMMUNICATION) "1" else "0" }.getOrDefault("")
        val line = "$wall,${"%.3f".format(Locale.US, t)},$kind,$voice,$pRaw,$pSmooth,$pMotion,$screen,$media,$call,$decision,$near,$pScream,$scream"
        if (io.isShutdown) return   // a window that arrives while protection stops is dropped, never a crash
        runCatching { io.execute {
            runCatching {
                val d = SimpleDateFormat("yyyyMMdd", Locale.US).format(Date(wall))
                if (d != day || writer == null) {
                    writer?.close()
                    val f = File(dir, "diary_$d.csv")
                    // a file written by an older app version has other columns: keep it under another name, start fresh
                    if (f.exists() && f.length() > 0L && f.bufferedReader().use { it.readLine() } != HEADER)
                        f.renameTo(File(dir, "diary_${d}_before_${System.currentTimeMillis()}.csv"))
                    val fresh = !f.exists() || f.length() == 0L
                    writer = java.io.FileWriter(f, true).buffered(1 shl 16)   // append: a restart keeps the day's rows
                    if (fresh) { writer!!.write(HEADER); writer!!.newLine() }
                    day = d
                }
                writer!!.write(line); writer!!.newLine()
                if (++rows % 40 == 0) writer!!.flush()
            }
        } }
    }

    fun close() {
        io.execute { runCatching { writer?.flush(); writer?.close() }; writer = null }
        io.shutdown()
    }

    private fun fmt(p: Double?) = p?.let { "%.4f".format(Locale.US, it) } ?: ""
}
