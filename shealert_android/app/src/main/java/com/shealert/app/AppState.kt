package com.shealert.app

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class Mode { FUSED, AUDIO, MOTION }

data class LogEntry(val time: String, val text: String, val level: Decision)

data class LiveState(
    val running: Boolean = false,
    val voice: Boolean = false,
    val pDistress: Double? = null,       // smoothed, last voice window
    val judgeMs: Double? = null,         // on-phone time of the last judge call
    val judgeCalls: Int = 0,
    val windowsDropped: Int = 0,
    val pThreatMotion: Double? = null,   // 1 - P(Normal), last motion window
    val motionRateHz: Double? = null,
    val pendingCheckUntil: Long? = null, // elapsedRealtime ms when an unanswered check becomes an SOS
    val checkReason: String? = null,
    val lastSos: String? = null,
    val log: List<LogEntry> = emptyList(),
)

/** One place the service writes to and the screen reads from. */
object AppState {
    val live = MutableStateFlow(LiveState())

    fun log(text: String, level: Decision = Decision.NONE) {
        val t = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
        live.update { it.copy(log = (listOf(LogEntry(t, text, level)) + it.log).take(60)) }
    }
}

/** Settings kept on the phone. Test mode is ON by default: an SOS is shown, not sent. */
class Settings(context: Context) {
    private val p = context.getSharedPreferences("shealert", Context.MODE_PRIVATE)

    var mode: Mode
        get() = Mode.valueOf(p.getString("mode", Mode.FUSED.name)!!)
        set(v) = p.edit().putString("mode", v.name).apply()
    var contacts: String
        get() = p.getString("contacts", "")!!
        set(v) = p.edit().putString("contacts", v).apply()
    var pin: String
        get() = p.getString("pin", "1234")!!
        set(v) = p.edit().putString("pin", v).apply()
    var testMode: Boolean
        get() = p.getBoolean("test_mode", true)
        set(v) = p.edit().putBoolean("test_mode", v).apply()
    var sensitivity: String        // "standard" or "high" (operating points from the fusion study)
        get() = p.getString("sensitivity", "standard")!!
        set(v) = p.edit().putString("sensitivity", v).apply()
    var countdownS: Int
        get() = p.getInt("countdown_s", 20)
        set(v) = p.edit().putInt("countdown_s", v).apply()

    fun contactList(): List<String> = contacts.split(',', ';', '\n').map { it.trim() }.filter { it.length >= 5 }
}
