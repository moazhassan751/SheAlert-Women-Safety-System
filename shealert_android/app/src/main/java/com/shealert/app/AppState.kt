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
    val motionInHand: Boolean = false,   // screen on: the phone is in use, so motion is not used by the rules (MotionGate)
    val motionRateHz: Double? = null,
    val pendingCheckUntil: Long? = null, // elapsedRealtime ms when an unanswered check becomes an SOS
    val checkReason: String? = null,
    val checkStrong: Boolean = false,    // the countdown was started by a strong sign (shorter countdown)
    val checkTotalMs: Long? = null,      // length of the running countdown, for the ring
    val sosActive: Boolean = false,      // an SOS was sent: siren / location updates until the user stops it with the PIN
    val sosReason: String? = null,
    val lastSos: String? = null,
    val safeZone: String? = null,        // name of the safe zone the phone is in, if any
    val lastFix: String? = null,         // "lat, lon (accuracy)" of the last location fix
    val log: List<LogEntry> = emptyList(),
)

/** One place the service writes to and the screens read from. */
object AppState {
    val live = MutableStateFlow(LiveState())
    @Volatile var uiVisible = false   // the app is on screen: alerts are shown in the app, not as a notification banner

    fun log(text: String, level: Decision = Decision.NONE) {
        val e = LogEntry(SimpleDateFormat("dd MMM HH:mm:ss", Locale.US).format(Date()), text, level)
        live.update { it.copy(log = (listOf(e) + it.log).take(80)) }
        Store.addHistory(e)
    }
}

/** Settings kept on the phone. Test mode is ON by default: an SOS is shown, not sent. */
class Settings(context: Context) {
    private val p = context.getSharedPreferences("shealert", Context.MODE_PRIVATE)

    var mode: Mode
        get() = Mode.valueOf(p.getString("mode", Mode.FUSED.name)!!)
        set(v) = p.edit().putString("mode", v.name).apply()
    var pin: String
        get() = p.getString("pin", "1234")!!
        set(v) = p.edit().putString("pin", v).apply()
    var testMode: Boolean
        get() = p.getBoolean("test_mode", true)
        set(v) = p.edit().putBoolean("test_mode", v).apply()
    // "standard" (default again since 22 Dec 2026, see [Defaults]) or "high" (operating points from the fusion study).
    // High also lets a silent struggle or a fall alone start a check. New key "sensitivity_v2": the 21 Dec version
    // stored nothing but defaulted to High, and an install that saved High there starts on Standard now.
    var sensitivity: String
        get() = p.getString("sensitivity_v2", Defaults.SENSITIVITY)!!.let { if (it == "high") "high" else "standard" }
        set(v) = p.edit().putString("sensitivity_v2", v).apply()
    // seconds to answer one sign alone; a strong sign gets at most ConfirmFirst.STRONG_COUNTDOWN_S. New key: the old
    // choices (10/20/30 s) are replaced by Defaults.COUNTDOWN_CHOICES.
    var countdownS: Int
        get() = p.getInt("countdown_s_v2", Defaults.COUNTDOWN_S).let { if (it in Defaults.COUNTDOWN_CHOICES) it else Defaults.COUNTDOWN_S }
        set(v) = p.edit().putInt("countdown_s_v2", v).apply()
    var siren: Boolean             // loud alarm sound while an SOS is active
        get() = p.getBoolean("siren", false)
        set(v) = p.edit().putBoolean("siren", v).apply()
    var scoreDiary: Boolean        // testing aid: keep detector scores (numbers only, no audio) on the phone for 14 days
        get() = p.getBoolean("score_diary", true)
        set(v) = p.edit().putBoolean("score_diary", v).apply()
    var screamRings: Boolean       // scream check: off = record only (diary + Activity), on = asks "Are you safe?"
        get() = p.getBoolean("scream_rings", false)
        set(v) = p.edit().putBoolean("scream_rings", v).apply()
    var followUpMin: Int           // send an updated location every N minutes while an SOS is active (0 = off)
        get() = p.getInt("follow_up_min", 2)
        set(v) = p.edit().putInt("follow_up_min", v).apply()
    var onboarded: Boolean
        get() = p.getBoolean("onboarded", false)
        set(v) = p.edit().putBoolean("onboarded", v).apply()
    var userName: String
        get() = p.getString("user_name", "")!!
        set(v) = p.edit().putString("user_name", v).apply()
    var userPhone: String          // sent with app alerts so linked contacts can call back
        get() = p.getString("user_phone", "")!!
        set(v) = p.edit().putString("user_phone", v).apply()
}
