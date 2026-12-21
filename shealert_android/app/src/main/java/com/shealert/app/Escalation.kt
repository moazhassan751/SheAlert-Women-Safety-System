package com.shealert.app

/**
 * Confirm-first (2026-12-21). The detectors still decide WHAT they saw ([Decision.CHECK] = one weaker sign,
 * [Decision.SOS] = a strong sign or sound and struggle together), but an automatic alarm never sends an SOS by
 * itself: it always starts an "Are you safe?" countdown first.
 *  - weak sign   -> the user's countdown (10/20/30 s);
 *  - strong sign -> a short countdown of at most [STRONG_COUNTDOWN_S] s (never longer than the user's setting);
 *  - a strong sign during a weak countdown shortens it (never lengthens it).
 * An unanswered countdown still sends the SOS, so no emergency the detectors catch is lost: the cost is the delay.
 * Why: on a real phone (Infinix X6878, 18-21 Dec 2026, 6.26 h protected) the strict audio point fired on ordinary
 * talk and sent 8 direct SOS; the simulated streams it was tuned on had shown none in 2.67 h.
 * The SOS button and "I need help" still send at once (the user chose them).
 */
data class PendingCheck(val untilMs: Long, val totalMs: Long, val strong: Boolean, val reason: String)

sealed class Step {
    object Ignore : Step()
    object SkipSafeZone : Step()
    data class Start(val check: PendingCheck) : Step()
    data class Upgrade(val check: PendingCheck) : Step()
}

object ConfirmFirst {
    const val STRONG_COUNTDOWN_S = 10

    fun step(d: Decision, fromMotion: Boolean, why: String, inSafeZone: Boolean, sosActive: Boolean,
             pending: PendingCheck?, nowMs: Long, countdownS: Int): Step {
        if (d == Decision.NONE || sosActive) return Step.Ignore
        val strong = d == Decision.SOS
        if (!strong && fromMotion && inSafeZone) return Step.SkipSafeZone
        val strongMs = minOf(countdownS, STRONG_COUNTDOWN_S) * 1000L
        return when {
            pending == null -> {
                val total = if (strong) strongMs else countdownS * 1000L
                Step.Start(PendingCheck(nowMs + total, total, strong, why))
            }
            strong && !pending.strong -> {
                val until = minOf(pending.untilMs, nowMs + strongMs)
                Step.Upgrade(PendingCheck(until, until - nowMs, true, why))
            }
            else -> Step.Ignore
        }
    }
}

/**
 * Motion is used by the alarm rules only while the phone is put away: screen off AND the proximity sensor covered
 * (pocket or bag) (2026-12-21). If the proximity state is unknown (no sensor, no reading yet), the screen alone decides.
 * Why: motion_rf_v2 was trained on phones in a pocket, never in a hand. On the Infinix, holding and using the phone
 * gave a median score of 0.85 (screen on, 227 windows), and one real false SOS (13:15, 21 Dec) came from a friend
 * handling the phone while people talked. A phone in a hand (screen on, or off while walking) is outside what the
 * model knows, so its motion score is not trusted; sound keeps protecting. The score is still shown and logged.
 */
object MotionGate {
    fun putAway(screenOn: Boolean, near: Boolean?): Boolean = !screenOn && near != false
    fun forRules(pNotNormal: Double, screenOn: Boolean, near: Boolean? = null): Double =
        if (putAway(screenOn, near)) pNotNormal else 0.0
}
