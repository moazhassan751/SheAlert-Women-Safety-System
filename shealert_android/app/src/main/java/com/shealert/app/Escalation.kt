package com.shealert.app

/**
 * Confirm-first (2026-12-21). The detectors still decide WHAT they saw ([Decision.CHECK] = one weaker sign,
 * [Decision.SOS] = a strong sign or sound and struggle together), but an automatic alarm never sends an SOS by
 * itself: it always starts an "Are you safe?" countdown first.
 *  - weak sign   -> the user's countdown ([Defaults.COUNTDOWN_CHOICES], default [Defaults.COUNTDOWN_S] s);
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
    /** 15 s since 22 Dec 2026 (was 10 s): the check now rings, and the user needs time to take the phone out. */
    const val STRONG_COUNTDOWN_S = 15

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

/**
 * Defaults of the final version (22 Dec 2026). Stored under new keys (AppState.kt [Settings]) so upgrades from the
 * 21 Dec version, which defaulted to High, also start on Standard.
 *  - Standard: motion alone never starts a check. On 22 Dec, at High, stairs with the phone in a pocket started a
 *    motion-only check that the user did not notice, and the SOS was sent. The fusion study picked no motion-only
 *    check at its strict budgets (1-2 alarms/h) and the real phone's false-alarm rate is higher than the simulated one.
 *  - 30 s: one sign alone gets 30 s to answer (Apple Watch fall detection counts down about 30 s, Pixel crash detection 60 s).
 */
object Defaults {
    const val SENSITIVITY = "standard"
    const val COUNTDOWN_S = 30
    val COUNTDOWN_CHOICES = listOf(15, 30, 60)
}

/**
 * The "Are you safe?" alarm (22 Dec 2026): every automatic check rings like an alarm clock and vibrates for its whole
 * countdown ([CheckAlarm]), because a single short buzz in a pocket was missed and the SOS went out.
 */
/**
 * Made-up scores the demo buttons feed into the real rules (MonitorService.simulate). Derived from [Config], so a
 * change of the sound lines cannot silently break a demo button: a shout is between the medium and the strict line
 * for [WINDOWS] windows (more than the medium rule needs), a scream is above the strict line. EscalationTest checks it.
 */
object DemoScores {
    private val c = Config.TIERED_STANDARD
    val SHOUT = (c.medium.threshold + c.strict.threshold) / 2
    val SCREAM = (c.strict.threshold + 1.0) / 2
    const val STRUGGLE = 0.97
    val WINDOWS = c.medium.n + 1
}

object CheckAlarmPlan {
    /** Ring while a check waits for an answer; stop when it is answered, when the SOS takes over, or when protection stops. */
    fun shouldRing(checkPending: Boolean, sosActive: Boolean): Boolean = checkPending && !sosActive

    /**
     * Sound decisions are not acted on while a check or an SOS is active (its alarm or siren reaches the microphone)
     * and for [SOUND_GRACE_MS] after: a 3 s audio window, 3-window smoothing and the 4-window rules keep hearing the
     * alarm for up to about 6 s after it stops. The detectors keep running, so the score diary stays complete.
     */
    const val SOUND_GRACE_MS = 7_000L
    fun judgeSound(alarmBusy: Boolean, nowMs: Long, lastBusyMs: Long): Boolean = !alarmBusy && nowMs - lastBusyMs >= SOUND_GRACE_MS

    /**
     * Remove the alert notification once the check and the SOS are over. Android opens the full-screen alarm screen
     * over the lock screen only for a NEW notification: an old one left in the tray would turn the next alarm into an
     * update, which rings but does not show the PIN screen (seen on the emulator, 22 Dec).
     */
    fun clearAlert(alertPosted: Boolean, checkPending: Boolean, sosActive: Boolean): Boolean = alertPosted && !checkPending && !sosActive
}
