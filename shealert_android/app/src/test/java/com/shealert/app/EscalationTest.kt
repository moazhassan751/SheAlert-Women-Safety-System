package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EscalationTest {
    private val now = 1_000_000L

    private fun step(d: Decision, pending: PendingCheck? = null, motion: Boolean = false, zone: Boolean = false,
                     sosActive: Boolean = false, countdownS: Int = Defaults.COUNTDOWN_S) =
        ConfirmFirst.step(d, motion, "why", zone, sosActive, pending, now, countdownS)

    @Test
    fun strongAlarmNeverSendsSosDirectly() {
        val s = step(Decision.SOS)
        assertTrue(s is Step.Start)
        val c = (s as Step.Start).check
        assertTrue(c.strong)
        assertEquals(now + 15_000L, c.untilMs)      // short countdown for a strong alarm (15 s since 22 Dec)
        assertEquals(15_000L, c.totalMs)
    }

    @Test
    fun strongCountdownNeverLongerThanTheUsersSetting() {
        val c = (step(Decision.SOS, countdownS = 5) as Step.Start).check
        assertEquals(now + 5_000L, c.untilMs)
    }

    @Test
    fun weakAlarmUsesTheUsersCountdown() {
        val c = (step(Decision.CHECK, countdownS = 30) as Step.Start).check
        assertEquals(false, c.strong)
        assertEquals(now + 30_000L, c.untilMs)
    }

    @Test
    fun strongSignDuringWeakCheckShortensIt() {
        val weak = PendingCheck(untilMs = now + 28_000L, totalMs = 30_000L, strong = false, reason = "medium shout")
        val s = step(Decision.SOS, pending = weak)
        assertTrue(s is Step.Upgrade)
        val c = (s as Step.Upgrade).check
        assertTrue(c.strong)
        assertEquals(now + 15_000L, c.untilMs)
    }

    @Test
    fun upgradeNeverAddsTime() {
        val weak = PendingCheck(untilMs = now + 3_000L, totalMs = 20_000L, strong = false, reason = "medium shout")
        val c = (step(Decision.SOS, pending = weak) as Step.Upgrade).check
        assertEquals(now + 3_000L, c.untilMs)
    }

    @Test
    fun nothingNewWhileACheckOrSosIsRunning() {
        val strong = PendingCheck(now + 9_000L, 15_000L, true, "x")
        assertEquals(Step.Ignore, step(Decision.SOS, pending = strong))
        assertEquals(Step.Ignore, step(Decision.CHECK, pending = strong))
        assertEquals(Step.Ignore, step(Decision.SOS, sosActive = true))
        assertEquals(Step.Ignore, step(Decision.NONE))
    }

    @Test
    fun weakMotionCheckSkippedInSafeZoneButStrongIsNot() {
        assertEquals(Step.SkipSafeZone, step(Decision.CHECK, motion = true, zone = true))
        assertTrue(step(Decision.SOS, motion = true, zone = true) is Step.Start)
        assertTrue(step(Decision.CHECK, motion = false, zone = true) is Step.Start)
    }

    @Test
    fun defaultsAreStandardAndThirtySeconds() {
        assertEquals("standard", Defaults.SENSITIVITY)                 // 22 Dec: High made stairs and walking start checks
        assertEquals(30, Defaults.COUNTDOWN_S)
        assertEquals(listOf(15, 30, 60), Defaults.COUNTDOWN_CHOICES)
        assertTrue(Defaults.COUNTDOWN_S in Defaults.COUNTDOWN_CHOICES)
        val c = (step(Decision.CHECK) as Step.Start).check            // one sign alone with the default setting
        assertEquals(30_000L, c.totalMs)
    }

    @Test
    fun theCheckRingsOnlyWhileItWaitsForAnAnswer() {
        assertTrue(CheckAlarmPlan.shouldRing(checkPending = true, sosActive = false))
        assertEquals(false, CheckAlarmPlan.shouldRing(checkPending = false, sosActive = false))   // answered or none
        assertEquals(false, CheckAlarmPlan.shouldRing(checkPending = true, sosActive = true))     // the SOS took over
        assertEquals(false, CheckAlarmPlan.shouldRing(checkPending = false, sosActive = true))
    }

    @Test
    fun soundIsNotActedOnWhileAnAlarmRingsAndShortlyAfter() {
        // the alarm itself reaches the microphone; the 3 s audio windows, smoothing and 4-window rules keep hearing it
        // for a few seconds after it stops, so it must never count as a new distress sound
        val g = CheckAlarmPlan.SOUND_GRACE_MS
        assertEquals(false, CheckAlarmPlan.judgeSound(alarmBusy = true, nowMs = now, lastBusyMs = now))
        assertEquals(false, CheckAlarmPlan.judgeSound(alarmBusy = false, nowMs = now + g - 1, lastBusyMs = now))
        assertTrue(CheckAlarmPlan.judgeSound(alarmBusy = false, nowMs = now + g, lastBusyMs = now))
        assertTrue(CheckAlarmPlan.judgeSound(alarmBusy = false, nowMs = now, lastBusyMs = Long.MIN_VALUE / 2))   // never busy
        assertTrue(g >= 7_000L)   // 3 s window + 3-window smoothing (1 s) + 4-window rule (2 s) + margin
    }

    @Test
    fun theAlertNotificationIsRemovedWhenTheAlarmIsOver() {
        // a stale notification would make the next alarm an update, and Android opens the lock-screen PIN screen only
        // for a new notification (seen on the emulator: the second locked-phone alarm rang without its screen)
        assertTrue(CheckAlarmPlan.clearAlert(alertPosted = true, checkPending = false, sosActive = false))
        assertEquals(false, CheckAlarmPlan.clearAlert(alertPosted = true, checkPending = true, sosActive = false))   // still waiting
        assertEquals(false, CheckAlarmPlan.clearAlert(alertPosted = true, checkPending = false, sosActive = true))   // SOS keeps it
        assertEquals(false, CheckAlarmPlan.clearAlert(alertPosted = false, checkPending = false, sosActive = false))
    }

    /** The 13:15 false SOS: talk (medium sound) while a friend handles the phone (struggle-like motion, screen on). */
    private fun talkWhileHandled(screenOn: Boolean): List<Decision> {
        val f = TieredFusion(Config.TIERED_STANDARD)
        val out = mutableListOf<Decision>()
        for (i in 0 until 8) out += f.onMotion(100.0 + i, MotionGate.forRules(0.97, screenOn))
        for (i in 0 until 8) out += f.onAudio(104.0 + 0.5 * i, 0.80)   // above medium (0.7351), below strict (0.8377)
        return out
    }

    @Test
    fun handlingThePhoneWithTheScreenOnCannotMakeSoundAndMotionAlarm() {
        assertTrue(Decision.SOS !in talkWhileHandled(screenOn = true))
        assertTrue(Decision.CHECK in talkWhileHandled(screenOn = true))   // the sound alone still asks
        assertTrue(Decision.SOS in talkWhileHandled(screenOn = false))    // in a pocket, motion still counts
    }

    @Test
    fun motionCountsOnlyWhenThePhoneIsPutAway() {
        assertEquals(0.97, MotionGate.forRules(0.97, screenOn = false, near = true), 0.0)    // locked, in a pocket
        assertEquals(0.0, MotionGate.forRules(0.97, screenOn = false, near = false), 0.0)    // locked, held in a hand
        assertEquals(0.0, MotionGate.forRules(0.97, screenOn = true, near = true), 0.0)      // in use
        assertEquals(0.97, MotionGate.forRules(0.97, screenOn = false, near = null), 0.0)    // no proximity sensor: screen decides
    }
}
