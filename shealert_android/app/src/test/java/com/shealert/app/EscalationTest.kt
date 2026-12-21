package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EscalationTest {
    private val now = 1_000_000L

    private fun step(d: Decision, pending: PendingCheck? = null, motion: Boolean = false, zone: Boolean = false,
                     sosActive: Boolean = false, countdownS: Int = 20) =
        ConfirmFirst.step(d, motion, "why", zone, sosActive, pending, now, countdownS)

    @Test
    fun strongAlarmNeverSendsSosDirectly() {
        val s = step(Decision.SOS)
        assertTrue(s is Step.Start)
        val c = (s as Step.Start).check
        assertTrue(c.strong)
        assertEquals(now + 10_000L, c.untilMs)      // short countdown for a strong alarm
        assertEquals(10_000L, c.totalMs)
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
        val weak = PendingCheck(untilMs = now + 18_000L, totalMs = 20_000L, strong = false, reason = "medium shout")
        val s = step(Decision.SOS, pending = weak)
        assertTrue(s is Step.Upgrade)
        val c = (s as Step.Upgrade).check
        assertTrue(c.strong)
        assertEquals(now + 10_000L, c.untilMs)
    }

    @Test
    fun upgradeNeverAddsTime() {
        val weak = PendingCheck(untilMs = now + 3_000L, totalMs = 20_000L, strong = false, reason = "medium shout")
        val c = (step(Decision.SOS, pending = weak) as Step.Upgrade).check
        assertEquals(now + 3_000L, c.untilMs)
    }

    @Test
    fun nothingNewWhileACheckOrSosIsRunning() {
        val strong = PendingCheck(now + 9_000L, 10_000L, true, "x")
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
