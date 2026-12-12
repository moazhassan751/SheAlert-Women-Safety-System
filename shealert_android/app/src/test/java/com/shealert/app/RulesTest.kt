package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RulesTest {
    @Test
    fun smootherCountsRejectedWindowsAsZero() {
        val s = Smoother(3)
        assertEquals(0.3, s.push(0.9)!!, 1e-9)
        assertNull(s.push(null))
        assertEquals(0.5, s.push(0.6)!!, 1e-9)      // (0.9 + 0 + 0.6) / 3
        assertEquals(0.4, s.push(0.6)!!, 1e-9)      // (0 + 0.6 + 0.6) / 3
    }

    @Test
    fun kOfNMatchesPython() {                        // fusion_study.k_of_n([1,0,1,1,0,0,0], 2, 3)
        val r = KOfN(2, 3)
        val got = listOf(true, false, true, true, false, false, false).map { r.push(it) }
        assertEquals(listOf(false, false, true, true, true, false, false), got)
    }

    @Test
    fun refractoryTenSeconds() {
        val r = Refractory(10.0)
        val times = listOf(1.0, 1.5, 5.0, 15.0, 15.5).filter { r.fire(it, true) }
        assertEquals(listOf(1.0, 15.0), times)
    }

    private val cfg = TieredConfig(
        strict = AudioPoint(0.8, 1, 1), medium = AudioPoint(0.5, 1, 1),
        motionAnd = MotionPoint(0.95, 1, 1), windowS = 10.0, motionCheck = null,
    )

    @Test
    fun strongScreamSendsSosAtOnce() {
        val f = TieredFusion(cfg)
        assertEquals(Decision.SOS, f.onAudio(100.0, 0.9))
    }

    @Test
    fun weakerSoundAloneOnlyAsksTheUser() {
        val f = TieredFusion(cfg)
        assertEquals(Decision.CHECK, f.onAudio(300.0, 0.6))
        assertEquals(Decision.NONE, f.onAudio(300.5, 0.6))          // refractory
    }

    @Test
    fun weakerSoundPlusShakeWithinWindowSendsSos() {
        val f = TieredFusion(cfg)
        assertEquals(Decision.CHECK, f.onAudio(300.0, 0.6))
        assertEquals(Decision.SOS, f.onMotion(305.0, 0.97))         // SOS has its own refractory: escalates the check
    }

    @Test
    fun shakeLongAfterTheSoundDoesNothingWithoutMotionCheck() {
        val f = TieredFusion(cfg)
        f.onAudio(300.0, 0.6)
        assertEquals(Decision.NONE, f.onMotion(320.0, 0.97))
    }

    @Test
    fun motionCheckPointAsksTheUser() {
        val f = TieredFusion(cfg.copy(motionCheck = MotionPoint(0.9, 1, 1)))
        assertEquals(Decision.CHECK, f.onMotion(50.0, 0.92))
    }

    @Test
    fun baselinesSendSosDirectly() {
        assertEquals(Decision.SOS, AudioOnly(AudioPoint(0.5, 1, 1)).onAudio(1.0, 0.6))
        assertEquals(Decision.SOS, MotionOnly(MotionPoint(0.9, 1, 1)).onMotion(1.0, 0.95))
        assertEquals(Decision.NONE, MotionOnly(MotionPoint(0.9, 1, 1)).onAudio(1.0, 0.99))
    }
}
