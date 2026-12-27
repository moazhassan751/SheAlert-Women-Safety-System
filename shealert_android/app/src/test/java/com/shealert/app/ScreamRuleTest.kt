package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Scream check rule: the same k-of-n logic as analysis/scream_check.py kofn_level, plus a 30 s quiet time. */
class ScreamRuleTest {
    private fun rule() = ScreamRule(Config.SCREAM_POINT, Config.SCREAM_REFRACTORY_S)

    @Test fun configMatchesTheOfflineChoice() {
        assertEquals(AudioPoint(0.45, 2, 4), Config.SCREAM_POINT)
        assertEquals(30.0, Config.SCREAM_REFRACTORY_S, 0.0)
    }

    @Test fun oneLoudWindowIsNotEnough() {
        val r = rule()
        assertFalse(r.push(0.0, 0.9))
        assertFalse(r.push(0.5, 0.1))
        assertFalse(r.push(1.0, 0.1))
        assertFalse(r.push(1.5, 0.1))
    }

    @Test fun twoOfFourFires() {
        val r = rule()
        assertFalse(r.push(0.0, 0.5))
        assertFalse(r.push(0.5, null))   // voice check rejected: counts 0
        assertTrue(r.push(1.0, 0.46))
    }

    @Test fun twoWindowsTooFarApartDoNotFire() {
        val r = rule()
        assertFalse(r.push(0.0, 0.9))
        for (i in 1..3) assertFalse(r.push(0.5 * i, 0.0))
        assertFalse(r.push(2.0, 0.9))    // the first one has left the last 4 windows
    }

    @Test fun oneScreamAsksOnceThenQuietFor30s() {
        val r = rule()
        val fired = (0 until 40).map { r.push(0.5 * it, 0.8) }   // 20 s of continuous screaming
        assertEquals(1, fired.count { it })
        assertTrue(fired[1])
        val later = ScreamRule(Config.SCREAM_POINT, Config.SCREAM_REFRACTORY_S)
        assertTrue((0 until 70).map { later.push(0.5 * it, 0.8) }.count { it } == 2)   // 35 s: asks again after 30 s
    }

    @Test fun talkScoresNeverFire() {
        val r = rule()
        // own Urdu talk: the 99th percentile of the highest Screaming score per clip was about 0.10 offline
        assertFalse((0 until 200).any { r.push(0.5 * it, 0.12) })
    }
}
