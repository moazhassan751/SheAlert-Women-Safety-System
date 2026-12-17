package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The receiver's rules for SOS messages that arrive late, twice, out of order, or from two people at once. */
class IncomingTransitionTest {
    private val now = 1_800_000_000_000L

    private fun msg(kind: AlertKind, sosId: String, sentAt: Long, uid: String = "s1", lat: Double? = 24.86) =
        IncomingAlert(uid, "Ayesha", "+923001234567", kind, "a distress sound was detected", "19:42", lat, lat?.let { 67.01 }, 10.0,
            test = false, sosId = sosId, sentAt = sentAt)

    private fun state(kind: AlertKind, sosId: String, sentAt: Long, safe: Boolean = false, stopped: Boolean = false, uid: String = "s1",
                      receivedAt: Long = now - 60_000) =
        IncomingState(msg(kind, sosId, sentAt, uid), safe = safe, soundStopped = stopped || safe, receivedAtMs = receivedAt, lastSentAt = sentAt)

    @Test fun firstStartRings() {
        val step = applyIncoming(emptyMap(), msg(AlertKind.START, "e1", 1000), now)
        assertEquals(IncomingAction.RING, step.action)
        assertFalse(step.states.getValue("s1").soundStopped)
        assertEquals(now, step.states.getValue("s1").receivedAtMs)
    }

    @Test fun newSosAfterStopSoundRingsAgain() {
        val prev = mapOf("s1" to state(AlertKind.START, "e1", 1000, stopped = true))
        val step = applyIncoming(prev, msg(AlertKind.START, "e2", 5000), now)
        assertEquals(IncomingAction.RING, step.action)
        assertFalse(step.states.getValue("s1").soundStopped)
    }

    @Test fun updateOfSameSosAfterStopSoundIsQuietAndKeepsLocation() {
        val prev = mapOf("s1" to state(AlertKind.START, "e1", 1000, stopped = true))
        val step = applyIncoming(prev, msg(AlertKind.UPDATE, "e1", 2000, lat = null), now)
        assertEquals(IncomingAction.QUIET_UPDATE, step.action)
        val s = step.states.getValue("s1")
        assertTrue(s.soundStopped)
        assertEquals(24.86, s.alert.lat!!, 1e-9)
        assertEquals(2000L, s.lastSentAt)
    }

    @Test fun lateStartAfterSafeOfSameSosIsIgnored() {
        val prev = mapOf("s1" to state(AlertKind.SAFE, "e1", 9000, safe = true))
        val step = applyIncoming(prev, msg(AlertKind.START, "e1", 1000), now)
        assertEquals(IncomingAction.IGNORE, step.action)
        assertEquals(prev, step.states)
    }

    @Test fun retriedStartArrivingAfterSafeIsIgnoredEvenIfNewerStamp() {
        val prev = mapOf("s1" to state(AlertKind.SAFE, "e1", 9000, safe = true))
        assertEquals(IncomingAction.IGNORE, applyIncoming(prev, msg(AlertKind.UPDATE, "e1", 9500), now).action)
    }

    @Test fun outOfOrderUpdateIsIgnored() {
        val prev = mapOf("s1" to state(AlertKind.UPDATE, "e1", 5000))
        assertEquals(IncomingAction.IGNORE, applyIncoming(prev, msg(AlertKind.UPDATE, "e1", 3000), now).action)
    }

    @Test fun duplicateStartIsIgnored() {
        val prev = mapOf("s1" to state(AlertKind.START, "e1", 1000))
        assertEquals(IncomingAction.IGNORE, applyIncoming(prev, msg(AlertKind.START, "e1", 1000), now).action)
    }

    @Test fun lateMessageFromOlderSosIsIgnored() {
        val prev = mapOf("s1" to state(AlertKind.START, "e2", 8000))
        assertEquals(IncomingAction.IGNORE, applyIncoming(prev, msg(AlertKind.UPDATE, "e1", 3000), now).action)
        assertEquals(IncomingAction.IGNORE, applyIncoming(prev, msg(AlertKind.SAFE, "e1", 4000), now).action)
    }

    @Test fun newSosAfterSafeRings() {
        val prev = mapOf("s1" to state(AlertKind.SAFE, "e1", 9000, safe = true))
        val step = applyIncoming(prev, msg(AlertKind.START, "e2", 20_000), now)
        assertEquals(IncomingAction.RING, step.action)
        assertFalse(step.states.getValue("s1").safe)
    }

    @Test fun updateOfUnknownSosRingsLikeAStart() {
        assertEquals(IncomingAction.RING, applyIncoming(emptyMap(), msg(AlertKind.UPDATE, "e1", 1000), now).action)
    }

    @Test fun safeMarksSafeAndStopsSound() {
        val prev = mapOf("s1" to state(AlertKind.START, "e1", 1000))
        val step = applyIncoming(prev, msg(AlertKind.SAFE, "e1", 2000, lat = null), now)
        assertEquals(IncomingAction.SAFE, step.action)
        val s = step.states.getValue("s1")
        assertTrue(s.safe); assertTrue(s.soundStopped)
        assertEquals(24.86, s.alert.lat!!, 1e-9)   // the last known place stays on screen
    }

    @Test fun safeFromOneSenderKeepsTheOtherAlarm() {
        val prev = mapOf("s1" to state(AlertKind.START, "a1", 1000), "s2" to state(AlertKind.START, "b1", 2000, uid = "s2"))
        val step = applyIncoming(prev, msg(AlertKind.SAFE, "b1", 3000, uid = "s2"), now)
        assertEquals(IncomingAction.SAFE, step.action)
        assertFalse(step.states.getValue("s1").safe)
        assertEquals("s1", currentIncoming(step.states)!!.alert.senderUid)
    }

    @Test fun staleStateNoLongerBlocks() {
        val prev = mapOf("s1" to state(AlertKind.SAFE, "e1", 9000, safe = true, receivedAt = now - 7 * 3600_000L))
        assertEquals(IncomingAction.RING, applyIncoming(prev, msg(AlertKind.UPDATE, "e1", 9500), now).action)
    }

    @Test fun messagesWithoutIdsStillRing() {
        val prev = mapOf("s1" to state(AlertKind.SAFE, "", 0, safe = true))
        assertEquals(IncomingAction.RING, applyIncoming(prev, msg(AlertKind.START, "", 0), now).action)
    }

    @Test fun currentPrefersActiveThenNewest() {
        assertNull(currentIncoming(emptyMap()))
        val states = mapOf(
            "s1" to state(AlertKind.START, "a1", 1000, receivedAt = now - 5000),
            "s2" to state(AlertKind.START, "b1", 1000, uid = "s2", receivedAt = now - 1000),
            "s3" to state(AlertKind.SAFE, "c1", 1000, safe = true, uid = "s3", receivedAt = now),
        )
        assertEquals("s2", currentIncoming(states)!!.alert.senderUid)
        assertEquals("s3", currentIncoming(mapOf("s3" to states.getValue("s3")))!!.alert.senderUid)
    }

    @Test fun allStatesRestoreExactly() {
        val states = mapOf("s1" to state(AlertKind.START, "a1", 1000, stopped = true), "s2" to state(AlertKind.SAFE, "b1", 2000, safe = true, uid = "s2"))
        assertEquals(states, incomingMapFromJson(incomingMapToJson(states)))
        assertEquals(emptyMap<String, IncomingState>(), incomingMapFromJson("{oops"))
    }

    @Test fun homeBannerShowsOnlyAnActiveRecentSos() {
        assertNull(activeIncoming(emptyMap(), now))
        val active = state(AlertKind.START, "a1", 1000, receivedAt = now - 60_000)
        assertEquals(active, activeIncoming(mapOf("s1" to active), now))
        assertNull(activeIncoming(mapOf("s1" to state(AlertKind.SAFE, "a1", 2000, safe = true)), now))
        assertNull(activeIncoming(mapOf("s1" to state(AlertKind.START, "a1", 1000, receivedAt = now - 7 * 3600_000L)), now))
    }

    @Test fun alertsBlockedWhenNotificationsOffOrSosChannelMuted() {
        assertTrue(alertsBlocked(notificationsOn = false, sosChannelImportance = 4))
        assertTrue(alertsBlocked(notificationsOn = true, sosChannelImportance = 0))
        assertFalse(alertsBlocked(notificationsOn = true, sosChannelImportance = 4))
        assertFalse(alertsBlocked(notificationsOn = true, sosChannelImportance = null))
    }
}
