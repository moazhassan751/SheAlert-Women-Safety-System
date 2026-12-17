package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AlertPayloadTest {
    @Test fun requestHasKindReasonTimeAndTestFlag() {
        val j = alertRequestJson(AlertKind.START, "e1", 1_800_000_000_123L, "a distress sound was detected", "19:42", Fix(24.8607, 67.0011, 12.0), test = true)
        assertEquals("start", j.getString("kind"))
        assertEquals("a distress sound was detected", j.getString("reason"))
        assertEquals("19:42", j.getString("time"))
        assertTrue(j.getBoolean("test"))
        assertEquals(24.8607, j.getDouble("lat"), 1e-9)
        assertEquals(67.0011, j.getDouble("lng"), 1e-9)
        assertEquals(12.0, j.getDouble("acc"), 1e-9)
        assertEquals("e1", j.getString("sosId"))
        assertEquals(1_800_000_000_123L, j.getLong("sentAt"))
    }

    @Test fun requestOmitsLocationWhenNull() {
        val j = alertRequestJson(AlertKind.SAFE, "e1", 1_800_000_000_123L, "", "19:58", null, test = false)
        assertEquals("safe", j.getString("kind"))
        assertFalse(j.has("lat")); assertFalse(j.has("lng")); assertFalse(j.has("acc"))
        assertFalse(j.getBoolean("test"))
    }

    private val data = mapOf(
        "type" to "sos", "kind" to "update", "senderUid" to "s1", "senderName" to "Ayesha", "senderPhone" to "+923001234567",
        "reason" to "a distress sound was detected", "time" to "19:44", "lat" to "24.86", "lng" to "67.01", "acc" to "15", "test" to "1",
        "sosId" to "e1", "sentAt" to "1800000000123",
    )

    @Test fun parseIncomingReadsAllFields() {
        val a = parseIncoming(data)!!
        assertEquals(IncomingAlert("s1", "Ayesha", "+923001234567", AlertKind.UPDATE, "a distress sound was detected", "19:44", 24.86, 67.01, 15.0, true,
            sosId = "e1", sentAt = 1_800_000_000_123L), a)
    }

    @Test fun parseIncomingIgnoresOtherTypes() {
        assertNull(parseIncoming(mapOf("type" to "linked", "senderUid" to "s1", "senderName" to "Ayesha")))
        assertNull(parseIncoming(data + ("kind" to "party")))
        assertNull(parseIncoming(data - "senderUid"))
    }

    @Test fun parseIncomingEmptyLocationIsNull() {
        val a = parseIncoming(data + mapOf("lat" to "", "lng" to "", "acc" to "", "test" to "0"))!!
        assertNull(a.lat); assertNull(a.lng); assertNull(a.accM)
        assertFalse(a.test)
        assertNull(a.mapUrl())
    }

    @Test fun parseIncomingWithoutIdsDefaultsToEmpty() {
        val a = parseIncoming(data + mapOf("sosId" to "", "sentAt" to ""))!!
        assertEquals("", a.sosId); assertEquals(0L, a.sentAt)
        assertEquals(0L, parseIncoming(data - "sentAt")!!.sentAt)
    }

    @Test fun mapUrlUsesSixDecimals() {
        assertEquals("https://maps.google.com/?q=24.860000,67.010000", parseIncoming(data)!!.mapUrl())
    }
}
