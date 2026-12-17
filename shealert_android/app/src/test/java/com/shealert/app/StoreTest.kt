package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StoreTest {
    @Test fun distanceOfOneDegreeLatitude() {
        // 1 degree of latitude is about 111.2 km on a 6371 km sphere
        assertEquals(111_195.0, distanceM(24.0, 67.0, 25.0, 67.0), 5.0)
        assertEquals(0.0, distanceM(24.86, 67.0, 24.86, 67.0), 1e-6)
    }

    @Test fun insideZoneUsesTheRadius() {
        val home = SafeZone("Home", 24.8600, 67.0000, 150.0)
        val uni = SafeZone("Uni", 24.9000, 67.1000, 300.0)
        // 0.001 degree latitude ~ 111 m: inside 150 m; 0.002 ~ 222 m: outside
        assertEquals("Home", insideZone(24.8610, 67.0000, listOf(home, uni))?.name)
        assertNull(insideZone(24.8620, 67.0000, listOf(home, uni)))
        assertEquals("Uni", insideZone(24.9020, 67.1000, listOf(home, uni))?.name)
        assertNull(insideZone(24.86, 67.0, emptyList()))
    }

    @Test fun sosMessageTexts() {
        val first = sosMessage("Ayesha", "21:04", "fused alarm, audio: distress sound (p = 0.95)", null, followUp = false)
        assertTrue(first.startsWith("SheAlert SOS 21:04: Ayesha may be in danger (a distress sound was detected)."))
        assertTrue(sosMessage("Ayesha", "21:04", "SOS button held", null, followUp = false).contains("(the SOS button was held)"))
        assertTrue(first.contains("location unavailable"))
        assertTrue(first.contains("police (15)"))
        val anon = sosMessage("", "21:04", "panic", null, followUp = false)
        assertTrue(anon.contains("A SheAlert user may be in danger"))
        val upd = sosMessage("Ayesha", "21:06", "x", null, followUp = true)
        assertEquals("SheAlert SOS update 21:06: Ayesha's location: location unavailable", upd)
        assertFalse(upd.contains("police"))
    }

    @Test fun contactsJsonRoundTripKeepsLinkedUid() {
        val list = listOf(Contact("Sara", "+923001111111", linkedUid = "r1"), Contact("Hina", "+923002222222"))
        assertEquals(list, contactsFromJson(contactsToJson(list)))
    }

    @Test fun oldContactsJsonWithoutLinkedUidStillLoads() {
        val old = """[{"name":"Sara","number":"+923001111111"}]"""
        assertEquals(listOf(Contact("Sara", "+923001111111", linkedUid = null)), contactsFromJson(old))
    }

    @Test fun alertSendersRoundTrip() {
        val list = listOf(AlertSender("s1", "Ayesha"))
        assertEquals(list, alertSendersFromJson(alertSendersToJson(list)))
        assertEquals(emptyList<AlertSender>(), alertSendersFromJson("not json"))
    }
}
