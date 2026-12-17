package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class IncomingStateTest {
    @Test fun savedAlertRestoresExactly() {
        val s = IncomingState(IncomingAlert("s1", "Ayesha", "+923001234567", AlertKind.UPDATE, "a distress sound was detected", "19:44",
            24.86, 67.01, 15.0, test = true), safe = false, soundStopped = true)
        assertEquals(s, incomingFromJson(incomingToJson(s)))
    }

    @Test fun savedSafeAlertWithoutLocationRestores() {
        val s = IncomingState(IncomingAlert("s1", "", "", AlertKind.SAFE, "", "19:58", null, null, null, test = false), safe = true, soundStopped = true)
        assertEquals(s, incomingFromJson(incomingToJson(s)))
    }

    @Test fun brokenSaveRestoresNothing() = assertNull(incomingFromJson("{oops"))
}
