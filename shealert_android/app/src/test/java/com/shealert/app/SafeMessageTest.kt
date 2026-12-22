package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The "I'm safe" SMS sent to every contact when the user stops an SOS with her PIN (22 Dec 2026). */
class SafeMessageTest {
    @Test fun namesTheUserAndSaysTheSosIsStopped() {
        val m = safeMessage("Ayesha", "21:40")
        assertEquals("SheAlert 21:40: Ayesha is safe now. The SOS was stopped with the PIN. No help is needed.", m)
    }

    @Test fun worksWithoutAName() {
        assertTrue(safeMessage("", "09:05").startsWith("SheAlert 09:05: A SheAlert user is safe now."))
    }

    @Test fun fitsInOneSms() {
        assertTrue(safeMessage("A".repeat(30), "23:59").length <= 160)
    }
}
