package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ReasonTest {
    @Test fun alertScreensShowPlainReasons() {
        assertEquals("You held the SOS button", friendlyReason("SOS button held"))
        assertEquals("A distress sound was detected", friendlyReason("fused alarm, audio: distress sound (p = 0.81)"))
        assertEquals("A struggle or fall was detected (demo)", friendlyReason("motion: struggle pattern (p = 0.97, simulated)"))
        assertEquals("No answer to the safety check", friendlyReason("no answer to the safety check (motion: struggle or fall pattern (p = 0.96))"))
        assertEquals("A distress sound and a struggle were detected (demo)", friendlyReason("fused alarm, motion: struggle pattern (p = 0.97, simulated)"))
        assertEquals("something else", friendlyReason("something else"))
    }
}
