package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LinkCodeTest {
    @Test fun formatsWithDash() = assertEquals("K7P-Q2M", formatCode("K7PQ2M"))

    @Test fun normalizeAcceptsLowercaseAndDash() {
        assertEquals("K7PQ2M", normalizeCode(" k7p-q2m "))
        assertEquals("K7PQ2M", normalizeCode("K7P Q2M"))
    }

    @Test fun normalizeRejectsAmbiguousLetters() {
        for (bad in listOf("K7P-Q0M", "K7P-QOM", "K7P-Q1M", "K7P-QIM", "K7P-QLM")) assertNull(bad, normalizeCode(bad))
    }

    @Test fun normalizeRejectsWrongLength() {
        assertNull(normalizeCode("K7PQ2"))
        assertNull(normalizeCode("K7PQ2MM"))
        assertNull(normalizeCode(""))
    }

    @Test fun alphabetMatchesServer() = assertEquals("23456789ABCDEFGHJKMNPQRSTUVWXYZ", CODE_ALPHABET)
}
