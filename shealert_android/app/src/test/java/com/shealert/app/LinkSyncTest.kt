package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** The phone's link list follows the server's, so "App linked" and the senders list cannot go stale. */
class LinkSyncTest {
    private val sara = Contact("Sara", "+923001111111", linkedUid = "r1")
    private val hina = Contact("Hina", "+923002222222", linkedUid = "r2")
    private val amna = Contact("Amna", "+923003333333")

    @Test fun linkGoneOnServerClearsTheBadge() {
        val (contacts, _) = reconcileLinks(listOf(sara, hina, amna), sending = setOf("r1"), receiving = emptyList(), pendingUnlinks = emptySet())
        assertEquals("r1", contacts[0].linkedUid)
        assertNull(contacts[1].linkedUid)
        assertNull(contacts[2].linkedUid)
    }

    @Test fun sendersFollowTheServerExceptPendingUnlinks() {
        val receiving = listOf(AlertSender("s1", "Ayesha"), AlertSender("s2", "Zara"))
        val (_, senders) = reconcileLinks(emptyList(), emptySet(), receiving, pendingUnlinks = setOf("s2"))
        assertEquals(listOf(AlertSender("s1", "Ayesha")), senders)
    }

    @Test fun linkingAnAppMovesItFromAnotherContact() {
        val out = linkContact(listOf(sara, hina, amna), amna, "r1")
        assertNull(out[0].linkedUid)
        assertEquals("r2", out[1].linkedUid)
        assertEquals("r1", out[2].linkedUid)
    }
}
