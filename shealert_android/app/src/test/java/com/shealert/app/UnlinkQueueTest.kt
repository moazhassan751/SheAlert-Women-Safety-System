package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** An unlink made offline must still reach the server later, even after the app restarts. */
class UnlinkQueueTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun offlineUnlinkStaysQueuedAcrossRestart() {
        val file = tmp.root.resolve("pending_unlinks.json")
        val q = UnlinkQueue(file) { Result.failure(RuntimeException("no internet")) }
        q.add("u1")
        assertEquals(1, q.flush())
        val calls = mutableListOf<String>()
        val later = UnlinkQueue(file) { calls += it; Result.success(Unit) }   // app reopened, online again
        assertEquals(listOf("u1"), later.pending())
        assertEquals(0, later.flush())
        assertEquals(listOf("u1"), calls)
        assertEquals(emptyList<String>(), UnlinkQueue(file) { Result.success(Unit) }.pending())
    }

    @Test fun onlyFailedUnlinksStay() {
        val q = UnlinkQueue(tmp.root.resolve("q.json")) { if (it == "u2") Result.failure(RuntimeException("x")) else Result.success(Unit) }
        q.add("u1"); q.add("u2"); q.add("u3")
        assertEquals(1, q.flush())
        assertEquals(listOf("u2"), q.pending())
    }

    @Test fun sameUidQueuedOnce() {
        val q = UnlinkQueue(tmp.root.resolve("q.json")) { Result.failure(RuntimeException("x")) }
        q.add("u1"); q.add("u1")
        assertEquals(listOf("u1"), q.pending())
    }

    @Test fun thrownTransportErrorKeepsTheUid() {
        val q = UnlinkQueue(tmp.root.resolve("q.json")) { throw IllegalStateException("boom") }
        q.add("u1")
        assertEquals(1, q.flush())
    }
}
