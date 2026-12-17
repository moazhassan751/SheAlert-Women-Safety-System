package com.shealert.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AppAlertSenderTest {
    private val bodies = mutableListOf<JSONObject>()
    private val logs = mutableListOf<String>()
    private val delays = mutableListOf<Long>()

    private fun sender(links: Boolean = true, replies: List<Result<JSONObject>>): AppAlertSender {
        val queue = ArrayDeque(replies)
        return AppAlertSender(
            transport = { b -> bodies += b; queue.removeFirst() },
            schedule = { ms, block -> delays += ms; block() },   // runs the retry at once
            log = { logs += it },
            hasLinks = { links },
        )
    }

    private val ok = Result.success(JSONObject().put("sent", 2).put("total", 2))

    @Test fun noLinksSendsNothing() {
        sender(links = false, replies = listOf(ok)).send(AlertKind.START, "x", "19:42", null, test = true)
        assertTrue(bodies.isEmpty()); assertTrue(logs.isEmpty())
    }

    @Test fun successLogsSentOfTotal() {
        sender(replies = listOf(ok)).send(AlertKind.START, "a distress sound was detected", "19:42", Fix(24.86, 67.01, 10.0), test = false)
        assertEquals(1, bodies.size)
        assertEquals("start", bodies[0].getString("kind"))
        assertEquals(listOf("App alert sent to 2 of 2 linked contact(s)"), logs)
    }

    @Test fun failedSendRetriesOnceAndNeverThrows() {
        val s = sender(replies = listOf(Result.failure(RuntimeException("no internet")), Result.failure(RuntimeException("no internet"))))
        s.send(AlertKind.START, "x", "19:42", null, test = true)
        assertEquals(2, bodies.size)
        assertEquals(listOf(30_000L), delays)
        assertEquals(listOf(
            "App alert failed (no internet); SMS is not affected. Retrying in 30 s",
            "App alert failed again (no internet)",
        ), logs)
    }

    @Test fun retrySucceedsAfterOneFailure() {
        sender(replies = listOf(Result.failure(RuntimeException("no internet")), ok)).send(AlertKind.UPDATE, "x", "19:44", null, test = true)
        assertEquals(2, bodies.size)
        assertEquals("App alert sent to 2 of 2 linked contact(s)", logs.last())
    }

    @Test fun transportExceptionIsCaught() {
        val s = AppAlertSender({ throw IllegalStateException("boom") }, { _, block -> block() }, { logs += it }, { true })
        s.send(AlertKind.START, "x", "19:42", null, test = true)   // must not throw
        assertEquals(2, logs.size)
        assertTrue(logs[1].startsWith("App alert failed again"))
    }

    @Test fun safeKindUsesSameRetry() {
        sender(replies = listOf(Result.failure(RuntimeException("no internet")), ok)).send(AlertKind.SAFE, "", "19:58", null, test = false)
        assertEquals(listOf("safe", "safe"), bodies.map { it.getString("kind") })
        assertEquals(listOf(30_000L), delays)
    }

    @Test fun testFlagPassedThrough() {
        sender(replies = listOf(ok)).send(AlertKind.START, "x", "19:42", null, test = true)
        assertTrue(bodies[0].getBoolean("test"))
    }
}
