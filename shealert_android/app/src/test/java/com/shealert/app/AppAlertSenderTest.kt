package com.shealert.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AppAlertSenderTest {
    private val bodies = mutableListOf<JSONObject>()
    private val logs = mutableListOf<String>()
    private val delays = mutableListOf<Long>()

    private var active = true

    private fun sender(links: Boolean = true, replies: List<Result<JSONObject>>, onSend: () -> Unit = {}): AppAlertSender {
        val queue = ArrayDeque(replies)
        return AppAlertSender(
            transport = { b -> bodies += b; onSend(); queue.removeFirst() },
            schedule = { ms, block -> delays += ms; block() },   // runs the retry at once
            log = { logs += it },
            hasLinks = { links },
            isActive = { id -> active && id == "e1" },
            clock = { 1_800_000_000_123L },
        )
    }

    private val ok = Result.success(JSONObject().put("sent", 2).put("total", 2))

    @Test fun noLinksSendsNothing() {
        sender(links = false, replies = listOf(ok)).send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertTrue(bodies.isEmpty()); assertTrue(logs.isEmpty())
    }

    @Test fun successLogsSentOfTotal() {
        sender(replies = listOf(ok)).send(AlertKind.START, "e1", "a distress sound was detected", "19:42", Fix(24.86, 67.01, 10.0), test = false)
        assertEquals(1, bodies.size)
        assertEquals("start", bodies[0].getString("kind"))
        assertEquals(listOf("App alert sent to 2 of 2 linked contact(s)"), logs)
    }

    @Test fun failedSendRetriesOnceAndNeverThrows() {
        val s = sender(replies = listOf(Result.failure(RuntimeException("no internet")), Result.failure(RuntimeException("no internet"))))
        s.send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertEquals(2, bodies.size)
        assertEquals(listOf(30_000L), delays)
        assertEquals(listOf(
            "App alert failed (no internet); SMS is not affected. Retrying in 30 s",
            "App alert failed again (no internet)",
        ), logs)
    }

    @Test fun retrySucceedsAfterOneFailure() {
        sender(replies = listOf(Result.failure(RuntimeException("no internet")), ok)).send(AlertKind.UPDATE, "e1", "x", "19:44", null, test = true)
        assertEquals(2, bodies.size)
        assertEquals("App alert sent to 2 of 2 linked contact(s)", logs.last())
    }

    @Test fun transportExceptionIsCaught() {
        val s = AppAlertSender({ throw IllegalStateException("boom") }, { _, block -> block() }, { logs += it }, { true }, { true }, { 0L })
        s.send(AlertKind.START, "e1", "x", "19:42", null, test = true)   // must not throw
        assertEquals(2, logs.size)
        assertTrue(logs[1].startsWith("App alert failed again"))
    }

    @Test fun requestCarriesSosIdAndSendTime() {
        sender(replies = listOf(ok)).send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertEquals("e1", bodies[0].getString("sosId"))
        assertEquals(1_800_000_000_123L, bodies[0].getLong("sentAt"))
    }

    @Test fun startNotSentWhenSosAlreadyStopped() {
        active = false   // she entered her PIN while the phone was still waiting for a location fix
        sender(replies = listOf(ok)).send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertTrue(bodies.isEmpty())
        assertEquals(listOf("App alert not sent: the SOS was already stopped"), logs)
    }

    @Test fun updateOfAnOlderSosNotSent() {
        sender(replies = listOf(ok)).send(AlertKind.UPDATE, "e0", "x", "19:44", null, test = true)
        assertTrue(bodies.isEmpty())
    }

    @Test fun retryDroppedOnceSosStopped() {
        sender(replies = listOf(Result.failure(RuntimeException("no internet")), ok), onSend = { active = false })
            .send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertEquals(1, bodies.size)
        assertEquals("App alert not sent: the SOS was already stopped", logs.last())
    }

    @Test fun safeIsSentEvenThoughSosStopped() {
        active = false
        sender(replies = listOf(ok)).send(AlertKind.SAFE, "e1", "", "19:58", null, test = false)
        assertEquals(listOf("safe"), bodies.map { it.getString("kind") })
    }

    @Test fun safeRetriesUpTo10TimesEvery30s() {
        val fail = Result.failure<JSONObject>(RuntimeException("no internet"))
        sender(replies = List(10) { fail }).send(AlertKind.SAFE, "e1", "", "19:58", null, test = false)
        assertEquals(10, bodies.size)
        assertEquals(List(9) { 30_000L }, delays)
        assertEquals("App alert failed again (no internet)", logs.last())
    }

    @Test fun safeStopsRetryingOnSuccess() {
        val fail = Result.failure<JSONObject>(RuntimeException("no internet"))
        sender(replies = listOf(fail, fail, ok)).send(AlertKind.SAFE, "e1", "", "19:58", null, test = false)
        assertEquals(3, bodies.size)
        assertEquals("App alert sent to 2 of 2 linked contact(s)", logs.last())
    }

    @Test fun testFlagPassedThrough() {
        sender(replies = listOf(ok)).send(AlertKind.START, "e1", "x", "19:42", null, test = true)
        assertTrue(bodies[0].getBoolean("test"))
    }
}
