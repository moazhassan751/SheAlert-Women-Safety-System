package com.shealert.app

import org.json.JSONObject

/**
 * Sends one app alert (POST /v1/alert) to the contacts who linked their SheAlert app. Never throws and never touches
 * the SMS: a failure is logged and retried once after 30 s. Threading and HTTP are injected (see [SosSender]).
 */
class AppAlertSender(
    private val transport: (JSONObject) -> Result<JSONObject>,
    private val schedule: (delayMs: Long, block: () -> Unit) -> Unit,
    private val log: (String) -> Unit,
    private val hasLinks: () -> Boolean,
) {
    fun send(kind: AlertKind, reason: String, time: String, fix: Fix?, test: Boolean) {
        if (!hasLinks()) return
        attempt(alertRequestJson(kind, reason, time, fix, test), first = true)
    }

    private fun attempt(body: JSONObject, first: Boolean) {
        val r = runCatching { transport(body).getOrThrow() }
        r.onSuccess { log("App alert sent to ${it.optInt("sent")} of ${it.optInt("total")} linked contact(s)") }
        r.onFailure { e ->
            val why = e.message ?: e.javaClass.simpleName
            if (first) {
                log("App alert failed ($why); SMS is not affected. Retrying in 30 s")
                schedule(RETRY_MS) { attempt(body, first = false) }
            } else log("App alert failed again ($why)")
        }
    }

    companion object { const val RETRY_MS = 30_000L }
}
