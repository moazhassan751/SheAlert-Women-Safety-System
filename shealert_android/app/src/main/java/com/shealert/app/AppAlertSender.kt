package com.shealert.app

import org.json.JSONObject

/**
 * Sends one app alert (POST /v1/alert) to the contacts who linked their SheAlert app. Never throws and never touches
 * the SMS: a failure is logged and retried every 30 s (once for an SOS or update, up to 10 tries in all for "safe now",
 * so a stopped alarm does not keep ringing on their phone). An SOS or update is dropped, retries included, once that
 * SOS is no longer active. Threading, HTTP and the clock are injected (see [SosSender]).
 */
class AppAlertSender(
    private val transport: (JSONObject) -> Result<JSONObject>,
    private val schedule: (delayMs: Long, block: () -> Unit) -> Unit,
    private val log: (String) -> Unit,
    private val hasLinks: () -> Boolean,
    private val isActive: (sosId: String) -> Boolean,
    private val clock: () -> Long,
) {
    fun send(kind: AlertKind, sosId: String, reason: String, time: String, fix: Fix?, test: Boolean) {
        if (!hasLinks()) return
        val body = alertRequestJson(kind, sosId, clock(), reason, time, fix, test)
        attempt(kind, sosId, body, tries = if (kind == AlertKind.SAFE) SAFE_TRIES else 2)
    }

    private fun attempt(kind: AlertKind, sosId: String, body: JSONObject, tries: Int) {
        if (kind != AlertKind.SAFE && !isActive(sosId)) { log("App alert not sent: the SOS was already stopped"); return }
        val r = runCatching { transport(body).getOrThrow() }
        r.onSuccess { log("App alert sent to ${it.optInt("sent")} of ${it.optInt("total")} linked contact(s)") }
        r.onFailure { e ->
            val why = e.message ?: e.javaClass.simpleName
            if (tries > 1) {
                log("App alert failed ($why); SMS is not affected. Retrying in 30 s")
                schedule(RETRY_MS) { attempt(kind, sosId, body, tries - 1) }
            } else log("App alert failed again ($why)")
        }
    }

    companion object {
        const val RETRY_MS = 30_000L
        const val SAFE_TRIES = 10
    }
}
