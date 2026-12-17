package com.shealert.app

import org.json.JSONArray
import org.json.JSONObject

/** The SOS this phone received from one linked person, as the full-screen alert shows it. */
data class IncomingState(
    val alert: IncomingAlert,
    val safe: Boolean = false,
    val soundStopped: Boolean = false,
    val receivedAtMs: Long = 0L,
    val lastSentAt: Long = 0L,
)

/** What the phone does with a message: ring the alarm, update quietly, show "safe now", or drop it. */
enum class IncomingAction { RING, QUIET_UPDATE, SAFE, IGNORE }

data class IncomingStep(val states: Map<String, IncomingState>, val action: IncomingAction)

/** After this long without news, a person's old SOS no longer affects how a new message is handled. */
const val INCOMING_STALE_MS = 6 * 3600_000L

/**
 * The receiver's rules, one state per sender (so "safe" from one person never silences another).
 * - A new SOS (new sosId) always rings, even if the alarm of an earlier SOS was silenced.
 * - Nothing that arrives after "safe" for the same SOS is shown again (late or retried messages).
 * - A message older than the last one handled for that person is dropped (out of order or a duplicate).
 * - Updates to an SOS whose sound was stopped stay quiet; an update of an SOS we never saw rings like a start.
 * Messages without ids (sosId "" / sentAt 0) are never dropped: a missed alarm is worse than an extra one.
 */
fun applyIncoming(states: Map<String, IncomingState>, a: IncomingAlert, nowMs: Long): IncomingStep {
    val ignore = IncomingStep(states, IncomingAction.IGNORE)
    val prev = states[a.senderUid]?.takeIf { nowMs - it.receivedAtMs <= INCOMING_STALE_MS }
    val same = prev != null && a.sosId.isNotEmpty() && a.sosId == prev.alert.sosId
    val older = prev != null && a.sentAt > 0 && prev.lastSentAt > 0 && a.sentAt <= prev.lastSentAt
    if (same && (prev!!.safe || older)) return ignore
    if (!same && older && a.sosId.isNotEmpty() && a.sentAt < prev!!.lastSentAt) return ignore

    fun put(s: IncomingState) = states + (a.senderUid to s)
    if (a.kind == AlertKind.SAFE) {
        val shown = if (same) prev!!.alert.copy(kind = AlertKind.SAFE, time = a.time, sentAt = a.sentAt) else a
        return IncomingStep(put(IncomingState(shown, safe = true, soundStopped = true, receivedAtMs = nowMs, lastSentAt = a.sentAt)), IncomingAction.SAFE)
    }
    val merged = if (same && a.lat == null) a.copy(lat = prev!!.alert.lat, lng = prev.alert.lng, accM = prev.alert.accM) else a
    val quiet = same && prev!!.soundStopped
    val next = IncomingState(merged, safe = false, soundStopped = quiet, receivedAtMs = nowMs, lastSentAt = a.sentAt)
    return IncomingStep(put(next), if (quiet) IncomingAction.QUIET_UPDATE else IncomingAction.RING)
}

/** The alert to show: an active SOS before a "safe" one, the newest first. */
fun currentIncoming(states: Map<String, IncomingState>): IncomingState? =
    states.values.sortedWith(compareBy<IncomingState> { it.safe }.thenByDescending { it.receivedAtMs }).firstOrNull()

internal fun incomingToJson(s: IncomingState): String = JSONObject().apply {
    val a = s.alert
    put("senderUid", a.senderUid); put("senderName", a.senderName); put("senderPhone", a.senderPhone); put("kind", a.kind.wire)
    put("reason", a.reason); put("time", a.time); put("test", a.test); put("safe", s.safe); put("soundStopped", s.soundStopped)
    put("sosId", a.sosId); put("sentAt", a.sentAt); put("receivedAtMs", s.receivedAtMs); put("lastSentAt", s.lastSentAt)
    a.lat?.let { put("lat", it) }; a.lng?.let { put("lng", it) }; a.accM?.let { put("acc", it) }
}.toString()

internal fun incomingFromJson(text: String): IncomingState? = runCatching {
    val o = JSONObject(text)
    fun d(k: String) = if (o.has(k)) o.getDouble(k) else null
    IncomingState(IncomingAlert(o.getString("senderUid"), o.optString("senderName"), o.optString("senderPhone"),
        AlertKind.fromWire(o.getString("kind"))!!, o.optString("reason"), o.optString("time"), d("lat"), d("lng"), d("acc"), o.optBoolean("test"),
        sosId = o.optString("sosId"), sentAt = o.optLong("sentAt")),
        safe = o.optBoolean("safe"), soundStopped = o.optBoolean("soundStopped"),
        receivedAtMs = o.optLong("receivedAtMs"), lastSentAt = o.optLong("lastSentAt"))
}.getOrNull()

internal fun incomingMapToJson(states: Map<String, IncomingState>): String =
    JSONArray().apply { states.values.forEach { put(JSONObject(incomingToJson(it))) } }.toString()

internal fun incomingMapFromJson(text: String): Map<String, IncomingState> = runCatching {
    val arr = JSONArray(text)
    (0 until arr.length()).mapNotNull { incomingFromJson(arr.getJSONObject(it).toString()) }.associateBy { it.alert.senderUid }
}.getOrDefault(emptyMap())

/** The SOS to show as a banner on Home: someone's alert that is still active and not stale. */
fun activeIncoming(states: Map<String, IncomingState>, nowMs: Long): IncomingState? =
    currentIncoming(states.filterValues { !it.safe && nowMs - it.receivedAtMs <= INCOMING_STALE_MS })

/** True when an SOS from a linked person could not ring: notifications off, or the SOS channel muted (importance 0). */
fun alertsBlocked(notificationsOn: Boolean, sosChannelImportance: Int?): Boolean =
    !notificationsOn || sosChannelImportance == 0
