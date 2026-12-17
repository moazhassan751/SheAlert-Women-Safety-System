package com.shealert.app

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** [linkedUid]: the contact's SheAlert app, once linked with a code (they also get the SOS in their app). */
data class Contact(val name: String, val number: String, val linkedUid: String? = null)

/** Someone whose SOS this phone receives in the app (they linked this phone's code). */
data class AlertSender(val uid: String, val name: String)
data class SafeZone(val name: String, val lat: Double, val lon: Double, val radiusM: Double)
data class Stats(
    val protectedSeconds: Double = 0.0,
    val checks: Int = 0,
    val checksCancelled: Int = 0,        // the user said "I'm safe": a false alarm, counted for the real-world FA rate
    val sosAutomatic: Int = 0,
    val sosPanic: Int = 0,
    val judgeCalls: Int = 0,
    val judgeMsTotal: Double = 0.0,
)

/** Everything kept on the phone between runs (JSON files in the app's private storage; nothing leaves the phone except an SOS: the SMS, and the app alert to linked contacts through the alerts server). */
object Store {
    val contacts = MutableStateFlow<List<Contact>>(emptyList())
    val alertSenders = MutableStateFlow<List<AlertSender>>(emptyList())
    val zones = MutableStateFlow<List<SafeZone>>(emptyList())
    val stats = MutableStateFlow(Stats())
    val history = MutableStateFlow<List<LogEntry>>(emptyList())
    private lateinit var dir: File
    private var loaded = false

    @Synchronized
    fun load(context: Context) {
        if (loaded) return
        dir = context.filesDir
        contacts.value = contactsFromJson(readText("contacts.json"))
        alertSenders.value = alertSendersFromJson(readText("alert_senders.json"))
        zones.value = readArray("zones.json") { SafeZone(it.getString("name"), it.getDouble("lat"), it.getDouble("lon"), it.getDouble("radius_m")) }
        history.value = readArray("history.json") { LogEntry(it.getString("time"), it.getString("text"), Decision.valueOf(it.getString("level"))) }
        stats.value = runCatching {
            val o = JSONObject(File(dir, "stats.json").readText())
            Stats(o.optDouble("protected_s", 0.0), o.optInt("checks"), o.optInt("checks_cancelled"), o.optInt("sos_auto"),
                o.optInt("sos_panic"), o.optInt("judge_calls"), o.optDouble("judge_ms_total", 0.0))
        }.getOrDefault(Stats())
        loaded = true
    }

    private fun <T> readArray(name: String, f: (JSONObject) -> T): List<T> = runCatching {
        val a = JSONArray(File(dir, name).readText())
        List(a.length()) { f(a.getJSONObject(it)) }
    }.getOrDefault(emptyList())

    private fun readText(name: String) = runCatching { File(dir, name).readText() }.getOrDefault("[]")

    private fun write(name: String, text: String) = runCatching { File(dir, name).writeText(text) }

    fun setContacts(list: List<Contact>) {
        contacts.value = list
        write("contacts.json", contactsToJson(list))
    }

    fun setAlertSenders(list: List<AlertSender>) {
        alertSenders.value = list
        write("alert_senders.json", alertSendersToJson(list))
    }

    fun setZones(list: List<SafeZone>) {
        zones.value = list
        write("zones.json", JSONArray(list.map { JSONObject().put("name", it.name).put("lat", it.lat).put("lon", it.lon).put("radius_m", it.radiusM) }).toString())
    }

    @Synchronized
    fun addHistory(e: LogEntry) {
        history.value = (listOf(e) + history.value).take(300)
        write("history.json", JSONArray(history.value.map { JSONObject().put("time", it.time).put("text", it.text).put("level", it.level.name) }).toString())
    }

    /** Counted events (checks, SOS): saved at once. */
    @Synchronized
    fun updateStats(f: (Stats) -> Stats) {
        stats.value = f(stats.value)
        flushStats()
    }

    private var lastFlush = 0L

    /** Frequent counters (protected time, judge calls): kept in memory and saved at most every 30 s. */
    @Synchronized
    private fun updateQuiet(f: (Stats) -> Stats) {
        stats.value = f(stats.value)
        val now = System.currentTimeMillis()
        if (now - lastFlush > 30_000) flushStats()
    }

    fun addProtected(seconds: Double) = updateQuiet { it.copy(protectedSeconds = it.protectedSeconds + seconds) }
    fun updateStatsLight(judgeMs: Double) = updateQuiet { it.copy(judgeCalls = it.judgeCalls + 1, judgeMsTotal = it.judgeMsTotal + judgeMs) }

    @Synchronized
    fun flushStats() {
        if (!loaded) return
        lastFlush = System.currentTimeMillis()
        val s = stats.value
        write("stats.json", JSONObject().put("protected_s", s.protectedSeconds).put("checks", s.checks).put("checks_cancelled", s.checksCancelled)
            .put("sos_auto", s.sosAutomatic).put("sos_panic", s.sosPanic).put("judge_calls", s.judgeCalls).put("judge_ms_total", s.judgeMsTotal).toString())
    }

    fun clearHistory() {
        history.value = emptyList(); write("history.json", "[]")
        updateStats { Stats() }
    }
}

/** Is a point inside any safe zone? Pure function (unit-tested). */
fun insideZone(lat: Double, lon: Double, zones: List<SafeZone>): SafeZone? = zones.firstOrNull { distanceM(lat, lon, it.lat, it.lon) <= it.radiusM }

fun distanceM(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
    val r = 6_371_000.0
    val p1 = Math.toRadians(lat1); val p2 = Math.toRadians(lat2)
    val dp = p2 - p1; val dl = Math.toRadians(lon2 - lon1)
    val a = Math.sin(dp / 2).let { it * it } + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2).let { it * it }
    return 2 * r * Math.asin(Math.sqrt(a))
}

fun contactsToJson(list: List<Contact>): String =
    JSONArray(list.map { c -> JSONObject().put("name", c.name).put("number", c.number).apply { c.linkedUid?.let { put("linked_uid", it) } } }).toString()

fun contactsFromJson(text: String): List<Contact> = runCatching {
    val a = JSONArray(text)
    List(a.length()) { i -> a.getJSONObject(i).let { Contact(it.getString("name"), it.getString("number"), it.optString("linked_uid").ifBlank { null }) } }
}.getOrDefault(emptyList())

fun alertSendersToJson(list: List<AlertSender>): String =
    JSONArray(list.map { JSONObject().put("uid", it.uid).put("name", it.name) }).toString()

fun alertSendersFromJson(text: String): List<AlertSender> = runCatching {
    val a = JSONArray(text)
    List(a.length()) { i -> a.getJSONObject(i).let { AlertSender(it.getString("uid"), it.getString("name")) } }
}.getOrDefault(emptyList())
