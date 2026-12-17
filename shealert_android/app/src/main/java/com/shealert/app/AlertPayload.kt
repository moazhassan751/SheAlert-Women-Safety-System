package com.shealert.app

import android.location.Location
import org.json.JSONObject
import java.util.Locale

/** What an app alert is about: the first SOS message, a location update, or "she is safe now". */
enum class AlertKind { START, UPDATE, SAFE;
    val wire get() = name.lowercase(Locale.US)
    companion object { fun fromWire(s: String?): AlertKind? = entries.firstOrNull { it.wire == s } }
}

/** A location reduced to the three numbers the alert carries (plain data, so it can be unit-tested). */
data class Fix(val lat: Double, val lng: Double, val accM: Double)

fun Location.toFix() = Fix(latitude, longitude, accuracy.toDouble())

/**
 * Body of POST /v1/alert (server contract: shealert_android/server/src/handlers.js). [sosId] names one SOS (start to
 * safe) and [sentAt] is when this message was made, so the receiving phone can drop late or repeated messages.
 */
fun alertRequestJson(kind: AlertKind, sosId: String, sentAt: Long, reason: String, time: String, fix: Fix?, test: Boolean): JSONObject =
    JSONObject().put("kind", kind.wire).put("sosId", sosId).put("sentAt", sentAt)
        .put("reason", reason).put("time", time).put("test", test).apply {
        fix?.let { put("lat", it.lat).put("lng", it.lng).put("acc", it.accM) }
    }

/** An SOS received from someone who linked this phone. */
data class IncomingAlert(
    val senderUid: String,
    val senderName: String,
    val senderPhone: String,
    val kind: AlertKind,
    val reason: String,
    val time: String,
    val lat: Double?,
    val lng: Double?,
    val accM: Double?,
    val test: Boolean,
    val sosId: String = "",
    val sentAt: Long = 0L,
) {
    fun mapUrl(): String? = if (lat != null && lng != null) "https://maps.google.com/?q=%.6f,%.6f".format(Locale.US, lat, lng) else null
}

/** Reads a Cloud Messaging data message; null unless it is a well-formed SOS. */
fun parseIncoming(data: Map<String, String>): IncomingAlert? {
    if (data["type"] != "sos") return null
    val kind = AlertKind.fromWire(data["kind"]) ?: return null
    val uid = data["senderUid"]?.takeIf { it.isNotBlank() } ?: return null
    return IncomingAlert(
        senderUid = uid,
        senderName = data["senderName"].orEmpty(),
        senderPhone = data["senderPhone"].orEmpty(),
        kind = kind,
        reason = data["reason"].orEmpty(),
        time = data["time"].orEmpty(),
        lat = data["lat"]?.toDoubleOrNull(),
        lng = data["lng"]?.toDoubleOrNull(),
        accM = data["acc"]?.toDoubleOrNull(),
        test = data["test"] == "1",
        sosId = data["sosId"].orEmpty(),
        sentAt = data["sentAt"]?.toLongOrNull() ?: 0L,
    )
}
