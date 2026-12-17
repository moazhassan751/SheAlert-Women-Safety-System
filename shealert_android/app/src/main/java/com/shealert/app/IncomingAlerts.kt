package com.shealert.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.RingtoneManager
import androidx.compose.ui.graphics.toArgb
import org.json.JSONObject
import kotlinx.coroutines.flow.MutableStateFlow

/** The SOS this phone received from a linked person, as the full-screen alert shows it. */
data class IncomingState(val alert: IncomingAlert, val safe: Boolean = false, val soundStopped: Boolean = false)

/**
 * Received SOS alerts: state for [IncomingAlertActivity], and the notifications. The alarm sound is the notification's
 * own sound (alarm stream, repeating until it is answered), so it plays even if the app was closed.
 */
object IncomingAlerts {
    const val CH_SOS = "incoming_sos"
    const val CH_INFO = "incoming_info"
    private const val ID_SOS = 4100
    private const val ID_INFO = 4101

    val state = MutableStateFlow<IncomingState?>(null)

    private fun prefs(context: Context) = context.getSharedPreferences("incoming", Context.MODE_PRIVATE)

    private fun save(context: Context, s: IncomingState?) {
        state.value = s
        prefs(context).edit().putString("last", s?.let { incomingToJson(it) }).apply()
    }

    /** After the app was closed, the alert is still known (the notification may outlive the process). */
    fun restore(context: Context) {
        if (state.value == null) state.value = prefs(context).getString("last", null)?.let { incomingFromJson(it) }
    }

    fun ensureChannels(context: Context) {
        val nm = context.getSystemService(NotificationManager::class.java)
        val alarm = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM) ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE)
        nm.createNotificationChannel(NotificationChannel(CH_SOS, "SOS from your people", NotificationManager.IMPORTANCE_HIGH).apply {
            description = "A full-screen alarm when someone who linked you needs help"
            setSound(alarm, AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
            enableVibration(true); vibrationPattern = longArrayOf(0, 800, 400, 800, 400, 800)
            lockscreenVisibility = Notification.VISIBILITY_PUBLIC
            setBypassDnd(true)   // honoured only if the user allows SheAlert in Do Not Disturb
        })
        nm.createNotificationChannel(NotificationChannel(CH_INFO, "Alert updates", NotificationManager.IMPORTANCE_DEFAULT).apply {
            description = "Linking and \"safe now\" messages"
        })
    }

    /** An SOS message arrived (start, update or safe). */
    fun receive(context: Context, a: IncomingAlert) {
        ensureChannels(context)
        restore(context)
        val prev = state.value?.takeIf { it.alert.senderUid == a.senderUid }
        when (a.kind) {
            AlertKind.SAFE -> {
                val last = prev?.alert ?: a
                save(context, IncomingState(last.copy(time = a.time, kind = AlertKind.SAFE), safe = true, soundStopped = true))
                nm(context).cancel(ID_SOS)
                info(context, "${a.senderName.ifBlank { "They" }} is safe now", "Stopped the SOS at ${a.time}")
            }
            else -> {
                val merged = if (a.kind == AlertKind.UPDATE && prev != null && a.lat == null) a.copy(lat = prev.alert.lat, lng = prev.alert.lng, accM = prev.alert.accM) else a
                val stopped = prev != null && !prev.safe && prev.soundStopped
                save(context, IncomingState(merged, safe = false, soundStopped = stopped))
                if (stopped) info(context, "${merged.senderName} — location updated", "SOS still active (${merged.time})")
                else sos(context, merged)
            }
        }
    }

    fun stopSound(context: Context) {
        nm(context).cancel(ID_SOS)
        save(context, state.value?.copy(soundStopped = true))
    }

    fun linked(context: Context, sender: AlertSender) {
        ensureChannels(context)
        Store.load(context)
        Store.setAlertSenders(Store.alertSenders.value.filterNot { it.uid == sender.uid } + sender)
        info(context, "${sender.name.ifBlank { "Someone" }} linked you", "You will now get their SOS alerts in SheAlert")
    }

    private fun nm(context: Context) = context.getSystemService(NotificationManager::class.java)

    private fun sos(context: Context, a: IncomingAlert) {
        val open = PendingIntent.getActivity(context, 41, Intent(context, IncomingAlertActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val n = Notification.Builder(context, CH_SOS)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle("${if (a.test) "TEST · " else ""}${a.senderName.ifBlank { "Someone" }} may be in danger")
            .setContentText("${a.reason.replaceFirstChar { it.uppercase() }} · ${a.time}")
            .setCategory(Notification.CATEGORY_ALARM)
            .setColor(Brand.Danger.toArgb())
            .setFullScreenIntent(open, true)
            .setContentIntent(open)
            .setAutoCancel(false)
            .setOngoing(true)
            .build()
        n.flags = n.flags or Notification.FLAG_INSISTENT   // the alarm repeats until answered
        nm(context).notify(ID_SOS, n)
    }

    private fun info(context: Context, title: String, text: String) {
        val open = PendingIntent.getActivity(context, 42, Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK), PendingIntent.FLAG_IMMUTABLE)
        nm(context).notify(ID_INFO, Notification.Builder(context, CH_INFO).setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title).setContentText(text).setContentIntent(open).setAutoCancel(true).build())
    }
}

internal fun incomingToJson(s: IncomingState): String = JSONObject().apply {
    val a = s.alert
    put("senderUid", a.senderUid); put("senderName", a.senderName); put("senderPhone", a.senderPhone); put("kind", a.kind.wire)
    put("reason", a.reason); put("time", a.time); put("test", a.test); put("safe", s.safe); put("soundStopped", s.soundStopped)
    a.lat?.let { put("lat", it) }; a.lng?.let { put("lng", it) }; a.accM?.let { put("acc", it) }
}.toString()

internal fun incomingFromJson(text: String): IncomingState? = runCatching {
    val o = JSONObject(text)
    fun d(k: String) = if (o.has(k)) o.getDouble(k) else null
    IncomingState(IncomingAlert(o.getString("senderUid"), o.optString("senderName"), o.optString("senderPhone"),
        AlertKind.fromWire(o.getString("kind"))!!, o.optString("reason"), o.optString("time"), d("lat"), d("lng"), d("acc"), o.optBoolean("test")),
        safe = o.optBoolean("safe"), soundStopped = o.optBoolean("soundStopped"))
}.getOrNull()
