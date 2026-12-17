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
import kotlinx.coroutines.flow.MutableStateFlow

/**
 * Received SOS alerts: one state per linked person (rules in [applyIncoming]), state for [IncomingAlertActivity], and
 * the notifications. The alarm sound is the notification's own sound (alarm stream, repeating until it is answered),
 * so it plays even if the app was closed. Each person has their own notification, so one person's "safe now" never
 * silences another's SOS. After "Stop sound" a quiet notification stays and leads back to the alert screen.
 */
object IncomingAlerts {
    const val CH_SOS = "incoming_sos"
    const val CH_INFO = "incoming_info"
    const val CH_ACTIVE = "incoming_active"
    const val EXTRA_UID = "sender_uid"
    private const val ID_INFO = 4101

    /** Every person's latest SOS (key: their uid). */
    val all = MutableStateFlow<Map<String, IncomingState>>(emptyMap())
    private var restored = false

    private fun prefs(context: Context) = context.getSharedPreferences("incoming", Context.MODE_PRIVATE)

    @Synchronized private fun save(context: Context, states: Map<String, IncomingState>) {
        all.value = states
        prefs(context).edit().putString("all", incomingMapToJson(states)).remove("last").apply()
    }

    /** After the app was closed, the alerts are still known (the notifications may outlive the process). */
    @Synchronized fun restore(context: Context) {
        if (restored) return
        restored = true
        val p = prefs(context)
        all.value = p.getString("all", null)?.let { incomingMapFromJson(it) }
            ?: p.getString("last", null)?.let { incomingFromJson(it) }?.let { mapOf(it.alert.senderUid to it) }
            ?: emptyMap()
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
        nm.createNotificationChannel(NotificationChannel(CH_ACTIVE, "SOS still active", NotificationManager.IMPORTANCE_LOW).apply {
            description = "Stays while someone's SOS is active after you stopped the alarm sound"
            lockscreenVisibility = Notification.VISIBILITY_PUBLIC
        })
    }

    /** An SOS message arrived (start, update or safe). */
    @Synchronized fun receive(context: Context, a: IncomingAlert) {
        ensureChannels(context)
        restore(context)
        if (Cloud.isUnlinking(context, a.senderUid)) return   // this phone already chose "Stop alerts" for them
        val step = applyIncoming(all.value, a, System.currentTimeMillis())
        if (step.action == IncomingAction.IGNORE) return
        save(context, step.states)
        val s = step.states.getValue(a.senderUid)
        val name = s.alert.senderName.ifBlank { "Someone" }
        when (step.action) {
            IncomingAction.RING -> sos(context, s.alert)
            IncomingAction.QUIET_UPDATE -> active(context, s.alert, "Location updated at ${s.alert.time} · SOS still active")
            IncomingAction.SAFE -> {
                nm(context).cancel(idFor(a.senderUid))
                info(context, "$name is safe now", "Stopped the SOS at ${a.time}", a.senderUid)
            }
            IncomingAction.IGNORE -> Unit
        }
    }

    /** Silences one person's alarm; a quiet notification stays while their SOS is active. */
    @Synchronized fun stopSound(context: Context, uid: String) {
        val s = all.value[uid] ?: return
        if (s.safe) { nm(context).cancel(idFor(uid)); return }
        save(context, all.value + (uid to s.copy(soundStopped = true)))
        nm(context).cancel(idFor(uid))
        active(context, s.alert, "SOS still active since ${s.alert.time} · tap to see where")
    }

    fun linked(context: Context, sender: AlertSender) {
        ensureChannels(context)
        Store.load(context)
        Store.setAlertSenders(Store.alertSenders.value.filterNot { it.uid == sender.uid } + sender)
        info(context, "${sender.name.ifBlank { "Someone" }} linked you", "You will now get their SOS alerts in SheAlert", null)
    }

    /** A notification id per person (stable, away from the app's other ids). */
    internal fun idFor(uid: String) = 4200 + (uid.hashCode() and 0x3FF)

    private fun nm(context: Context) = context.getSystemService(NotificationManager::class.java)

    private fun openAlert(context: Context, uid: String): PendingIntent =
        PendingIntent.getActivity(context, idFor(uid), Intent(context, IncomingAlertActivity::class.java)
            .putExtra(EXTRA_UID, uid)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)

    private fun sos(context: Context, a: IncomingAlert) {
        val open = openAlert(context, a.senderUid)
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
        nm(context).cancel(idFor(a.senderUid))             // a quiet notice may hold this id on another channel
        nm(context).notify(idFor(a.senderUid), n)
    }

    /** Quiet, ongoing: the SOS is still active but its sound was stopped. Opens the alert screen. */
    private fun active(context: Context, a: IncomingAlert, text: String) {
        nm(context).notify(idFor(a.senderUid), Notification.Builder(context, CH_ACTIVE)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle("${if (a.test) "TEST · " else ""}${a.senderName.ifBlank { "Someone" }} may be in danger")
            .setContentText(text)
            .setColor(Brand.Danger.toArgb())
            .setContentIntent(openAlert(context, a.senderUid))
            .setOngoing(true)
            .build())
    }

    private fun info(context: Context, title: String, text: String, uid: String?) {
        val open = if (uid != null) openAlert(context, uid)
            else PendingIntent.getActivity(context, 42, Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK), PendingIntent.FLAG_IMMUTABLE)
        nm(context).notify(ID_INFO, Notification.Builder(context, CH_INFO).setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title).setContentText(text).setContentIntent(open).setAutoCancel(true).build())
    }
}
