package com.shealert.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.media.RingtoneManager
import android.os.Build
import android.os.Handler
import android.telephony.SmsManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** The SOS text (pure, unit-tested). */
/** The reason in plain words for the contact, e.g. "a distress sound was detected". */
internal fun smsReason(raw: String): String {
    val plain = friendlyReason(raw)
    return if (plain == "You held the SOS button") "the SOS button was held" else plain.replaceFirstChar { it.lowercase() }
}

fun sosMessage(user: String, time: String, reason: String, loc: Location?, followUp: Boolean): String {
    val who = user.ifBlank { "A SheAlert user" }
    val where = loc?.let { "https://maps.google.com/?q=%.6f,%.6f (±%.0f m)".format(Locale.US, it.latitude, it.longitude, it.accuracy) }
        ?: "location unavailable"
    return if (followUp) "SheAlert SOS update $time: $who's location: $where"
    else "SheAlert SOS $time: $who may be in danger (${smsReason(reason)}). Location: $where. Please call them now, or the police (15)."
}

/** The "I'm safe" SMS (22 Dec 2026), sent to every contact when the user stops an SOS with her PIN (pure, unit-tested). */
fun safeMessage(user: String, time: String): String =
    "SheAlert $time: ${user.ifBlank { "A SheAlert user" }} is safe now. The SOS was stopped with the PIN. No help is needed."

/**
 * Sends the SOS by SMS (with a map link) to every emergency contact, and updates it every few minutes while the SOS
 * is active. In TEST MODE (the default) no SMS is sent: the message is shown in the event log instead.
 * At the same time, on its own thread, the SOS goes to contacts who linked their SheAlert app ([AppAlertSender];
 * in test mode those alerts are sent, marked TEST). The app alert can never delay or block the SMS.
 */
class SosSender(private val context: Context, private val settings: Settings) {
    private val io = Executors.newSingleThreadExecutor()
    private val alertIo = Executors.newSingleThreadScheduledExecutor()
    private val appAlerts = AppAlertSender(
        transport = { Cloud.post("/v1/alert", it) },
        schedule = { ms, block -> alertIo.schedule(block, ms, TimeUnit.MILLISECONDS) },
        log = { AppState.log(it, Decision.SOS) },
        hasLinks = { Store.contacts.value.any { it.linkedUid != null } },
        isActive = { id -> AppState.live.value.sosActive && id == sosId },
        clock = System::currentTimeMillis,
    )

    /** Names the current SOS, from trigger to "safe now", so receiving phones can drop late or repeated messages. */
    @Volatile var sosId: String = newSosId()
        private set

    /** Called when a new SOS starts (not for a second alarm while one is already active). */
    fun newEpisode() { sosId = newSosId() }

    private fun newSosId() = UUID.randomUUID().toString().take(12)

    private fun now() = SimpleDateFormat("HH:mm", Locale.US).format(Date())

    /** "She is safe now" to linked apps and, by SMS, to every contact, when the user stops the SOS with her PIN. */
    fun sendSafe() {
        val time = now()
        val id = sosId
        alertIo.execute { appAlerts.send(AlertKind.SAFE, id, "", time, null, settings.testMode) }
        io.execute { sms(safeMessage(settings.userName, time), "\"I'm safe\"") }
    }

    /** SMS to every contact (or, in test mode, only to the event log). [what] names the message in the log. */
    private fun sms(msg: String, what: String) {
        val to = Store.contacts.value
        when {
            settings.testMode || to.isEmpty() ->
                AppState.log("TEST MODE, not sent${if (to.isEmpty()) " (no contacts)" else " to ${to.joinToString { it.name }}"}: $msg", Decision.SOS)
            context.checkSelfPermission(Manifest.permission.SEND_SMS) != PackageManager.PERMISSION_GRANTED ->
                AppState.log("SMS permission missing: $what NOT sent", Decision.SOS)
            else -> {
                val sms = if (Build.VERSION.SDK_INT >= 31) context.getSystemService(SmsManager::class.java) else @Suppress("DEPRECATION") SmsManager.getDefault()
                var ok = 0
                to.forEach { c ->
                    runCatching { sms.sendMultipartTextMessage(c.number, null, sms.divideMessage(msg), null, null) }
                        .onSuccess { ok++ }.onFailure { AppState.log("SMS to ${c.name} failed: ${it.message}", Decision.SOS) }
                }
                AppState.log("$what SMS sent to $ok of ${to.size} contact(s): $msg", Decision.SOS)
            }
        }
    }

    fun send(reason: String, followUp: Boolean = false) {
        val id = sosId   // the SOS this message belongs to, even if a new one starts during the location wait
        withLocation { loc ->
            val time = now()
            val msg = sosMessage(settings.userName, time, reason, loc, followUp)
            val fix = loc?.toFix()
            alertIo.execute {
                Cloud.flushUnlinks(context)   // someone unlinked while offline must not get this SOS
                appAlerts.send(if (followUp) AlertKind.UPDATE else AlertKind.START, id, smsReason(reason), time, fix, settings.testMode)
            }
            loc?.let { l -> AppState.live.value = AppState.live.value.copy(lastFix = "%.5f, %.5f (±%.0f m)".format(Locale.US, l.latitude, l.longitude, l.accuracy)) }
            sms(msg, if (followUp) "SOS update" else "SOS")
            if (!followUp) AppState.live.value = AppState.live.value.copy(lastSos = "$time · $reason")
        }
    }

    @SuppressLint("MissingPermission")
    private fun withLocation(done: (Location?) -> Unit) {
        val lm = context.getSystemService(LocationManager::class.java)
        val ok = context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
            context.checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!ok) return done(null)
        val last = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.FUSED_PROVIDER)
            .mapNotNull { p -> runCatching { lm.getLastKnownLocation(p) }.getOrNull() }.maxByOrNull { it.time }
        val provider = when {
            lm.isProviderEnabled(LocationManager.GPS_PROVIDER) -> LocationManager.GPS_PROVIDER
            lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
            else -> return done(last)
        }
        var answered = false
        val main = Handler(context.mainLooper)
        val fallback = Runnable { if (!answered) { answered = true; done(last) } }
        main.postDelayed(fallback, 8000)   // never wait more than 8 s for a fresh fix
        runCatching {
            lm.getCurrentLocation(provider, null, io) { loc -> main.post { if (!answered) { answered = true; done(loc ?: last) } } }
        }.onFailure { main.post(fallback) }
    }
}

/** Loud alarm sound (alarm stream, loops) while an SOS is active, if the user turned it on. */
class Siren(private val context: Context) {
    private var player: MediaPlayer? = null

    fun start() {
        if (player != null) return
        val uri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM) ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE) ?: return
        player = runCatching {
            MediaPlayer().apply {
                setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
                setDataSource(context, uri); isLooping = true; prepare(); start()
            }
        }.getOrNull()
    }

    fun stop() { player?.runCatching { stop(); release() }; player = null }
}
