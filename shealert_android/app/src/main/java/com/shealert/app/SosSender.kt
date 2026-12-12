package com.shealert.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.os.Build
import android.telephony.SmsManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Sends the SOS: an SMS with the time, the reason and a map link to every emergency contact.
 * In TEST MODE (the default) nothing is sent: the message is shown in the app log instead.
 */
class SosSender(private val context: Context, private val settings: Settings) {
    private val io = Executors.newSingleThreadExecutor()

    fun send(reason: String) {
        withLocation { loc ->
            val time = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
            val where = loc?.let { "https://maps.google.com/?q=%.6f,%.6f".format(Locale.US, it.latitude, it.longitude) } ?: "location unavailable"
            val msg = "SheAlert SOS at $time: $reason. Location: $where"
            val to = settings.contactList()
            if (settings.testMode || to.isEmpty()) {
                AppState.log("TEST MODE, not sent${if (to.isEmpty()) " (no contacts)" else " to ${to.size} contact(s)"}: $msg", Decision.SOS)
            } else if (context.checkSelfPermission(Manifest.permission.SEND_SMS) != PackageManager.PERMISSION_GRANTED) {
                AppState.log("SMS permission missing: SOS NOT sent", Decision.SOS)
            } else {
                val sms = if (Build.VERSION.SDK_INT >= 31) context.getSystemService(SmsManager::class.java) else @Suppress("DEPRECATION") SmsManager.getDefault()
                to.forEach { n -> runCatching { sms.sendTextMessage(n, null, msg, null, null) }.onFailure { AppState.log("SMS to $n failed: ${it.message}", Decision.SOS) } }
                AppState.log("SOS sent to ${to.size} contact(s): $msg", Decision.SOS)
            }
            AppState.live.value = AppState.live.value.copy(lastSos = "$time · $reason")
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
        val provider = if (lm.isProviderEnabled(LocationManager.GPS_PROVIDER)) LocationManager.GPS_PROVIDER else LocationManager.NETWORK_PROVIDER
        var answered = false
        val fallback = Runnable { if (!answered) { answered = true; done(last) } }
        android.os.Handler(context.mainLooper).postDelayed(fallback, 6000)   // never wait more than 6 s for a fix
        runCatching {
            lm.getCurrentLocation(provider, null, io) { loc -> if (!answered) { answered = true; done(loc ?: last) } }
        }.onFailure { fallback.run() }
    }
}
