package com.shealert.app

import android.content.Context
import android.os.Handler
import android.os.Looper
import kotlinx.coroutines.flow.update

/**
 * The SOS state, shared by the service (automatic alarms) and the screen (panic button):
 * send the SOS once, keep the siren and location updates going, and stop only when the user enters the PIN.
 */
object SosController {
    private val main = Handler(Looper.getMainLooper())
    private var siren: Siren? = null
    private var sender: SosSender? = null
    private var followUp: Runnable? = null

    fun trigger(context: Context, reason: String, panic: Boolean) {
        val app = context.applicationContext
        val settings = Settings(app)
        Store.load(app)
        val already = AppState.live.value.sosActive
        AppState.live.update { it.copy(pendingCheckUntil = null, checkReason = null, checkStrong = false, checkTotalMs = null, sosActive = true, sosReason = reason) }
        Store.updateStats { if (panic) it.copy(sosPanic = it.sosPanic + 1) else it.copy(sosAutomatic = it.sosAutomatic + 1) }
        AppState.log("SOS: $reason", Decision.SOS)
        val s = sender ?: SosSender(app, settings).also { sender = it }
        if (!already) s.newEpisode()
        s.send(reason)
        if (already) return
        if (settings.siren) siren = Siren(app).also { it.start() }
        val every = settings.followUpMin
        if (every > 0) {
            val r = object : Runnable {
                override fun run() {
                    if (!AppState.live.value.sosActive) return
                    s.send(reason, followUp = true)
                    main.postDelayed(this, every * 60_000L)
                }
            }
            followUp = r
            main.postDelayed(r, every * 60_000L)
        }
    }

    /** Returns false for a wrong PIN. */
    fun stop(context: Context, pin: String): Boolean {
        if (pin != Settings(context).pin) return false
        siren?.stop(); siren = null
        sender?.sendSafe()
        followUp?.let { main.removeCallbacks(it) }; followUp = null
        AppState.live.update { it.copy(sosActive = false, sosReason = null) }
        AppState.log("SOS stopped by the user (PIN)")
        return true
    }
}
