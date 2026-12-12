package com.shealert.app

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import kotlinx.coroutines.flow.update

/**
 * Foreground service: microphone + motion sensors -> policy -> CHECK (ask the user, PIN countdown) or SOS.
 * Runs while the screen is off. Everything is processed on the phone; nothing is uploaded.
 */
class MonitorService : Service() {
    companion object {
        const val CH_RUN = "shealert_running"
        const val CH_ALERT = "shealert_alert"
        const val ACTION_STOP = "com.shealert.app.STOP"
        const val ACTION_PANIC = "com.shealert.app.PANIC"

        /** Called by the screen: the user answered the check with the right PIN. */
        fun cancelCheck() {
            AppState.live.update { it.copy(pendingCheckUntil = null, checkReason = null) }
            AppState.log("Check cancelled by the user (PIN)")
        }
    }

    private lateinit var settings: Settings
    private lateinit var policy: Policy
    private lateinit var sos: SosSender
    private var audio: AudioEngine? = null
    private var motion: MotionEngine? = null
    private var judge: AudioJudge? = null
    private var motionModel: MotionForest? = null
    private var wake: PowerManager.WakeLock? = null
    private val main = Handler(Looper.getMainLooper())
    private val lock = Any()

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> { stopSelf(); return START_NOT_STICKY }
            ACTION_PANIC -> { if (::sos.isInitialized) triggerSos("panic button") else SosSender(this, Settings(this)).send("panic button"); return START_STICKY }
        }
        if (AppState.live.value.running) return START_STICKY
        settings = Settings(this)
        policy = Config.policy(settings.mode, settings.sensitivity)
        sos = SosSender(this, settings)
        channels()
        val type = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or
            (if (hasLocation()) ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION else 0)
        startForeground(1, runningNotification(), type)
        wake = (getSystemService(POWER_SERVICE) as PowerManager).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "shealert:monitor").apply { acquire() }

        AppState.live.update { LiveState(running = true, log = it.log) }
        AppState.log("Protection started · ${policy.name} · ${settings.sensitivity} · ${if (settings.testMode) "TEST MODE" else "LIVE"}")
        if (settings.mode != Mode.MOTION) {
            judge = AudioJudge(this)
            audio = AudioEngine(judge!!) { t, p, voice -> onAudio(t, p, voice) }.also { it.start() }
        }
        if (settings.mode != Mode.AUDIO) {
            motionModel = MotionForest(assets.open("motion_rf_v2.bin"))
            motion = MotionEngine(this, motionModel!!) { t, p, _ -> onMotion(t, p) }.also { it.start() }
        }
        tick()
        return START_STICKY
    }

    private fun onAudio(t: Double, p: Double?, voice: Boolean) {
        AppState.live.update {
            if (voice) it.copy(voice = true, pDistress = p, judgeMs = judge?.lastMs, judgeCalls = it.judgeCalls + 1)
            else it.copy(voice = false)
        }
        val d = synchronized(lock) { policy.onAudio(t, p) }
        handle(d, "audio: distress sound (p = %.2f)".format(p ?: 0.0))
    }

    private fun onMotion(t: Double, p: Double) {
        AppState.live.update { it.copy(pThreatMotion = p) }
        val d = synchronized(lock) { policy.onMotion(t, p) }
        handle(d, "motion: struggle/fall pattern (p = %.2f)".format(p))
    }

    private fun handle(d: Decision, why: String) {
        when (d) {
            Decision.NONE -> {}
            Decision.SOS -> main.post { triggerSos(if (settings.mode == Mode.FUSED) "fused alarm, $why" else why) }
            Decision.CHECK -> main.post {
                if (AppState.live.value.pendingCheckUntil == null) {
                    val until = SystemClock.elapsedRealtime() + settings.countdownS * 1000L
                    AppState.live.update { it.copy(pendingCheckUntil = until, checkReason = why) }
                    AppState.log("Are you safe? check started: $why", Decision.CHECK)
                    alertUser("Are you safe?", "Enter your PIN within ${settings.countdownS} s or an SOS is sent.")
                }
            }
        }
    }

    private fun triggerSos(reason: String) {
        AppState.live.update { it.copy(pendingCheckUntil = null, checkReason = null) }
        AppState.log("SOS: $reason", Decision.SOS)
        alertUser("SOS triggered", reason)
        sos.send(reason)
    }

    /** Unanswered check -> SOS. */
    private fun tick() {
        main.postDelayed({
            val until = AppState.live.value.pendingCheckUntil
            if (until != null && SystemClock.elapsedRealtime() >= until) triggerSos("no answer to the safety check (${AppState.live.value.checkReason})")
            if (AppState.live.value.running) tick()
        }, 250)
    }

    private fun alertUser(title: String, text: String) {
        (getSystemService(VIBRATOR_SERVICE) as Vibrator).vibrate(VibrationEffect.createWaveform(longArrayOf(0, 400, 200, 400), -1))
        val open = PendingIntent.getActivity(this, 2, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, CH_ALERT).setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle(title).setContentText(text).setCategory(Notification.CATEGORY_ALARM)
            .setFullScreenIntent(open, true).setContentIntent(open).setAutoCancel(true).build()
        getSystemService(NotificationManager::class.java).notify(2, n)
    }

    private fun hasLocation() = checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
        checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED

    private fun channels() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH_RUN, "Protection running", NotificationManager.IMPORTANCE_LOW))
        nm.createNotificationChannel(NotificationChannel(CH_ALERT, "Safety alerts", NotificationManager.IMPORTANCE_HIGH))
    }

    private fun runningNotification(): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val stop = PendingIntent.getService(this, 1, Intent(this, MonitorService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CH_RUN).setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("SheAlert is protecting you").setContentText("Listening for distress and watching motion, on the phone only")
            .setContentIntent(open).setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build()).build()
    }

    override fun onDestroy() {
        audio?.stop(); motion?.stop()
        main.removeCallbacksAndMessages(null)
        main.postDelayed({ judge?.close() }, 1500)
        wake?.let { if (it.isHeld) it.release() }
        AppState.live.update { it.copy(running = false, pendingCheckUntil = null) }
        AppState.log("Protection stopped")
        super.onDestroy()
    }
}

fun Context.startProtection() = startForegroundService(Intent(this, MonitorService::class.java))
fun Context.stopProtection() = startService(Intent(this, MonitorService::class.java).setAction(MonitorService.ACTION_STOP))
