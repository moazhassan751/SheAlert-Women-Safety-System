package com.shealert.app

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import kotlinx.coroutines.flow.update
import java.util.Locale

/**
 * Foreground service: microphone + motion sensors -> policy -> CHECK (ask the user, PIN countdown) or SOS.
 * Runs while the screen is off. Everything is processed on the phone; nothing is uploaded.
 * Also: safe zones (motion-only checks are skipped inside one), protection statistics, and the demo simulator.
 */
class MonitorService : Service() {
    companion object {
        const val CH_RUN = "shealert_running"
        const val CH_ALERT = "shealert_alert"
        const val ALERT_ID = 2
        const val ACTION_STOP = "com.shealert.app.STOP"
        const val ACTION_SIMULATE = "com.shealert.app.SIMULATE"
        const val EXTRA_KIND = "kind"

        /** Called by the screen: the user answered the check with the right PIN (a false alarm). */
        fun cancelCheck() {
            AppState.live.update { it.copy(pendingCheckUntil = null, checkReason = null, checkStrong = false, checkTotalMs = null) }
            Store.updateStats { it.copy(checksCancelled = it.checksCancelled + 1) }
            AppState.log("\"I'm safe\": check cancelled with the PIN (counted as a false alarm)")
        }
    }

    private enum class Source { AUDIO, MOTION }

    private lateinit var settings: Settings
    private lateinit var policy: Policy
    private var audio: AudioEngine? = null
    private var motion: MotionEngine? = null
    private var judge: AudioJudge? = null
    @Volatile private var diary: ScoreDiary? = null
    private val power by lazy { getSystemService(PowerManager::class.java) }
    private var pocket: PocketSensor? = null
    private var checkAlarm: CheckAlarm? = null
    @Volatile private var lastBusyMs = Long.MIN_VALUE / 2   // last time a check or an SOS was active ([CheckAlarmPlan.judgeSound])
    private var alertPosted = false                          // an alert notification is in the tray ([CheckAlarmPlan.clearAlert])
    private var wake: PowerManager.WakeLock? = null
    private var locationListener: LocationListener? = null
    private val main = Handler(Looper.getMainLooper())
    private val lock = Any()
    @Volatile private var simulatingUntil = 0.0
    @Volatile private var screamCheck: ScreamCheck? = null
    private val screamRule = ScreamRule(Config.SCREAM_POINT, Config.SCREAM_REFRACTORY_S)
    private var screamMsSum = 0.0
    private var screamCalls = 0
    private var lastTick = 0L
    private var lastLoc: Location? = null
    private var zonesSeen: List<SafeZone>? = null
    private var started = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> { stopSelf(); return START_NOT_STICKY }
            ACTION_SIMULATE -> {
                // "shout@10": the same demo 10 s later, so the phone can be locked and put away first (the pocket case)
                val k = intent.getStringExtra(EXTRA_KIND) ?: ""
                val delayS = k.substringAfter('@', "").toIntOrNull()
                if (started && delayS != null) {
                    AppState.log("DEMO: \"${k.substringBefore('@')}\" in $delayS s: lock the phone now")
                    main.postDelayed({ if (started) simulate(k.substringBefore('@')) }, delayS * 1000L)
                } else if (started) simulate(k)
                return START_STICKY
            }
        }
        if (started) return START_STICKY
        started = true
        Store.load(this)
        settings = Settings(this)
        policy = Config.policy(settings.mode, settings.sensitivity)
        if (settings.scoreDiary) diary = ScoreDiary(this)
        if (settings.mode != Mode.AUDIO) pocket = PocketSensor(this).also { it.start() }
        checkAlarm = CheckAlarm(this)
        channels()
        val type = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or (if (hasLocation()) ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION else 0)
        startForeground(1, runningNotification(), type)
        wake = (getSystemService(POWER_SERVICE) as PowerManager).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "shealert:monitor").apply { acquire() }

        AppState.live.update { LiveState(running = true, log = it.log, sosActive = it.sosActive, sosReason = it.sosReason, lastSos = it.lastSos) }
        AppState.log("Protection started · ${policy.name} · ${settings.sensitivity} · ${if (settings.testMode) "TEST MODE" else "LIVE"}")
        Thread {
            runCatching {
                if (settings.mode != Mode.MOTION) {
                    judge = AudioJudge(this)
                    // the scream check is an extra: if it cannot load, the judge still runs
                    screamCheck = runCatching { ScreamCheck(this) }.onFailure { AppState.log("Scream check not loaded: ${it.message}") }.getOrNull()
                    audio = AudioEngine(judge!!, screamCheck) { t, pRaw, p, voice, ps -> onAudio(t, pRaw, p, voice, ps) }.also { it.start() }
                }
                if (settings.mode != Mode.AUDIO) {
                    val forest = MotionForest(assets.open("motion_rf_v2.bin"))
                    motion = MotionEngine(this, forest) { t, p, _ -> onMotion(t, p) }.also { it.start() }
                }
                AppState.log("Models loaded: ${listOfNotNull(judge?.let { "audio judge" }, screamCheck?.let { "scream check (${if (settings.screamRings) "asks" else "record only"})" }, motion?.let { "motion forest" }).joinToString(" + ")}")
            }.onFailure { AppState.log("Could not start the detectors: ${it.message}", Decision.SOS) }
        }.start()
        watchLocation()
        lastTick = SystemClock.elapsedRealtime()
        tick()
        return START_STICKY
    }

    // ---------------------------------------------------------------- inputs
    /** [pRaw] = the judge's score for this window, [p] = the smoothed score the rules use. */
    private fun onAudio(t: Double, pRaw: Double?, p: Double?, voice: Boolean, pScream: Double? = null) {
        AppState.live.update {
            if (voice) it.copy(voice = true, pDistress = p, judgeMs = judge?.lastMs, judgeCalls = it.judgeCalls + 1) else it.copy(voice = false)
        }
        if (voice) judge?.lastMs?.let { ms -> Store.updateStatsLight(ms) }
        if (pScream != null) screamCheck?.lastMs?.let { ms ->
            screamMsSum += ms; screamCalls++
            if (screamCalls == 20) AppState.log("Scream check speed: %.0f ms per window (first 20)".format(Locale.US, screamMsSum / 20))
        }
        if (t < simulatingUntil) { diary?.audio(t, voice, pRaw, p, "PAUSED", pScream); return }
        val d = decideAudio(t, p, "audio: distress sound (p = %.2f)".format(Locale.US, p ?: 0.0))
        val screamed = screamRule.push(t, pScream)
        if (screamed) onScream(pScream ?: 0.0)
        diary?.audio(t, voice, pRaw, p, d.name, pScream, screamed)
    }

    /** Scream check: record only (Activity + diary) unless Settings.screamRings, then a normal 30 s check. */
    private fun onScream(p: Double) {
        val why = "audio: scream (YAMNet p = %.2f)".format(Locale.US, p)
        if (settings.screamRings) { handle(Decision.CHECK, why, Source.AUDIO); return }
        main.post {
            val s = AppState.live.value
            // our own alarm ringing is not a scream
            if (!CheckAlarmPlan.judgeSound(s.pendingCheckUntil != null || s.sosActive, SystemClock.elapsedRealtime(), lastBusyMs)) return@post
            AppState.log("Scream heard (record only, no alarm): $why")
        }
    }

    private fun onMotion(t: Double, p: Double) {
        val screenOn = power.isInteractive
        val near = pocket?.near
        // in a hand (screen on, or proximity uncovered): motion not trusted ([MotionGate])
        AppState.live.update { it.copy(pThreatMotion = p, motionInHand = !MotionGate.putAway(screenOn, near)) }
        if (t < simulatingUntil) { diary?.motion(t, p, near, "PAUSED"); return }
        val d = decideMotion(t, MotionGate.forRules(p, screenOn, near), "motion: struggle or fall pattern (p = %.2f)".format(Locale.US, p))
        diary?.motion(t, p, near, d.name)
    }

    private fun decideAudio(t: Double, p: Double?, why: String): Decision =
        synchronized(lock) { policy.onAudio(t, p) }.also { handle(it, why, Source.AUDIO) }
    private fun decideMotion(t: Double, p: Double, why: String): Decision =
        synchronized(lock) { policy.onMotion(t, p) }.also { handle(it, why, Source.MOTION) }

    /** Confirm-first ([ConfirmFirst]): an automatic alarm always asks "Are you safe?" before any SOS. */
    private fun handle(d: Decision, why: String, src: Source) {
        if (d == Decision.NONE) return
        main.post {
            val s = AppState.live.value
            val now = SystemClock.elapsedRealtime()
            // while a check or SOS rings (and shortly after), the microphone hears our own alarm: not a new distress sound
            if (src == Source.AUDIO && !CheckAlarmPlan.judgeSound(s.pendingCheckUntil != null || s.sosActive, now, lastBusyMs)) return@post
            val reason = if (d == Decision.SOS && settings.mode == Mode.FUSED) "fused alarm, $why" else why
            val pending = s.pendingCheckUntil?.let { PendingCheck(it, s.checkTotalMs ?: 0L, s.checkStrong, s.checkReason ?: "") }
            when (val step = ConfirmFirst.step(d, src == Source.MOTION, reason, s.safeZone != null, s.sosActive, pending, now, settings.countdownS)) {
                Step.Ignore -> {}
                Step.SkipSafeZone -> AppState.log("Motion check skipped: inside safe zone \"${s.safeZone}\" ($why)")
                is Step.Start -> {
                    val c = step.check
                    AppState.live.update { it.copy(pendingCheckUntil = c.untilMs, checkReason = c.reason, checkStrong = c.strong, checkTotalMs = c.totalMs) }
                    Store.updateStats { it.copy(checks = it.checks + 1) }
                    val secs = c.totalMs / 1000
                    AppState.log("Are you safe? check started${if (c.strong) " (strong sign, $secs s)" else ""}: ${c.reason}", Decision.CHECK)
                    lastBusyMs = now
                    checkAlarm?.start()   // rings and vibrates until the PIN, the SOS, or protection stops ([CheckAlarm])
                    alertUser("Are you safe?", "Enter your PIN within $secs s or an SOS is sent.", vibrate = false)
                }
                is Step.Upgrade -> {
                    val c = step.check
                    AppState.live.update { it.copy(pendingCheckUntil = c.untilMs, checkReason = c.reason, checkStrong = true, checkTotalMs = c.totalMs) }
                    AppState.log("Are you safe? check shortened to ${(c.untilMs - now + 999) / 1000} s (strong sign): ${c.reason}", Decision.CHECK)
                    checkAlarm?.start()
                    alertUser("Are you safe?", "Strong alarm: enter your PIN now or an SOS is sent.", vibrate = false)
                }
            }
        }
    }

    private fun sos(reason: String) {
        checkAlarm?.stop()   // the check is over; the SOS siren (if turned on) takes over
        alertUser("SOS sent", reason)
        SosController.trigger(this, reason, panic = false)
    }

    // ---------------------------------------------------------------- demo simulator (feeds the real policy)
    /** Synthetic windows through the same policy, so the demo works in any room. Real detections pause for 8 s. */
    private fun simulate(kind: String) {
        val t0 = clockS()
        simulatingUntil = t0 + 8.0
        AppState.log("DEMO: simulating \"$kind\" (real detections paused for 8 s)")
        fun audioAt(dt: Double, p: Double) = main.postDelayed({ decideAudio(clockS(), p, "audio: distress sound (p = %.2f, simulated)".format(Locale.US, p)) }, (dt * 1000).toLong())
        fun motionAt(dt: Double, p: Double) = main.postDelayed({ decideMotion(clockS(), p, "motion: struggle pattern (p = %.2f, simulated)".format(Locale.US, p)) }, (dt * 1000).toLong())
        val d = DemoScores
        when (kind) {
            "scream" -> repeat(d.WINDOWS) { audioAt(0.5 * it, d.SCREAM) }               // strict audio point
            "shout" -> repeat(d.WINDOWS) { audioAt(0.5 * it, d.SHOUT) }                 // medium point only
            "struggle" -> repeat(3) { motionAt(1.0 * it, d.STRUGGLE) }                  // motion point only
            "shout+struggle" -> { repeat(d.WINDOWS) { audioAt(0.5 * it, d.SHOUT) }; repeat(3) { motionAt(1.0 + it, d.STRUGGLE) } }
        }
    }

    // ---------------------------------------------------------------- location / safe zones
    @SuppressLint("MissingPermission")
    private fun watchLocation() {
        if (!hasLocation()) return
        val lm = getSystemService(LocationManager::class.java)
        val provider = listOf(LocationManager.NETWORK_PROVIDER, LocationManager.GPS_PROVIDER).firstOrNull { runCatching { lm.isProviderEnabled(it) }.getOrDefault(false) } ?: return
        val l = LocationListener { loc: Location ->
            lastLoc = loc; zonesSeen = Store.zones.value
            val z = insideZone(loc.latitude, loc.longitude, Store.zones.value)
            val before = AppState.live.value.safeZone
            AppState.live.update { it.copy(safeZone = z?.name, lastFix = "%.5f, %.5f (±%.0f m)".format(Locale.US, loc.latitude, loc.longitude, loc.accuracy)) }
            if (z?.name != before) AppState.log(if (z != null) "Entered safe zone \"${z.name}\": motion-only checks paused" else "Left safe zone \"$before\"")
        }
        locationListener = l
        runCatching { lm.requestLocationUpdates(provider, 60_000L, 25f, l, Looper.getMainLooper()) }
        runCatching { lm.getLastKnownLocation(provider)?.let { l.onLocationChanged(it) } }
    }

    // ---------------------------------------------------------------- timers, notifications
    private fun tick() {
        main.postDelayed({
            val now = SystemClock.elapsedRealtime()
            val dt = (now - lastTick) / 1000.0; lastTick = now
            Store.addProtected(dt)
            // a zone was added or removed: re-check the last fix now instead of waiting for the phone to move
            if (Store.zones.value !== zonesSeen) lastLoc?.let { loc -> locationListener?.onLocationChanged(loc) }
            val live = AppState.live.value
            if (live.pendingCheckUntil != null || live.sosActive) lastBusyMs = now
            // the check alarm follows the live state, so every way a check ends (PIN, SOS button, timeout) silences it
            val ring = CheckAlarmPlan.shouldRing(live.pendingCheckUntil != null, live.sosActive)
            checkAlarm?.let { if (ring && !it.ringing) it.start() else if (!ring && it.ringing) it.stop() }
            if (CheckAlarmPlan.clearAlert(alertPosted, live.pendingCheckUntil != null, live.sosActive)) cancelAlert()
            val until = live.pendingCheckUntil
            if (until != null && now >= until) sos("no answer to the safety check (${live.checkReason})")
            if (started) tick()
        }, 250)
    }

    /** Notification (full screen over the lock screen) when the app is not on screen; [vibrate] = one short buzz (the check alarm vibrates by itself). */
    private fun alertUser(title: String, text: String, vibrate: Boolean = true) {
        if (vibrate) {
            val vib = getSystemService(VIBRATOR_SERVICE) as Vibrator
            vib.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 400, 200, 400, 200, 400), -1))
        }
        if (AppState.uiVisible) return   // the app shows the alert itself
        val open = PendingIntent.getActivity(this, 2, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, CH_ALERT).setSmallIcon(R.drawable.ic_stat_shealert)
            .setContentTitle(title).setContentText(text).setCategory(Notification.CATEGORY_ALARM)
            .setFullScreenIntent(open, true).setContentIntent(open).setAutoCancel(true).build()
        val nm = getSystemService(NotificationManager::class.java)
        nm.cancel(ALERT_ID)   // always a NEW notification: Android opens the full-screen screen only for a new one, not an update
        nm.notify(ALERT_ID, n)
        alertPosted = true
    }

    private fun cancelAlert() {
        runCatching { getSystemService(NotificationManager::class.java).cancel(ALERT_ID) }
        alertPosted = false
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
        return Notification.Builder(this, CH_RUN).setSmallIcon(R.drawable.ic_stat_shealert)
            .setContentTitle("SheAlert is protecting you").setContentText("Listening for distress and watching motion, on the phone only")
            .setContentIntent(open).setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build()).build()
    }

    override fun onDestroy() {
        started = false
        checkAlarm?.stop(); checkAlarm = null
        if (!AppState.live.value.sosActive) cancelAlert()   // an active SOS keeps its notification
        audio?.stop(); motion?.stop()
        diary?.close(); diary = null
        pocket?.stop(); pocket = null
        locationListener?.let { l -> runCatching { getSystemService(LocationManager::class.java).removeUpdates(l) } }
        main.removeCallbacksAndMessages(null)
        val j = judge
        val sc = screamCheck
        Handler(Looper.getMainLooper()).postDelayed({ j?.close(); sc?.close() }, 1500)
        wake?.let { if (it.isHeld) it.release() }
        Store.flushStats()
        AppState.live.update { it.copy(running = false, pendingCheckUntil = null, checkReason = null, checkStrong = false, checkTotalMs = null, voice = false) }
        AppState.log("Protection stopped")
        super.onDestroy()
    }
}

fun Context.startProtection() = startForegroundService(Intent(this, MonitorService::class.java))
fun Context.stopProtection() = startService(Intent(this, MonitorService::class.java).setAction(MonitorService.ACTION_STOP))
fun Context.simulate(kind: String) = startService(Intent(this, MonitorService::class.java).setAction(MonitorService.ACTION_SIMULATE).putExtra(MonitorService.EXTRA_KIND, kind))
