package com.shealert.app

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.MediaPlayer
import android.media.RingtoneManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * The "Are you safe?" alarm (22 Dec 2026). Rings and vibrates for the whole countdown of an automatic check, like an
 * alarm clock, so the user notices it with the phone in a pocket or bag ([CheckAlarmPlan]).
 *  - Sound: the phone's alarm sound on the ALARM stream (plays when the ringer is on silent or vibrate), looping.
 *    The alarm volume is raised to the maximum for the check and put back afterwards; the sound starts at half volume
 *    and reaches full volume within 3 s. No alarm sound on the phone -> a looping emergency tone instead.
 *  - Vibration: 0.8 s on, 0.4 s off, repeating, with alarm priority.
 * Started and stopped by [MonitorService] from the live state; [stop] is safe to call at any time.
 */
class CheckAlarm(private val context: Context) {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val vibrator: Vibrator? =
        if (Build.VERSION.SDK_INT >= 31) context.getSystemService(VibratorManager::class.java)?.defaultVibrator
        else @Suppress("DEPRECATION") context.getSystemService(Vibrator::class.java)
    private val main = Handler(Looper.getMainLooper())
    private var player: MediaPlayer? = null
    private var tone: ToneGenerator? = null
    private var vibrating = false
    private var savedVolume: Int? = null

    val ringing: Boolean get() = player != null || tone != null || vibrating

    fun start() {
        if (ringing) return
        raiseVolume()
        player = startPlayer()
        if (player == null) tone = runCatching { ToneGenerator(AudioManager.STREAM_ALARM, ToneGenerator.MAX_VOLUME).apply { startTone(ToneGenerator.TONE_CDMA_EMERGENCY_RINGBACK) } }.getOrNull()
        vibrate()
        if (player == null && tone == null && !vibrating) AppState.log("The safety-check alarm could not start (no sound or vibration available)", Decision.SOS)
    }

    fun stop() {
        main.removeCallbacksAndMessages(null)
        player?.runCatching { stop(); release() }; player = null
        tone?.runCatching { stopTone(); release() }; tone = null
        if (vibrating) runCatching { vibrator?.cancel() }
        vibrating = false
        restoreVolume()
    }

    private fun startPlayer(): MediaPlayer? {
        val uri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM) ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE) ?: return null
        return runCatching {
            MediaPlayer().apply {
                setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
                setDataSource(context, uri); isLooping = true; prepare()
                setVolume(0.5f, 0.5f); start()
            }
        }.getOrNull()?.also { p ->
            for (i in 1..6) main.postDelayed({ runCatching { val v = 0.5f + i / 12f; p.setVolume(v, v) } }, i * 500L)   // full volume after 3 s
        }
    }

    private fun vibrate() {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        val effect = VibrationEffect.createWaveform(longArrayOf(0, 800, 400), 0)   // repeat from index 0 until cancel()
        vibrating = runCatching {
            if (Build.VERSION.SDK_INT >= 33) v.vibrate(effect, VibrationAttributes.createForUsage(VibrationAttributes.USAGE_ALARM))
            else @Suppress("DEPRECATION") v.vibrate(effect, AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).build())
        }.isSuccess
    }

    private fun raiseVolume() {
        if (savedVolume != null) return
        runCatching {
            val before = audio.getStreamVolume(AudioManager.STREAM_ALARM)
            audio.setStreamVolume(AudioManager.STREAM_ALARM, audio.getStreamMaxVolume(AudioManager.STREAM_ALARM), 0)
            savedVolume = before
        }
    }

    private fun restoreVolume() {
        val v = savedVolume ?: return
        savedVolume = null
        runCatching { audio.setStreamVolume(AudioManager.STREAM_ALARM, v, 0) }
    }
}
