package com.shealert.app

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import com.konovalov.vad.webrtc.VadWebRTC
import com.konovalov.vad.webrtc.config.FrameSize
import com.konovalov.vad.webrtc.config.Mode as VadMode
import com.konovalov.vad.webrtc.config.SampleRate
import java.util.concurrent.ArrayBlockingQueue
import kotlin.concurrent.thread
import kotlin.math.sqrt

/**
 * Microphone -> 3 s windows every 0.5 s -> Tier-1 voice check -> judge (only voice windows) -> smoothing (m = 3).
 * Same as the simulated streams (custom/hard_negatives.stream_features + stream_boost.smooth).
 * Battery: silence and non-voice windows stop at the voice check (no neural network runs).
 * If the judge falls behind, the oldest windows are dropped and counted (shown on screen).
 * Scream check (optional, 27 Dec): the same voice windows also go to [ScreamCheck]; pScream = YAMNet "Screaming".
 */
class AudioEngine(
    private val judge: AudioJudge,
    private val scream: ScreamCheck? = null,
    private val onWindow: (t: Double, pRaw: Double?, pSmoothed: Double?, voice: Boolean, pScream: Double?) -> Unit,
) {
    companion object {
        const val SR = 16_000
        const val WIN = 48_000
        const val HOP = 8_000
        // custom cascade Tier1VAD defaults
        const val VAD_FRAME = 480
        const val MIN_SPEECH_RATIO = 0.15
        const val MIN_RMS = 0.005
    }

    @Volatile private var running = false
    private val queue = ArrayBlockingQueue<Pair<Double, FloatArray?>>(8)   // in time order; null = not voice
    private val smoother = Smoother(3)

    @SuppressLint("MissingPermission")
    fun start() {
        if (running) return
        running = true
        val minBuf = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, SR, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, HOP * 4))
        val vad = VadWebRTC(sampleRate = SampleRate.SAMPLE_RATE_16K, frameSize = FrameSize.FRAME_SIZE_480,
            mode = VadMode.AGGRESSIVE, silenceDurationMs = 0, speechDurationMs = 0)
        thread(name = "shealert-mic") {
            val ring = ShortArray(WIN)
            val hop = ShortArray(HOP)
            var filled = 0
            rec.startRecording()
            try {
                while (running) {
                    var got = 0
                    while (got < HOP && running) {
                        val n = rec.read(hop, got, HOP - got)
                        if (n <= 0) break
                        got += n
                    }
                    if (got < HOP) continue
                    System.arraycopy(ring, HOP, ring, 0, WIN - HOP)
                    System.arraycopy(hop, 0, ring, WIN - HOP, HOP)
                    filled = minOf(WIN, filled + HOP)
                    if (filled < WIN) continue
                    val t = clockS()
                    val w = if (tier1(ring, vad)) FloatArray(WIN) { ring[it] / 32768f } else null
                    if (!queue.offer(t to w)) {
                        queue.poll(); queue.offer(t to w)
                        AppState.live.value = AppState.live.value.let { it.copy(windowsDropped = it.windowsDropped + 1) }
                    }
                }
            } finally {
                rec.stop(); rec.release(); vad.close()
            }
        }
        thread(name = "shealert-judge") {
            while (running) {
                val (t, w) = queue.poll(500, java.util.concurrent.TimeUnit.MILLISECONDS) ?: continue
                val p = w?.let { judge.classify(it)[0].toDouble() }
                val ps = w?.let { win -> scream?.let { runCatching { it.score(win)[0].toDouble() }.getOrNull() } }
                onWindow(t, p, smoother.push(p), w != null, ps)
            }
        }
    }

    /** Tier1VAD: RMS >= 0.005 and at least 15 % of the 30 ms frames voiced (WebRTC, aggressiveness 2). */
    private fun tier1(x: ShortArray, vad: VadWebRTC): Boolean {
        var e = 0.0
        for (s in x) { val f = s / 32768.0; e += f * f }
        if (sqrt(e / x.size) < MIN_RMS) return false
        val frames = x.size / VAD_FRAME
        var voiced = 0
        val f = ShortArray(VAD_FRAME)
        for (i in 0 until frames) {
            System.arraycopy(x, i * VAD_FRAME, f, 0, VAD_FRAME)
            if (vad.isSpeech(f)) voiced++
        }
        return voiced.toDouble() / frames >= MIN_SPEECH_RATIO
    }

    fun stop() { running = false; queue.clear() }
}
