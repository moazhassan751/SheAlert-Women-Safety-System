package com.shealert.app

import android.content.Context
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

private fun Context.mapAsset(name: String): MappedByteBuffer {
    val fd = assets.openFd(name)
    FileInputStream(fd.fileDescriptor).use { s ->
        return s.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }
}

/**
 * The experiment-5 judge in one TFLite file (shealert_audio_pipeline/android_export/export_phone_judge.py):
 * raw 3 s window (48,000 samples) -> peak normalisation -> YAMNet + short-window Whisper-tiny -> Ridge + MLP.
 * Output: [Distress, Aggression, Normal].
 */
class AudioJudge(context: Context, asset: String = "shealert_judge_fp16.tflite") {
    private val interpreter = Interpreter(context.mapAsset(asset), Interpreter.Options().setNumThreads(4))
    var lastMs = 0.0
        private set

    fun classify(window: FloatArray): FloatArray {
        require(window.size == 48_000)
        val o = FloatArray(3)
        val t = SystemClock.elapsedRealtimeNanos()
        interpreter.run(window, o)
        lastMs = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
        return o
    }

    fun close() = interpreter.close()
}

/**
 * Scream check (27 Dec 2026, shealert_audio_pipeline/android_export/export_phone_scream.py): YAMNet with Google's own
 * AudioSet labels, no training by us. Raw 3 s window -> peak normalisation -> highest score over YAMNet's 0.96 s frames.
 * Output [8]: Screaming, Shout, Yell, Children shouting, Crying, Wail, Laughter, Speech. The rule reads index 0.
 * FP32 file: the FP16 copy failed the parity check (one window of 122 changed its loudest class).
 */
class ScreamCheck(context: Context, asset: String = "shealert_scream_fp32.tflite") {
    private val interpreter = Interpreter(context.mapAsset(asset), Interpreter.Options().setNumThreads(2))
    var lastMs = 0.0
        private set

    fun score(window: FloatArray): FloatArray {
        require(window.size == 48_000)
        val o = FloatArray(8)
        val t = SystemClock.elapsedRealtimeNanos()
        interpreter.run(window, o)
        lastMs = (SystemClock.elapsedRealtimeNanos() - t) / 1e6
        return o
    }

    fun close() = interpreter.close()
}
