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
