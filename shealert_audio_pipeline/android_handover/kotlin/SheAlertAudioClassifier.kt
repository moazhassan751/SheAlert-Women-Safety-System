package com.shealert.ai

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * SheAlert Unified End-to-End Audio Safety Classifier (LM-5, FR-4.5).
 *
 * Direct Raw-Waveform Input:
 * - Input: [48000] float32 tensor (3.0 seconds of audio at 16,000 Hz, peak-normalized per window).
 * - Output: [3] float32 tensor ([p_distress, p_aggression, p_normal]); read via a flat buffer.
 *
 * Executes YAMNet backbone + Dual Pooling + Safety Head in a single native call with XNNPACK.
 */
class SheAlertAudioClassifier(context: Context, modelFileName: String = "shealert_verified_ridge_fp16.tflite") {

    private val interpreter: Interpreter

    companion object {
        const val SAMPLE_RATE = 16000
        const val DURATION_SECONDS = 3.0f
        const val SAMPLES_PER_WINDOW = 48000 // 16,000 * 3.0
        const val NUM_CLASSES = 3

        const val IDX_DISTRESS = 0
        const val IDX_AGGRESSION = 1
        const val IDX_NORMAL = 2

        // Configurable Operational Gating Thresholds (FR-5.3)
        const val THRESHOLD_EMERGENCY_TRANSIT = 0.20f // Sensitivity >87%
        const val THRESHOLD_STANDARD_COMMUTE = 0.25f  // Sensitivity >83%
        const val THRESHOLD_BALANCED = 0.35f          // Specificity >80%
        const val THRESHOLD_HIGH_SPECIFICITY = 0.45f  // False alarms <16%
    }

    data class AudioInferenceResult(
        val distressProb: Float,
        val aggressionProb: Float,
        val normalProb: Float,
        val audioThreatScore: Float, // a = distressProb + aggressionProb
        val predictedClass: String,
        val isEmergencyThreat: Boolean
    )

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(2)
            setUseXNNPACK(true)
        }
        val modelBuffer = loadModelFile(context, modelFileName)
        interpreter = Interpreter(modelBuffer, options)
    }

    private fun loadModelFile(context: Context, filename: String): ByteBuffer {
        val fileDescriptor = context.assets.openFd(filename)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    /**
     * Executes neural inference on 48,000 float32 PCM samples.
     * Peak normalizes the audio if max amplitude exceeds 1e-6f.
     */
    fun classifyWindow(samples: FloatArray, operatingThreshold: Float = THRESHOLD_STANDARD_COMMUTE): AudioInferenceResult {
        require(samples.size == SAMPLES_PER_WINDOW) {
            "Audio classifier requires exactly $SAMPLES_PER_WINDOW samples (received ${samples.size})"
        }

        // Peak normalization matching training pipeline
        var maxAmp = 0f
        for (s in samples) {
            val abs = Math.abs(s)
            if (abs > maxAmp) maxAmp = abs
        }

        val normalized = FloatArray(SAMPLES_PER_WINDOW)
        val normFactor = if (maxAmp > 1e-6f) 1.0f / maxAmp else 1.0f
        for (i in samples.indices) {
            normalized[i] = samples[i] * normFactor
        }

        // Prepare TFLite Direct ByteBuffer (48,000 * 4 bytes = 192 KB)
        val inputBuffer = ByteBuffer.allocateDirect(SAMPLES_PER_WINDOW * 4).apply {
            order(ByteOrder.nativeOrder())
            rewind()
            asFloatBuffer().put(normalized)
        }

        // The exported model's output tensor is shape [3] (export_end_to_end_tflite.py returns probs[0];
        // verified on shealert_verified_ridge_fp16.tflite: input [48000], output [3]). A Kotlin
        // Array(1){FloatArray(3)} ([1,3]) does not match and makes Interpreter.run throw. Read the
        // output through a flat direct buffer sized from the tensor itself so [3] and [1,3] both work.
        val outputTensor = interpreter.getOutputTensor(0)
        require(outputTensor.numElements() == NUM_CLASSES) {
            "Model output must hold $NUM_CLASSES values (shape ${outputTensor.shape().contentToString()})"
        }
        val outputBuffer = ByteBuffer.allocateDirect(NUM_CLASSES * 4).order(ByteOrder.nativeOrder())
        interpreter.run(inputBuffer, outputBuffer)
        outputBuffer.rewind()
        val probs = FloatArray(NUM_CLASSES)
        outputBuffer.asFloatBuffer().get(probs)

        val distress = probs[IDX_DISTRESS]
        val aggression = probs[IDX_AGGRESSION]
        val normal = probs[IDX_NORMAL]

        val audioThreat = distress + aggression
        val isThreat = distress >= operatingThreshold || audioThreat >= 0.50f

        val predClass = when {
            distress >= aggression && distress >= normal -> "Distress"
            aggression >= normal -> "Aggression"
            else -> "Normal"
        }

        return AudioInferenceResult(
            distressProb = distress,
            aggressionProb = aggression,
            normalProb = normal,
            audioThreatScore = audioThreat,
            predictedClass = predClass,
            isEmergencyThreat = isThreat
        )
    }

    fun close() {
        interpreter.close()
    }
}
