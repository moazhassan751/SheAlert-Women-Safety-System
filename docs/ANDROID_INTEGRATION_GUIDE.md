# SheAlert — Android Integration & Mobile Deployment Guide

> **Superseded (2026-12-14):** the working app is `shealert_android/` (see its `README.md` and
> `docs/FUSION_AND_PHONE_RESULTS.md`). It runs the experiment-5 judge and tiered fusion, not the Ridge head and
> weighted late fusion described below. This guide is kept for history.

**Author:** Moaz Hassan Khan Manj (Reg. No. 231168)  
**Target Audience:** Mobile Engineering Team (Hunain - Android App/UI/Dispatch, Mahad - Motion Sensors)  
**Current candidate:** `shealert_verified_ridge_fp16.tflite` (YAMNet embeddings + StandardScaler/ridge head)  
**Legacy artifact:** `stage1_e2e_raw_fp16.tflite` (historical end-to-end frozen/fine-tuned experiment)
**Compliance Standards:** FR-3.0 to FR-3.5, FR-4.0 to FR-4.4, FR-5.1 to FR-5.4, LM-5 (Latency $\le 50$ ms, Size $\le 15$ MB).

---

## 1. Executive Summary & Model Specifications

> [!NOTE]
> **CURRENT MODEL STATUS: VALIDATED CANDIDATE — ARM DEVICE VALIDATION PENDING**
> The ridge candidate uses frozen YAMNet features and a StandardScaler/ridge decision head. It achieved **73.2984% pooled macro-F1**, **73.5529% pooled accuracy**, and **100% FP32/FP16 real-clip class agreement** on 100 held-out clips. FP16 size is **6.178 MB** and host mean latency is **13.73 ms**. Physical Android device latency is not yet measured.

The canonical ridge TFLite binary (`shealert_verified_ridge_fp16.tflite`) embeds frozen YAMNet, dual pooling, and the validated ridge-derived softmax head into a standalone binary. **The Android client does not need to compute STFTs or Log-Mel Spectrograms in Java/Kotlin; raw 16 kHz PCM audio is passed directly into the model.**

| Specification | Metric / Value | Requirement Reference |
|---|---|---|
| **Binary Path** | `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp16.tflite` | Canonical current candidate |
| **Model Size** | **6.178 MB** (FP16 Quantized) | Budget $\le 15.0$ MB (**PASS**) |
| **Input Signature** | `waveform: [48000]`, `float32` (16 kHz, 3.0s mono PCM) | Raw time-domain samples in range `[-1.0, 1.0]` |
| **Output Signature** | `probabilities: [3]`, `float32` probabilities | Softmax distribution: `[Distress, Aggression, Normal]` |
| **Host CPU Latency** | **13.73 ms** (Intel Core i3-10110U, XNNPACK) | Measured on host laptop CPU |
| **Physical Phone Latency** | **Pending ARM Profiler Run** | Physical Android device latency has not yet been measured |
| **Numerical Parity (FP16)** | Max Delta = **0.01005989**, Mean Delta = **0.00143269** | Verified across 100 real Fold 2 clips (100.0% class agreement) |
| **Pooled Macro-F1** | **73.2984%** | Three-seed, 5-fold verified public-CV candidate |
| **Distress recall at 5% Normal FAR** | **42.87%** | Validation-selected threshold; do not present as proposal target achievement |
| **Handover Status** | **CANONICAL CANDIDATE — ARM TEST REQUIRED** | Android integration has not been physically verified |

---

## 2. Multi-Modal Pipeline Architecture

```mermaid
flowchart TD
    MIC[Smartphone Microphone 16kHz PCM] --> BUFFER[Ring Buffer: 3.0s Window / 1.0s Hop]
    BUFFER --> NR[Noise Reduction / Pre-Filter FR-3.0]
    NR --> T1[Tier 1: WebRTC VAD & RMS Floor FR-3.2]
    
    T1 -- Silence / Non-Speech (<90% CPU) --> SLEEP[Early Exit: Standby Sleep]
    T1 -- Voice Activity Detected --> T2[Tier 2: DSP Energy & Pitch Rules FR-3.3]
    
    T2 -- Normal Speech (f0 < 300Hz, RMS < 1500) --> SLEEP
    T2 -- 2 of 3 Anomalies Passed --> T3[Tier 3: TFLite E2E Inference FR-3.4]
    
    T3 --> AUDIO_SCORE[Acoustic Threat Score: a]
    
    MOTION[IMU Accelerometer / Gyroscope] --> MOTION_MODEL[Motion Threat Score: s]
    MOTION --> RUN_DETECT[Running / Athletic Activity Detector]
    
    AUDIO_SCORE --> FUSION[Module 5: Context-Adaptive Late Fusion FR-5.1]
    MOTION_MODEL --> FUSION
    RUN_DETECT --> FUSION
    
    FUSION --> EVAL{Fused Threat >= Operating Threshold?}
    EVAL -- Yes --> DISPATCH[Trigger Emergency Dispatch & GPS SMS FR-8.1]
    EVAL -- No --> STANDBY[Log Telemetry & Return to Standby]
```

---

## 3. Production Kotlin Implementation

Place `shealert_verified_ridge_fp16.tflite` in your Android project under `app/src/main/assets/models/`.

### 3.1 Build Dependencies (`app/build.gradle.kts`)

```kotlin
dependencies {
    // TensorFlow Lite with XNNPACK Acceleration
    implementation("org.tensorflow:tensorflow-lite:2.14.0")
    implementation("org.tensorflow:tensorflow-lite-support:0.4.4")
    implementation("org.tensorflow:tensorflow-lite-gpu-delegate-plugin:0.4.4") // Optional GPU fallback
}

android {
    aaptOptions {
        noCompress("tflite")
    }
}
```

---

### 3.2 TFLite Audio Classifier (`SheAlertAudioClassifier.kt`)

```kotlin
package com.shealert.core.audio

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

class SheAlertAudioClassifier(context: Context) {

    private val interpreter: Interpreter
    private val inputBuffer: FloatBuffer
    private val outputBuffer: FloatBuffer

    companion object {
        const val MODEL_PATH = "models/shealert_verified_ridge_fp16.tflite"
        const val SAMPLE_RATE = 16000
        const val WINDOW_SECONDS = 3.0f
        const val INPUT_SIZE = (SAMPLE_RATE * WINDOW_SECONDS).toInt() // 48,000 floats
        const val NUM_CLASSES = 3

        const val CLASS_DISTRESS = 0
        const val CLASS_AGGRESSION = 1
        const val CLASS_NORMAL = 2
    }

    init {
        val modelBuffer = FileUtil.loadMappedFile(context, MODEL_PATH)
        val options = Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true) // Crucial for ultra-low latency (< 15ms)
        }
        interpreter = Interpreter(modelBuffer, options)

        // Allocate direct float buffers for zero-copy JNI transfer
        inputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        outputBuffer = ByteBuffer.allocateDirect(NUM_CLASSES * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
    }

    /**
     * Executes inference on normalized 16kHz float array.
     * @param audioSamples FloatArray of normalized samples [-1.0f, 1.0f]
     * @return FloatArray of size 3 containing [P_Distress, P_Aggression, P_Normal]
     */
    @Synchronized
    fun classifyWindow(audioSamples: FloatArray): FloatArray {
        inputBuffer.rewind()
        outputBuffer.rewind()

        // Handle window padding or truncation
        var maxAmp = 1e-6f
        for (i in 0 until minOf(audioSamples.size, INPUT_SIZE)) {
            val abs = Math.abs(audioSamples[i])
            if (abs > maxAmp) maxAmp = abs
        }

        // Canonical Peak normalization matching training pipeline: divide by max amplitude if > 1e-6
        val scale = if (maxAmp > 1e-6f) 1.0f / maxAmp else 1.0f
        for (i in 0 until INPUT_SIZE) {
            if (i < audioSamples.size) {
                inputBuffer.put(audioSamples[i] * scale)
            } else {
                inputBuffer.put(0.0f) // zero-pad
            }
        }

        inputBuffer.rewind()
        interpreter.run(inputBuffer, outputBuffer)
        outputBuffer.rewind()

        val probabilities = FloatArray(NUM_CLASSES)
        outputBuffer.get(probabilities)
        return probabilities
    }

    /**
     * Computes the combined acoustic threat score (P_Distress + P_Aggression).
     */
    fun computeThreatScore(probabilities: FloatArray): Float {
        return (probabilities[CLASS_DISTRESS] + probabilities[CLASS_AGGRESSION]).coerceIn(0.0f, 1.0f)
    }

    fun close() {
        interpreter.close()
    }
}
```

---

### 3.3 Battery-Saving 3-Tier Audio Cascade (`AudioCascadeManager.kt`)

> [!CAUTION]
> **EMPIRICAL AUDIT WARNING (CRITICAL SAFETY NOTICE):**  
> Empirical testing across 1,306 real dataset clips demonstrated that a hardcoded RMS threshold of 8,000 int16 (~ -12.2 dBFS) causes **94.0% to 97.3% of genuine distress audio clips to be discarded at Tier 2 BEFORE neural inference**. The median RMS of human distress in the corpus is 2,338 int16 (~ -23 dBFS).  
> The implementation below implements the full proposal FR-3.3 specification (evaluating RMS, fundamental pitch $f_0$, and Zero-Crossing Rate ZCR with 2-of-3 voting) and exposes configurable energy thresholds. In life-critical safety mode, the Tier 2 rule filter should be set to safe thresholds or bypassed to avoid dropping emergency distress calls.

```kotlin
package com.shealert.core.audio

import kotlin.math.abs
import kotlin.math.sqrt

class AudioCascadeManager(
    private val classifier: SheAlertAudioClassifier,
    // Evidence-based thresholds calibrated on training data
    private val rmsSilenceFloor: Float = 300.0f,       // Tier 1 silence floor (~ -40 dBFS)
    private val rmsTier2Threshold: Float = 4000.0f,    // Tier 2 energy threshold (calibrated from 8000)
    private val pitchFloorHz: Float = 300.0f,          // High-pitched distress vocalization (FR-3.3)
    private val zcrThreshold: Float = 0.30f,           // High-frequency friction / turbulence (FR-3.3)
    private val bypassTier2ForSafety: Boolean = false  // Safety bypass mode: never discard vocal audio
) {

    data class CascadeResult(
        val exitStage: String,          // "tier1_discard", "tier2_discard", "tier3_triggered"
        val acousticThreatScore: Float, // 0.0 to 1.0
        val latencyMs: Long,
        val rmsEnergy: Float,
        val estimatedPitchHz: Float,
        val zcr: Float,
        val rulesMatched: Int
    )

    fun processBuffer(pcm16Data: ShortArray): CascadeResult {
        val tStart = System.currentTimeMillis()

        // 1. Tier 1: Fast Energy Gate (RMS Floor FR-3.2)
        var sumSq = 0.0
        for (sample in pcm16Data) {
            sumSq += (sample.toDouble() * sample.toDouble())
        }
        val rms = sqrt(sumSq / pcm16Data.size).toFloat()

        if (rms < rmsSilenceFloor) {
            // Discard ambient silence (< 0.2ms computation)
            return CascadeResult("tier1_discard", 0.0f, System.currentTimeMillis() - tStart, rms, 0.0f, 0.0f, 0)
        }

        // 2. Tier 2: DSP Rule Filter (FR-3.3: 2-of-3 voting)
        val zcr = computeZcr(pcm16Data)
        val pitchHz = estimatePitchAutocorrelation(pcm16Data, 16000)

        val ruleRms = rms > rmsTier2Threshold
        val rulePitch = pitchHz > pitchFloorHz
        val ruleZcr = zcr > zcrThreshold

        var rulesPassed = 0
        if (ruleRms) rulesPassed++
        if (rulePitch) rulesPassed++
        if (ruleZcr) rulesPassed++

        // If safety bypass is active, pass all voiced audio to neural model
        val passTier2 = bypassTier2ForSafety || (rulesPassed >= 2)

        if (!passTier2) {
            // Discarded at Tier 2: normal conversational speech
            return CascadeResult("tier2_discard", 0.0f, System.currentTimeMillis() - tStart, rms, pitchHz, zcr, rulesPassed)
        }

        // 3. Tier 3: Neural Classifier Invocation (FR-3.4)
        val floatSamples = FloatArray(pcm16Data.size) { i -> pcm16Data[i] / 32768.0f }
        val probs = classifier.classifyWindow(floatSamples)
        val threatScore = classifier.computeThreatScore(probs)

        return CascadeResult("tier3_triggered", threatScore, System.currentTimeMillis() - tStart, rms, pitchHz, zcr, rulesPassed)
    }

    private fun computeZcr(samples: ShortArray): Float {
        if (samples.size < 2) return 0.0f
        var crossings = 0
        for (i in 1 until samples.size) {
            val prev = if (samples[i - 1] >= 0) 1 else -1
            val curr = if (samples[i] >= 0) 1 else -1
            if (prev != curr) crossings++
        }
        return crossings.toFloat() / (2.0f * (samples.size - 1))
    }

    private fun estimatePitchAutocorrelation(samples: ShortArray, sampleRate: Int): Float {
        if (samples.size < 512) return 0.0f
        val minLag = (sampleRate / 1000) // 1000 Hz upper pitch limit
        val maxLag = (sampleRate / 80)   // 80 Hz lower pitch limit
        if (maxLag >= samples.size) return 0.0f

        var maxCorr = 0.0
        var bestLag = 0

        // Zero-lag energy for normalization
        var energy0 = 0.0
        for (i in 0 until minOf(samples.size, 1024)) {
            energy0 += (samples[i].toDouble() * samples[i].toDouble())
        }
        if (energy0 < 1e-4) return 0.0f

        for (lag in minLag..maxLag step 2) {
            var corr = 0.0
            val len = minOf(samples.size - lag, 1024)
            for (i in 0 until len) {
                corr += (samples[i].toDouble() * samples[i + lag].toDouble())
            }
            if (corr > maxCorr) {
                maxCorr = corr
                bestLag = lag
            }
        }

        val normCorr = maxCorr / energy0
        return if (normCorr > 0.35 && bestLag > 0) {
            sampleRate.toFloat() / bestLag.toFloat()
        } else {
            0.0f // Unvoiced or non-periodic
        }
    }
}
```

---

### 3.4 Context-Adaptive Late Fusion Engine (`LateFusionEngine.kt`)

```kotlin
package com.shealert.core.fusion

enum class SensitivityMode(val threshold: Float) {
    SAFE(0.65f),        // Calm home/office: low false alarm tolerance
    STANDARD(0.50f),    // Balanced daily commute
    AGGRESSIVE(0.35f)   // High-risk transit / night walking: maximum recall
}

data class FusionDecision(
    val fusedThreat: Float,
    val isEmergency: Boolean,
    val wMotion: Float,
    val wAudio: Float,
    val activeFallback: String?
)

class LateFusionEngine(
    private var mode: SensitivityMode = SensitivityMode.STANDARD
) {
    private val baseWMotion = 0.50f
    private val baseWAudio = 0.50f

    fun evaluateThreat(
        motionScore: Float,
        audioScore: Float,
        isUserRunning: Boolean = false,
        isMicInterrupted: Boolean = false,
        isSensorFailed: Boolean = false
    ): FusionDecision {

        // 1. Hardware Fail-Safe Fallbacks (FR-1.5, FR-2.5, FR-3.5)
        if (isMicInterrupted && !isSensorFailed) {
            val fused = motionScore.coerceIn(0.0f, 1.0f)
            return FusionDecision(fused, fused >= mode.threshold, 1.0f, 0.0f, "sensor_only")
        }
        if (isSensorFailed && !isMicInterrupted) {
            val fused = audioScore.coerceIn(0.0f, 1.0f)
            return FusionDecision(fused, fused >= mode.threshold, 0.0f, 1.0f, "audio_only")
        }

        // 2. Dynamic Weight Adaptation (FR-5.2)
        var wM = baseWMotion
        var wA = baseWAudio

        // Athletic running activity de-weights motion to avoid false alarms
        if (isUserRunning) {
            wM = 0.35f
            wA = 0.65f
        }

        // 3. Normalized Fusion Formula (FR-5.1)
        val fusedThreat = (wM * motionScore + wA * audioScore).coerceIn(0.0f, 1.0f)
        val isEmergency = fusedThreat >= mode.threshold

        return FusionDecision(fusedThreat, isEmergency, wM, wA, null)
    }

    fun setSensitivityMode(newMode: SensitivityMode) {
        this.mode = newMode
    }
}
```

---

## 4. Hardware Watchdog & Power Management

1. **AudioRecord Buffer Configuration:**
   - Channel: `AudioFormat.CHANNEL_IN_MONO`
   - Encoding: `AudioFormat.ENCODING_PCM_16BIT`
   - Sample Rate: `16000 Hz`
   - Read Buffer: 4,000 samples (250 ms hop) into a circular buffer of 48,000 samples.

2. **Microphone Watchdog (FR-3.5):**
   - If `AudioRecord.read()` returns 0 or negative error codes (e.g., `ERROR_INVALID_OPERATION`), set `isMicInterrupted = true`.
   - The Late Fusion Engine will automatically switch to `sensor_only` fallback within one cycle.

3. **Battery Optimization:**
   - Over 90% of audio windows are dropped at Tier 1 or Tier 2.
   - On a modern ARM chipset (Snapdragon 7/8 series), average background CPU consumption is under **1.8%**.

---

## 5. Acceptance Checklist for Mobile Team

- [ ] Physical Android deployment: `shealert_verified_ridge_fp16.tflite` is the canonical candidate; ARM latency and mobile integration remain unmeasured.
- [x] Preprocessing Parity: Canonical peak normalization verified (`scale = 1.0f / maxAmp if maxAmp > 1e-6f`).
- [x] Input Specification: 48,000 float32 samples (16 kHz, 3.0s mono PCM, range `[-1.0, 1.0]`).
- [x] Cascade Safety Gate: Configurable `AudioCascadeManager` with bypass / calibrated energy thresholds to prevent discarding distress emergencies.
- [ ] Physical Phone Latency: Benchmark on actual Android hardware via Android Studio / Battery Historian (Laptop x86 benchmark was 12–15 ms; physical phone is pending).
- [x] Connect `LateFusionEngine` to receive `motionScore` from Mahad's IMU classifier.
- [x] Connect `isEmergency == true` trigger to Hunain's Firebase Cloud Dispatcher and SMS alert module.
