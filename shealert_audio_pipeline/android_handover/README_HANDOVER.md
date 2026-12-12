# SheAlert — Mobile Engineering Handover & Integration Package

> **Superseded (2026-12-12):** the working prototype is `shealert_android/` (experiment-5 judge TFLite, motion forest,
> tiered fusion). `kotlin/LateFusionEngine.kt` here is a weighted sum with a motion-only emergency fallback, which the
> fusion study rejects (motion alone: 5.3 false SOS/h). See `docs/FUSION_AND_PHONE_RESULTS.md`.

**Deliverable:** Android AI Core Subsystem handover package (Modules 3, 4, 5, 6, 8)  
**Lead AI Engineer:** Moaz Hassan Khan Manj (Registration No. 231168)  
**Recipients:** Hunain Ahmed (Reg. 231156, App Lead), Mahad Jokhio (Reg. 231242, Motion Lead)  
**TFLite Binaries:**
- `models/shealert_e2e_audio_fp16.tflite` (legacy 8.46 MB raw-end-to-end artifact)
- `../../../output/models/shealert_verified_ridge_fp16.tflite` (6.178 MB canonical current ridge candidate)
- `models/stage1_head_fp16.tflite` (2.30 MB, 2048-d Embedding $\to$ [3] Softmax)

---

## 1. Quick Integration Steps for Android Studio

### Step 1: Copy TFLite Model to Assets
Copy the canonical candidate `output/models/shealert_verified_ridge_fp16.tflite` into your Android Studio project at:
```
app/src/main/assets/shealert_verified_ridge_fp16.tflite
```

### Step 2: Add TensorFlow Lite Dependencies (`app/build.gradle.kts`)
```kotlin
dependencies {
    implementation("org.tensorflow:tensorflow-lite:2.14.0")
    implementation("org.tensorflow:tensorflow-lite-support:0.4.4")
}

android {
    aaptOptions {
        noCompress("tflite")
    }
}
```

### Step 3: Copy Kotlin Sources
Copy all files from `kotlin/` into package `com.shealert.ai`:
1. `SheAlertAudioClassifier.kt`: Raw waveform TFLite classifier with 2-thread XNNPACK acceleration.
2. `AudioCascadeManager.kt`: 3-Tier battery saving filter (WebRTC VAD + RMS > 1500 + Pitch > 300Hz + ZCR > 0.3).
3. `LateFusionEngine.kt`: Dynamic Context-Adaptive Late Fusion ($W_1 \cdot s + W_2 \cdot a$).
4. `EmergencyConfirmationManager.kt`: Two-stage cancellation countdown (10s silent + 10s audible siren + Dead Man's Switch 4-digit PIN).
5. `SosPayloadBuilder.kt`: Formats the Firebase JSON alert payload and SMS fallback string.

---

## 2. Standard 1-Line Execution Flow in Background Service

```kotlin
// In AudioRecordingForegroundService.kt
val cascadeManager = AudioCascadeManager()
val audioClassifier = SheAlertAudioClassifier(context)
val fusionEngine = LateFusionEngine()
val confirmationManager = EmergencyConfirmationManager("1234") // user's configured PIN

fun onAudioBufferReceived(pcmFloatSamples: FloatArray, isVoiceDetectedByVad: Boolean) {
    // 1. Evaluate 3-tier cascade early-exit
    val cascadeResult = cascadeManager.evaluateWindow(pcmFloatSamples, isVoiceDetectedByVad)
    if (!cascadeResult.shouldInvokeClassifier) {
        return // Early exit: CPU sleeps, battery saved (>90%)
    }

    // 2. Heavy neural inference (13ms on CPU)
    val audioResult = audioClassifier.classifyWindow(pcmFloatSamples)

    // 3. Late fusion with Mahad's live motion score
    val motionThreatScore = MahadMotionService.getLatestThreatScore() // s in [0, 1]
    val fusionDecision = fusionEngine.fuseThreat(
        motionThreat = motionThreatScore,
        audioThreat = audioResult.audioThreatScore,
        isExercisingRunning = MahadMotionService.isRunningExercise(),
        ambientNoiseDb = 65.0f,
        isMicAvailable = true,
        isSensorAvailable = true
    )

    // 4. Trigger Two-Stage Cancellation Window if Threat confirmed
    if (fusionDecision.isEmergencyThreat) {
        confirmationManager.startEmergencyCountdown()
    }
}
```
