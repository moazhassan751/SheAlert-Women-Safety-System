package com.shealert.ai

/**
 * SheAlert 3-Tier Acoustic Cascade & Energy Gating Manager (Module 3, FR-3.0 to FR-3.5).
 *
 * Implements low-power filtering to save >90% battery:
 * - Tier 1: Voice Activity Detection (WebRTC VAD) & Energy Floor.
 * - Tier 2: DSP Rule Filter (RMS > 1,500, Pitch > 300 Hz, ZCR > 0.3 with 2-of-3 voting).
 * - Tier 3: Triggers heavy neural inference (SheAlertAudioClassifier) only when acoustic threat is detected.
 */
class AudioCascadeManager(
    private val rmsThresholdInt16: Float = 1500.0f,     // ~ -26.8 dBFS evidence-based floor
    private val pitchThresholdHz: Float = 300.0f,       // Vocal stress / scream pitch
    private val zcrThreshold: Float = 0.30f             // High-frequency friction / turbulence
) {

    enum class CascadeStage {
        DISCARD_SILENCE_TIER1,
        DISCARD_NORMAL_SPEECH_TIER2,
        INVOKE_NEURAL_TIER3
    }

    data class CascadeEvaluationResult(
        val stage: CascadeStage,
        val rmsInt16: Float,
        val pitchHz: Float,
        val zcr: Float,
        val passedRulesCount: Int,
        val shouldInvokeClassifier: Boolean
    )

    /**
     * Evaluates a 3.0s audio window (48,000 float32 samples in [-1.0, 1.0]).
     */
    fun evaluateWindow(samples: FloatArray, isVoiceActiveTier1: Boolean): CascadeEvaluationResult {
        // Tier 1 Early Discard
        if (!isVoiceActiveTier1) {
            return CascadeEvaluationResult(
                stage = CascadeStage.DISCARD_SILENCE_TIER1,
                rmsInt16 = 0f,
                pitchHz = 0f,
                zcr = 0f,
                passedRulesCount = 0,
                shouldInvokeClassifier = false
            )
        }

        // Calculate Tier 2 DSP Metrics
        val rmsInt16 = calculateRmsInt16(samples)
        val pitchHz = estimatePitchAutocorrelation(samples, sampleRate = 16000)
        val zcr = calculateZeroCrossingRate(samples)

        // 2-of-3 Voting Logic (FR-3.3)
        var passedRules = 0
        if (rmsInt16 >= rmsThresholdInt16) passedRules++
        if (pitchHz >= pitchThresholdHz) passedRules++
        if (zcr >= zcrThreshold) passedRules++

        return if (passedRules >= 2) {
            CascadeEvaluationResult(
                stage = CascadeStage.INVOKE_NEURAL_TIER3,
                rmsInt16 = rmsInt16,
                pitchHz = pitchHz,
                zcr = zcr,
                passedRulesCount = passedRules,
                shouldInvokeClassifier = true
            )
        } else {
            CascadeEvaluationResult(
                stage = CascadeStage.DISCARD_NORMAL_SPEECH_TIER2,
                rmsInt16 = rmsInt16,
                pitchHz = pitchHz,
                zcr = zcr,
                passedRulesCount = passedRules,
                shouldInvokeClassifier = false
            )
        }
    }

    private fun calculateRmsInt16(samples: FloatArray): Float {
        var sumSquares = 0.0
        for (s in samples) {
            val int16Val = s * 32768.0f
            sumSquares += int16Val * int16Val
        }
        return Math.sqrt(sumSquares / samples.size).toFloat()
    }

    private fun calculateZeroCrossingRate(samples: FloatArray): Float {
        var crossings = 0
        for (i in 1 until samples.size) {
            if ((samples[i] >= 0 && samples[i - 1] < 0) || (samples[i] < 0 && samples[i - 1] >= 0)) {
                crossings++
            }
        }
        return crossings.toFloat() / (samples.size - 1)
    }

    private fun estimatePitchAutocorrelation(samples: FloatArray, sampleRate: Int): Float {
        // Analyze center 0.5s (8,000 samples)
        val windowLen = Math.min(8000, samples.size)
        val start = (samples.size - windowLen) / 2
        val minLag = sampleRate / 600 // 600 Hz -> lag ~26
        val maxLag = sampleRate / 50  // 50 Hz -> lag ~320

        var bestLag = -1
        var maxCorr = 0.0f

        for (lag in minLag..maxLag) {
            var corr = 0.0f
            for (i in 0 until (windowLen - lag)) {
                corr += samples[start + i] * samples[start + i + lag]
            }
            if (corr > maxCorr) {
                maxCorr = corr
                bestLag = lag
            }
        }

        return if (bestLag > 0) sampleRate.toFloat() / bestLag else 0.0f
    }
}
