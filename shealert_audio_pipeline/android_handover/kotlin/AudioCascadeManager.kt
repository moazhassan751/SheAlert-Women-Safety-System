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

        // 2-of-3 Voting Logic (FR-3.3). Strict '>' exactly as cascade/tier2_rules.py.
        var passedRules = 0
        if (rmsInt16 > rmsThresholdInt16) passedRules++
        if (pitchHz > pitchThresholdHz) passedRules++
        if (zcr > zcrThreshold) passedRules++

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

    // ---------------------------------------------------------------------------------------
    // Tier 2 DSP features: a line-for-line port of cascade/tier2_rules.py (Tier2RuleFilter).
    // Parity is checked by analysis/tier2_kotlin_parity.py on real WAVs (Python mirror of
    // this exact code). Keep both files in step: any change here must change the Python too.
    // ---------------------------------------------------------------------------------------

    private fun calculateRmsInt16(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0.0f
        var sumSquares = 0.0
        for (s in samples) {
            val v = s.toDouble()
            sumSquares += v * v
        }
        return (Math.sqrt(sumSquares / samples.size) * 32768.0).toFloat()
    }

    /** Python: sign with 0 -> +1, count sign changes, divide by 2*(N-1). */
    private fun calculateZeroCrossingRate(samples: FloatArray): Float {
        if (samples.size < 2) return 0.0f
        var crossings = 0
        for (i in 1 until samples.size) {
            val prevPositive = samples[i - 1] >= 0.0f
            val currPositive = samples[i] >= 0.0f
            if (prevPositive != currPositive) crossings++
        }
        return (crossings.toDouble() / (2.0 * (samples.size - 1))).toFloat()
    }

    /**
     * Python estimate_pitch: highest-energy 1024-sample frame (hop 512), mean removal, Hann window,
     * normalised autocorrelation (lag 0 = 1), local peaks above 0.30 between 80 and 1200 Hz,
     * highest peak wins; 0 when unvoiced. Direct autocorrelation equals the Python FFT version
     * because n_fft = 2048 >= 2 * 1024 - 1 (no circular wrap).
     */
    private fun estimatePitchAutocorrelation(samples: FloatArray, sampleRate: Int): Float {
        if (samples.size < 256) return 0.0f
        val minF0 = 80.0
        val maxF0 = 1200.0
        val frameLen = Math.min(samples.size, 1024)
        var bestStart = 0
        if (samples.size > frameLen) {
            val hop = frameLen / 2
            val numHops = (samples.size - frameLen) / hop + 1
            var bestEnergy = -1.0
            for (h in 0 until numHops) {
                val start = h * hop
                var energy = 0.0
                for (i in start until start + frameLen) {
                    val v = samples[i].toDouble()
                    energy += v * v
                }
                if (energy > bestEnergy) {
                    bestEnergy = energy
                    bestStart = start
                }
            }
        }
        var mean = 0.0
        for (i in 0 until frameLen) mean += samples[bestStart + i].toDouble()
        mean /= frameLen
        val frame = DoubleArray(frameLen)
        for (i in 0 until frameLen) {
            // numpy.hanning(M): 0.5 - 0.5 * cos(2*pi*n / (M - 1))
            val w = if (frameLen > 1) 0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / (frameLen - 1)) else 1.0
            frame[i] = (samples[bestStart + i].toDouble() - mean) * w
        }
        val minLag = (sampleRate / maxF0).toInt()
        val maxLag = (sampleRate / minF0).toInt()
        val lagCount = Math.min(maxLag + 2, frameLen)
        val acorr = DoubleArray(lagCount)
        for (lag in 0 until lagCount) {
            var sum = 0.0
            for (i in 0 until frameLen - lag) sum += frame[i] * frame[i + lag]
            acorr[lag] = sum
        }
        if (acorr[0] <= 1e-9) return 0.0f
        var bestLag = -1
        var bestValue = -1.0
        val upper = Math.min(maxLag, lagCount - 1)
        for (lag in minLag until upper) {
            val c = acorr[lag] / acorr[0]
            val prev = acorr[lag - 1] / acorr[0]
            val next = acorr[lag + 1] / acorr[0]
            if (c > prev && c > next && c > 0.30 && c > bestValue) {
                bestValue = c
                bestLag = lag
            }
        }
        return if (bestLag > 0) (sampleRate.toDouble() / bestLag).toFloat() else 0.0f
    }
}
