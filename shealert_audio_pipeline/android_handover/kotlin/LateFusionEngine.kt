package com.shealert.ai

/**
 * SheAlert Context-Adaptive Late Fusion Engine (Module 5, FR-5.1 to FR-5.4).
 *
 * Combines motion threat score (s) from Mahad's IMU LSTM and audio threat score (a)
 * from Moaz's Acoustic Classifier:
 *   Threat = W1 * s + W2 * a  (where W1 + W2 = 1.0)
 *
 * Features:
 * - Dynamic context adaptation for physical exercise (attenuates false alarms from running).
 * - High ambient noise compensation (shifts weight to motion sensors in loud street traffic).
 * - Hardware fail-safe watchdogs (mic disconnected -> SENSOR_ONLY; IMU disconnected -> AUDIO_ONLY).
 * - Multi-tier sensitivity operating modes (Safe, Standard, Emergency Transit).
 */
class LateFusionEngine {

    enum class OperatingMode(val threshold: Float) {
        SAFE_HOME_OFFICE(0.45f),      // High specificity, minimal false alarms
        STANDARD_COMMUTE(0.35f),      // Balanced daily protection
        EMERGENCY_TRANSIT(0.25f)      // High sensitivity for night travel
    }

    enum class WatchdogState {
        NORMAL_MULTI_MODAL,
        SENSOR_ONLY_FALLBACK,
        AUDIO_ONLY_FALLBACK
    }

    data class FusionDecision(
        val fusedThreat: Float,
        val weightMotion: Float,
        val weightAudio: Float,
        val isEmergencyThreat: Boolean,
        val activeMode: OperatingMode,
        val watchdogState: WatchdogState,
        val suppressionReason: String?
    )

    fun fuseThreat(
        motionThreat: Float,            // s in [0.0, 1.0] from IMU LSTM
        audioThreat: Float,             // a in [0.0, 1.0] from Acoustic Classifier
        isExercisingRunning: Boolean,   // FR-5.2 athletic movement detected
        ambientNoiseDb: Float,          // Background SPL estimate
        isMicAvailable: Boolean,        // FR-3.5 hardware check
        isSensorAvailable: Boolean,     // FR-1.5 hardware check
        mode: OperatingMode = OperatingMode.STANDARD_COMMUTE
    ): FusionDecision {

        // 1. Hardware Watchdog Fallbacks (FR-1.5, FR-3.5)
        if (!isMicAvailable && isSensorAvailable) {
            val threat = motionThreat
            return FusionDecision(
                fusedThreat = threat,
                weightMotion = 1.0f,
                weightAudio = 0.0f,
                isEmergencyThreat = threat >= mode.threshold,
                activeMode = mode,
                watchdogState = WatchdogState.SENSOR_ONLY_FALLBACK,
                suppressionReason = "Microphone unavailable; fallback to motion sensors only."
            )
        }

        if (isMicAvailable && !isSensorAvailable) {
            val threat = audioThreat
            return FusionDecision(
                fusedThreat = threat,
                weightMotion = 0.0f,
                weightAudio = 1.0f,
                isEmergencyThreat = threat >= mode.threshold,
                activeMode = mode,
                watchdogState = WatchdogState.AUDIO_ONLY_FALLBACK,
                suppressionReason = "IMU sensors unavailable; fallback to audio only."
            )
        }

        // 2. Dynamic Weight Context Modulation (FR-5.2)
        var wMotion = 0.50f
        var wAudio = 0.50f
        var reason: String? = null

        if (isExercisingRunning) {
            // Running motion spikes acceleration. Attenuate motion weight to suppress false alarms.
            wMotion = 0.35f
            wAudio = 0.65f
            reason = "Athletic running detected: attenuating motion weight."
        } else if (ambientNoiseDb > 75.0f) {
            // High ambient noise degrades acoustic reliability. Shift weight to physical motion.
            wMotion = 0.65f
            wAudio = 0.35f
            reason = "High ambient noise (>75 dB): prioritizing physical motion sensors."
        }

        val fusedThreat = (wMotion * motionThreat) + (wAudio * audioThreat)
        val isEmergency = fusedThreat >= mode.threshold

        return FusionDecision(
            fusedThreat = fusedThreat,
            weightMotion = wMotion,
            weightAudio = wAudio,
            isEmergencyThreat = isEmergency,
            activeMode = mode,
            watchdogState = WatchdogState.NORMAL_MULTI_MODAL,
            suppressionReason = reason
        )
    }
}
