package com.shealert.ai

/**
 * SheAlert Two-Stage Emergency Confirmation & Dead Man's Switch PIN Manager (Module 6, FR-6.3).
 *
 * Implements the 20-second cancellation window before autonomous SOS dispatch:
 * - Stage 1 (0 to 10 seconds): Silent Window. Haptic vibration only. Allows victim to abort accidental triggers discreetly.
 * - Stage 2 (10 to 20 seconds): Audible Window. Siren sound + camera strobe flash to deter assailant.
 * - Dead Man's Switch PIN: A user-configured 4-digit secret PIN required to abort the alert,
 *   preventing an attacker who snatches the phone from simply tapping 'Cancel'.
 */
class EmergencyConfirmationManager(
    private val configuredDeadMansPin: String = "1234"
) {

    enum class CountdownState {
        IDLE,
        STAGE1_SILENT_VIBRATION,
        STAGE2_AUDIBLE_SIREN_STROBE,
        ALERT_DISPATCHED,
        ALERT_CANCELLED
    }

    private var state: CountdownState = CountdownState.IDLE
    private var elapsedSeconds: Int = 0

    fun startEmergencyCountdown() {
        elapsedSeconds = 0
        state = CountdownState.STAGE1_SILENT_VIBRATION
    }

    /**
     * Called once per second by the background Service countdown timer.
     */
    fun tickSecond(): CountdownState {
        if (state == CountdownState.IDLE || state == CountdownState.ALERT_CANCELLED || state == CountdownState.ALERT_DISPATCHED) {
            return state
        }

        elapsedSeconds++

        state = when {
            elapsedSeconds <= 10 -> CountdownState.STAGE1_SILENT_VIBRATION
            elapsedSeconds <= 20 -> CountdownState.STAGE2_AUDIBLE_SIREN_STROBE
            else -> CountdownState.ALERT_DISPATCHED
        }

        return state
    }

    /**
     * Attempts to cancel the emergency alert using the Dead Man's Switch PIN.
     * Returns true if the PIN matches and alert is aborted; false if PIN is incorrect.
     */
    fun attemptCancellation(enteredPin: String): Boolean {
        if (state == CountdownState.ALERT_DISPATCHED) {
            return false // Too late, SOS already transmitted
        }

        return if (enteredPin == configuredDeadMansPin) {
            state = CountdownState.ALERT_CANCELLED
            true
        } else {
            false
        }
    }

    fun getState(): CountdownState = state
    fun getRemainingSeconds(): Int = Math.max(0, 20 - elapsedSeconds)
}
