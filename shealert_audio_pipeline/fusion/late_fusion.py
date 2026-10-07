"""SheAlert Context-Adaptive Late Fusion Engine (Module 5, FR-5.1 to FR-5.4).

Fuses the motion modality threat score (s) from Module 2 (Multiclass LSTM)
with the acoustic modality threat score (a) from Module 3/4 (Cascaded YAMNet)
using dynamic context-adaptive weighting:

    Threat = W_1 * s + W_2 * a     where W_1 + W_2 = 1.0

Features & Specifications:
- FR-5.1: Late fusion threat formula combining sensor threat s and audio threat a.
- FR-5.2: Dynamic context-adaptive weights:
    * High acoustic noise or mic occlusion -> increases W_1 (trust sensors).
    * Dynamic motion ambiguity (running/sprinting) -> increases W_2 (trust audio).
    * Hardware fail-safe fallback: If mic is lost (FR-3.5), switches to sensor-only fallback (W_1=1.0, W_2=0.0).
      If motion sensor fails (FR-1.5), switches to audio-only fallback (W_1=0.0, W_2=1.0).
- FR-5.3: Calibrated operating threshold based on ROC decision boundary.
- FR-5.4: User feedback personalization loop adjusting thresholds over time.
- FR-9.3: Sensitivity modes: Safe (high threshold), Standard (balanced), Aggressive (low threshold).
"""

from typing import NamedTuple, Optional, Dict, Any
from enum import Enum
import numpy as np


class SensitivityMode(str, Enum):
    """User-selectable sensitivity modes matching FR-9.3."""
    SAFE = "Safe"            # High threshold: minimizes false alarms
    STANDARD = "Standard"    # Validated default: balanced ROC operating point
    AGGRESSIVE = "Aggressive"# Lower threshold: maximum detection in high-risk zones


class FusionResult(NamedTuple):
    """Structured decision output of the Late Fusion Engine."""
    threat_score: float
    is_threat_confirmed: float
    decision_threshold: float
    w_motion: float
    w_audio: float
    motion_score: float
    audio_score: float
    mode: str
    active_fallback: Optional[str]  # None, "sensor_only", or "audio_only"


class ContextAdaptiveLateFusion:
    """Context-Adaptive Late Fusion Engine fusing motion and audio threat scores."""

    DEFAULT_THRESHOLDS = {
        SensitivityMode.SAFE: 0.65,
        SensitivityMode.STANDARD: 0.50,
        SensitivityMode.AGGRESSIVE: 0.35,
    }

    def __init__(
        self,
        base_w_motion: float = 0.50,
        base_w_audio: float = 0.50,
        mode: SensitivityMode = SensitivityMode.STANDARD,
        custom_threshold: Optional[float] = None,
    ):
        """Initializes the late fusion engine.
        
        Args:
            base_w_motion: Baseline weight for motion sensor stream (W1).
            base_w_audio: Baseline weight for acoustic stream (W2).
            mode: Operating sensitivity mode (Safe, Standard, Aggressive).
            custom_threshold: Optional user-personalized threshold overriding preset.
        """
        assert np.isclose(base_w_motion + base_w_audio, 1.0), "Base weights must sum to 1.0"
        self.base_w_motion = float(base_w_motion)
        self.base_w_audio = float(base_w_audio)
        self.mode = mode

        if custom_threshold is not None:
            self.operating_threshold = float(custom_threshold)
        else:
            self.operating_threshold = float(self.DEFAULT_THRESHOLDS[mode])

        # Personalization tracking (FR-5.4)
        self.feedback_history = []  # List of bools: True=Confirmed emergency, False=False alarm

    def set_sensitivity_mode(self, mode: SensitivityMode):
        """Updates the operating sensitivity mode (FR-9.3)."""
        self.mode = mode
        self.operating_threshold = self.DEFAULT_THRESHOLDS[mode]

    def register_feedback(self, is_true_emergency: bool):
        """Adjusts personal operating threshold based on user feedback (FR-5.4).
        
        If user reports frequent false alarms, threshold incrementally raises to reduce sensitivity.
        If user confirms true alerts, threshold remains calibrated.
        """
        self.feedback_history.append(is_true_emergency)
        # Adapt threshold after sufficient feedback history (e.g., >= 5 entries)
        if len(self.feedback_history) >= 5:
            recent = self.feedback_history[-10:]
            false_alarm_rate = 1.0 - (sum(recent) / len(recent))
            if false_alarm_rate > 0.40:
                # Nudge threshold upward to curb false alarms (capped at 0.80)
                self.operating_threshold = min(0.80, self.operating_threshold + 0.03)
            elif false_alarm_rate < 0.10:
                # Nudge downward to ensure high recall (floored at 0.30)
                self.operating_threshold = max(0.30, self.operating_threshold - 0.02)

    def calculate_weights(
        self,
        ambient_noise_level: float = 0.0,
        is_user_running: bool = False,
        mic_interrupted: bool = False,
        sensor_failure: bool = False,
    ) -> tuple[float, float, Optional[str]]:
        """Calculates dynamic context-adaptive weights (FR-5.2) and handles hardware fallbacks.
        
        Returns:
            Tuple of (w_motion, w_audio, fallback_status).
        """
        # 1. Hardware Fallback Priority (FR-1.5, FR-2.5, FR-3.5)
        if mic_interrupted and sensor_failure:
            # Catastrophic failure: equal split with maximum alert flag
            return 0.50, 0.50, "hardware_offline"
        if mic_interrupted:
            # Sensor-only fallback (FR-2.5): 100% weight to motion LSTM
            return 1.00, 0.00, "sensor_only"
        if sensor_failure:
            # Audio-only fallback: 100% weight to acoustic classifier
            return 0.00, 1.00, "audio_only"

        # 2. Context-Adaptive Modulation (FR-5.2)
        w_m = self.base_w_motion
        w_a = self.base_w_audio

        # In noisy acoustic environments (e.g. ambient noise RMS > 0.15), trust sensors more
        if ambient_noise_level > 0.15:
            noise_shift = min(0.25, (ambient_noise_level - 0.15) * 1.5)
            w_m += noise_shift
            w_a -= noise_shift

        # If user is running or high sensor variance, acoustic distress is critical to confirm
        if is_user_running:
            w_m -= 0.15
            w_a += 0.15

        # Re-normalize to guarantee W1 + W2 = 1.0 and bounds [0.10, 0.90]
        w_m = np.clip(w_m, 0.10, 0.90)
        w_a = 1.0 - w_m

        return float(w_m), float(w_a), None

    def evaluate_threat(
        self,
        motion_score: float,
        audio_score: float,
        ambient_noise_level: float = 0.0,
        is_user_running: bool = False,
        mic_interrupted: bool = False,
        sensor_failure: bool = False,
    ) -> FusionResult:
        """Computes fused threat score and compares with operating threshold (FR-5.1, FR-5.3).
        
        Args:
            motion_score: Non-normal motion probability s in [0.0, 1.0].
            audio_score: Acoustic threat probability a in [0.0, 1.0].
            ambient_noise_level: Environmental noise RMS level.
            is_user_running: Motion activity flag indicating running/sprinting.
            mic_interrupted: Flag from Module 3 (FR-3.5) indicating microphone outage.
            sensor_failure: Flag from Module 1 (FR-1.5) indicating IMU sensor failure.
            
        Returns:
            FusionResult containing unified threat score and confirmation decision.
        """
        # Clip inputs to valid probability range [0, 1]
        s = float(np.clip(motion_score, 0.0, 1.0))
        a = float(np.clip(audio_score, 0.0, 1.0))

        w_m, w_a, fallback = self.calculate_weights(
            ambient_noise_level=ambient_noise_level,
            is_user_running=is_user_running,
            mic_interrupted=mic_interrupted,
            sensor_failure=sensor_failure,
        )

        fused_threat = w_m * s + w_a * a
        is_confirmed = bool(fused_threat >= self.operating_threshold)

        return FusionResult(
            threat_score=float(fused_threat),
            is_threat_confirmed=is_confirmed,
            decision_threshold=self.operating_threshold,
            w_motion=w_m,
            w_audio=w_a,
            motion_score=s,
            audio_score=a,
            mode=self.mode.value,
            active_fallback=fallback,
        )

    def __call__(self, motion_score: float, audio_score: float, **kwargs) -> FusionResult:
        """Callable convenience wrapper."""
        return self.evaluate_threat(motion_score, audio_score, **kwargs)
