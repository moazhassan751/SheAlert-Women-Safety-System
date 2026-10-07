"""Automated Unit Tests for Module 5 Context-Adaptive Late Fusion Engine.

Validates:
- FR-5.1: Late fusion threat calculation W1*s + W2*a.
- FR-5.2: Dynamic weight adaptation (noise adaptation, running user adaptation).
- FR-1.5 / FR-2.5 / FR-3.5: Fail-safe fallbacks (sensor-only and audio-only).
- FR-5.3 & FR-9.3: Sensitivity modes (Safe, Standard, Aggressive) and operating thresholds.
- FR-5.4: Post-event personalization feedback loop.
"""

import pytest
import numpy as np

from fusion.late_fusion import ContextAdaptiveLateFusion, SensitivityMode, FusionResult


def test_fusion_formula_and_normalization():
    engine = ContextAdaptiveLateFusion(base_w_motion=0.6, base_w_audio=0.4)
    res = engine.evaluate_threat(motion_score=0.80, audio_score=0.70)
    assert isinstance(res, FusionResult)
    expected_threat = 0.6 * 0.80 + 0.4 * 0.70
    assert np.isclose(res.threat_score, expected_threat)
    assert np.isclose(res.w_motion + res.w_audio, 1.0)
    assert res.is_threat_confirmed  # 0.76 >= 0.50


def test_context_adaptive_noise_modulation():
    """In high ambient noise, motion weight should increase and audio weight decrease."""
    engine = ContextAdaptiveLateFusion(base_w_motion=0.5, base_w_audio=0.5)

    w_m_quiet, w_a_quiet, _ = engine.calculate_weights(ambient_noise_level=0.02)
    w_m_noisy, w_a_noisy, _ = engine.calculate_weights(ambient_noise_level=0.30)

    assert w_m_noisy > w_m_quiet
    assert w_a_noisy < w_a_quiet
    assert np.isclose(w_m_noisy + w_a_noisy, 1.0)


def test_context_adaptive_running_modulation():
    """When user is sprinting/running, audio distress weight should increase."""
    engine = ContextAdaptiveLateFusion(base_w_motion=0.5, base_w_audio=0.5)

    w_m_idle, w_a_idle, _ = engine.calculate_weights(is_user_running=False)
    w_m_run, w_a_run, _ = engine.calculate_weights(is_user_running=True)

    assert w_a_run > w_a_idle
    assert w_m_run < w_m_idle
    assert np.isclose(w_m_run + w_a_run, 1.0)


def test_hardware_fallback_sensor_only():
    """When mic is interrupted (FR-3.5), engine must fall back to sensor-only (FR-2.5)."""
    engine = ContextAdaptiveLateFusion()
    res = engine.evaluate_threat(motion_score=0.85, audio_score=0.10, mic_interrupted=True)

    assert res.active_fallback == "sensor_only"
    assert res.w_motion == 1.0
    assert res.w_audio == 0.0
    assert np.isclose(res.threat_score, 0.85)
    assert res.is_threat_confirmed


def test_hardware_fallback_audio_only():
    """When motion sensors fail (FR-1.5), engine must fall back to audio-only."""
    engine = ContextAdaptiveLateFusion()
    res = engine.evaluate_threat(motion_score=0.10, audio_score=0.90, sensor_failure=True)

    assert res.active_fallback == "audio_only"
    assert res.w_motion == 0.0
    assert res.w_audio == 1.0
    assert np.isclose(res.threat_score, 0.90)
    assert res.is_threat_confirmed


def test_sensitivity_modes():
    """Validates operating thresholds across Safe, Standard, and Aggressive modes."""
    engine = ContextAdaptiveLateFusion()

    # Standard (0.50)
    engine.set_sensitivity_mode(SensitivityMode.STANDARD)
    res_std = engine.evaluate_threat(motion_score=0.45, audio_score=0.45)
    assert not res_std.is_threat_confirmed  # 0.45 < 0.50

    # Aggressive (0.35) -> should confirm
    engine.set_sensitivity_mode(SensitivityMode.AGGRESSIVE)
    res_agg = engine.evaluate_threat(motion_score=0.45, audio_score=0.45)
    assert res_agg.is_threat_confirmed  # 0.45 >= 0.35

    # Safe (0.65) -> requires higher confidence
    engine.set_sensitivity_mode(SensitivityMode.SAFE)
    res_safe = engine.evaluate_threat(motion_score=0.60, audio_score=0.60)
    assert not res_safe.is_threat_confirmed  # 0.60 < 0.65


def test_feedback_personalization_loop():
    """Validates that persistent false alarm feedback raises the threshold (FR-5.4)."""
    engine = ContextAdaptiveLateFusion(mode=SensitivityMode.STANDARD)
    initial_threshold = engine.operating_threshold

    # Simulate 6 false alarm reports
    for _ in range(6):
        engine.register_feedback(is_true_emergency=False)

    assert engine.operating_threshold > initial_threshold, "Threshold should raise after frequent false alarms"
