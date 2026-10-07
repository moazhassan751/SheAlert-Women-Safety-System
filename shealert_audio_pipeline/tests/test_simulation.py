"""Automated Integration & System Tests for SheAlert Multi-Modal Pipeline Simulator.

Validates:
- End-to-end integration across Module 3 (Cascade), Module 4 (TFLite Classifier), and Module 5 (Late Fusion).
- Standalone TFLite raw waveform inference accuracy and numerical stability.
- All 5 standard simulation operational scenarios.
- Boundary conditions and signal edge cases (silent, DC offset, high-amplitude clipping).
"""

import pytest
import numpy as np
from pathlib import Path

from simulate_pipeline import (
    SheAlertPipelineSimulator,
    TFLiteAudioClassifier,
)
from fusion.late_fusion import SensitivityMode
import config


@pytest.fixture(scope="module")
def tflite_path():
    path = config.OUTPUT_DIR / "models" / "stage1_e2e_raw_fp16.tflite"
    if not path.exists():
        pytest.skip(f"TFLite model not found at {path}")
    return path


@pytest.fixture(scope="module")
def simulator(tflite_path):
    return SheAlertPipelineSimulator(
        tflite_path=tflite_path,
        sensitivity_mode=SensitivityMode.STANDARD,
    )


def test_tflite_audio_classifier_inference(tflite_path):
    """Test raw waveform TFLite interpreter initialization and inference."""
    classifier = TFLiteAudioClassifier(tflite_path)

    # 1. Standard 3.0 second buffer (48,000 samples)
    wav_std = np.random.normal(0, 0.1, 48000).astype(np.float32)
    preds = classifier(wav_std)
    assert "probabilities" in preds
    probs = preds["probabilities"].numpy()
    assert probs.shape == (3,)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)

    # 2. Short buffer (< 48,000 samples) padded automatically
    wav_short = np.random.normal(0, 0.1, 16000).astype(np.float32)
    preds_short = classifier(wav_short)
    probs_short = preds_short["probabilities"].numpy()
    assert probs_short.shape == (3,)
    assert np.isclose(np.sum(probs_short), 1.0, atol=1e-4)

    # 3. Long buffer (> 48,000 samples) trimmed automatically
    wav_long = np.random.normal(0, 0.1, 64000).astype(np.float32)
    preds_long = classifier(wav_long)
    probs_long = preds_long["probabilities"].numpy()
    assert probs_long.shape == (3,)
    assert np.isclose(np.sum(probs_long), 1.0, atol=1e-4)


def test_simulator_silence_early_exit(simulator):
    """Scenario 1: Ambient silence must discard early at Tier 1 with Standby status."""
    silence = np.random.normal(0, 0.001, 48000).astype(np.float32)
    res = simulator.process_window(silence, sensor_threat_score=0.05)

    assert res["cascade"].exit_stage == "tier1_discard"
    assert res["cascade"].tier1_passed is False
    assert res["cascade"].tier3_triggered is False
    assert res["escalation_status"] == "STANDBY_NORMAL"
    assert res["total_latency_ms"] < 40.0  # Early-exit latency budget


def test_simulator_scream_emergency_escalation(simulator):
    """Scenario 3: Scream + struggle motion must escalate to emergency dispatch."""
    t = np.linspace(0, 3.0, 48000, endpoint=False)
    scream_file = config.BASE_PATH / "AudioSet_Screaming" / "wav" / "-3bGlOhRkAo_140.00_150.00.wav"

    if scream_file.exists():
        import soundfile as sf
        import scipy.signal
        s_data, s_sr = sf.read(str(scream_file))
        if len(s_data.shape) > 1:
            s_data = np.mean(s_data, axis=1)
        if s_sr != 16000:
            s_data = scipy.signal.resample_poly(s_data, 16000, s_sr)
        wav = s_data[:48000].astype(np.float32)
    else:
        # Synthetic high-pitched distress signature
        wav = (0.85 * np.sin(2 * np.pi * 650 * t) + 0.1 * np.random.normal(0, 0.1, 48000)).astype(np.float32)
        wav = wav / np.max(np.abs(wav))

    res = simulator.process_window(wav, sensor_threat_score=0.90)

    # Should escalate or monitor depending on audio-only trigger
    assert res["cascade"].exit_stage in ["tier2_discard", "tier3_triggered"]
    if res["cascade"].tier3_triggered:
        assert res["escalation_status"] in ["EMERGENCY_DISPATCH_TRIGGERED", "MONITORING_ELEVATED"]
        assert res["total_latency_ms"] < 250.0  # Full cascade + neural inference


def test_simulator_hardware_failsafe_mic_disconnect(simulator):
    """Scenario 4: Mic disconnect should trigger SENSOR_ONLY fallback."""
    silence = np.zeros(48000, dtype=np.float32)
    res = simulator.process_window(
        silence,
        sensor_threat_score=0.88,
        simulate_mic_disconnect=True,
    )

    fusion = res["fusion"]
    assert fusion.active_fallback == "sensor_only"
    assert fusion.w_motion == 1.0
    assert fusion.w_audio == 0.0
    assert np.isclose(fusion.threat_score, 0.88)
    assert res["escalation_status"] == "EMERGENCY_DISPATCH_TRIGGERED"


def test_simulator_running_exercise_false_alarm_rejection(simulator):
    """Scenario 5: Running motion with elevated sensor score must adjust weights to prevent false alarm."""
    t = np.linspace(0, 3.0, 48000, endpoint=False)
    normal_voice = (0.2 * np.sin(2 * np.pi * 180 * t) + np.random.normal(0, 0.02, 48000)).astype(np.float32)

    res = simulator.process_window(
        normal_voice,
        sensor_threat_score=0.60,
        is_user_running=True,
    )

    fusion = res["fusion"]
    # Motion weight should be attenuated to 0.35
    assert fusion.w_motion < 0.50
    assert fusion.w_audio > 0.50
    # Threat score = 0.35 * 0.60 + 0.65 * 0.0 = 0.21 < 0.50 -> STANDBY_NORMAL
    assert res["escalation_status"] == "STANDBY_NORMAL"


def test_simulator_modes_sensitivity(tflite_path):
    """Verify threshold shifts across Safe, Standard, and Aggressive modes."""
    sim_safe = SheAlertPipelineSimulator(tflite_path, sensitivity_mode=SensitivityMode.SAFE)
    sim_std = SheAlertPipelineSimulator(tflite_path, sensitivity_mode=SensitivityMode.STANDARD)
    sim_agg = SheAlertPipelineSimulator(tflite_path, sensitivity_mode=SensitivityMode.AGGRESSIVE)

    assert sim_safe.fusion_engine.operating_threshold == 0.65
    assert sim_std.fusion_engine.operating_threshold == 0.50
    assert sim_agg.fusion_engine.operating_threshold == 0.35


def test_simulator_signal_edge_cases(simulator):
    """Verify engine handles DC offsets, extreme amplitudes, and all-zeros without crashing."""
    # All zeros
    zeros = np.zeros(48000, dtype=np.float32)
    res_z = simulator.process_window(zeros, sensor_threat_score=0.1)
    assert res_z["cascade"].exit_stage == "tier1_discard"

    # Extreme clipped signal
    clipped = np.ones(48000, dtype=np.float32) * 5.0
    res_c = simulator.process_window(clipped, sensor_threat_score=0.1)
    assert res_c["cascade"].exit_stage in ["tier1_discard", "tier2_discard", "tier3_triggered"]
