"""Automated Unit Tests for Module 3 Cascaded Audio Pipeline.

Validates:
- FR-3.0: SpectralNoiseReducer noise suppression and signal reconstruction.
- FR-3.2: Tier1VAD speech detection and silence rejection.
- FR-3.3: Tier2RuleFilter 2-of-3 voting logic (RMS, Pitch, ZCR).
- FR-3.4: AudioCascadeEngine early-exit routing and latency benchmarks.
- FR-3.5: MicInterruptionDetector audio outage watchdog.
"""

import pytest
import numpy as np

from cascade.noise_reduction import SpectralNoiseReducer
from cascade.tier1_vad import Tier1VAD, VADResult
from cascade.tier2_rules import Tier2RuleFilter, Tier2Result
from cascade.mic_monitor import MicInterruptionDetector, MicHealthStatus
from cascade.cascade_engine import AudioCascadeEngine, CascadeDecision


@pytest.fixture
def sample_rate():
    return 16000


@pytest.fixture
def synthetic_silence(sample_rate):
    """1.0 second of absolute silence."""
    return np.zeros(sample_rate, dtype=np.float32)


@pytest.fixture
def synthetic_ambient_noise(sample_rate):
    """1.0 second of stationary Gaussian noise (low amplitude)."""
    np.random.seed(42)
    return 0.003 * np.random.randn(sample_rate).astype(np.float32)


@pytest.fixture
def synthetic_normal_speech(sample_rate):
    """1.0 second of simulated conversational speech (pitch 150 Hz, formants, moderate RMS)."""
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 4 * t))
    formants = (
        0.14 * np.sin(2 * np.pi * 150 * t)
        + 0.08 * np.sin(2 * np.pi * 700 * t)
        + 0.03 * np.sin(2 * np.pi * 2500 * t)
    )
    y = envelope * formants
    return y.astype(np.float32)


@pytest.fixture
def synthetic_scream(sample_rate):
    """1.0 second of simulated acute scream with burst onset (pitch 550 Hz, RMS > 8,000 in 16-bit)."""
    np.random.seed(42)
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    y = np.zeros(sample_rate, dtype=np.float32)
    # Initial 100ms background noise floor followed by high-amplitude scream burst
    onset_samples = int(0.10 * sample_rate)
    y[:onset_samples] = 0.01 * np.random.randn(onset_samples)
    t_burst = t[onset_samples:]
    harmonic = 0.75 * np.sin(2 * np.pi * 550 * t_burst) + 0.25 * np.sin(2 * np.pi * 1100 * t_burst)
    turbulence = 0.08 * np.random.randn(len(t_burst))
    y[onset_samples:] = harmonic + turbulence
    return y.astype(np.float32)


# ==========================================
# 1. FR-3.0: Spectral Noise Reduction Tests
# ==========================================

def test_spectral_noise_reduction_shape_and_type(sample_rate, synthetic_normal_speech):
    reducer = SpectralNoiseReducer(sample_rate=sample_rate)
    cleaned, noise_psd = reducer.reduce_noise(synthetic_normal_speech)
    assert isinstance(cleaned, np.ndarray)
    assert cleaned.dtype == np.float32
    assert len(cleaned) == len(synthetic_normal_speech)
    assert noise_psd.shape[0] == reducer.n_fft // 2 + 1


def test_spectral_noise_reduction_suppression(sample_rate):
    """Verifies that stationary noise is suppressed while preserving signal."""
    reducer = SpectralNoiseReducer(sample_rate=sample_rate)
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    clean_signal = 0.4 * np.sin(2 * np.pi * 400 * t)
    stationary_noise = 0.08 * np.random.randn(sample_rate)
    noisy = (clean_signal + stationary_noise).astype(np.float32)

    cleaned = reducer(noisy)
    # Check that cleaned audio has reduced noise energy compared to raw noisy audio
    assert np.sqrt(np.mean(cleaned ** 2)) < np.sqrt(np.mean(noisy ** 2))


# ==========================================
# 2. FR-3.2: Tier 1 WebRTC VAD Tests
# ==========================================

def test_tier1_vad_silence_rejection(synthetic_silence):
    vad = Tier1VAD()
    result = vad.evaluate(synthetic_silence)
    assert isinstance(result, VADResult)
    assert not result.is_speech
    assert result.rms_energy == 0.0


def test_tier1_vad_ambient_noise_rejection(synthetic_ambient_noise):
    vad = Tier1VAD()
    result = vad.evaluate(synthetic_ambient_noise)
    assert not result.is_speech


def test_tier1_vad_speech_acceptance(synthetic_normal_speech):
    vad = Tier1VAD()
    result = vad.evaluate(synthetic_normal_speech)
    assert result.is_speech
    assert result.speech_ratio > 0.30


def test_tier1_vad_scream_acceptance(synthetic_scream):
    vad = Tier1VAD()
    result = vad.evaluate(synthetic_scream)
    assert result.is_speech
    assert result.speech_ratio > 0.50


# ==========================================
# 3. FR-3.3: Tier 2 DSP Rule Filter Tests
# ==========================================

def test_tier2_rules_components(sample_rate, synthetic_normal_speech, synthetic_scream):
    filter_engine = Tier2RuleFilter(sample_rate=sample_rate)

    # 1. Normal conversational speech
    res_normal = filter_engine.evaluate(synthetic_normal_speech)
    assert isinstance(res_normal, Tier2Result)
    assert not res_normal.passed, "Normal conversational speech should NOT pass Tier 2"
    assert res_normal.pitch_hz < 300.0, f"Conversational pitch {res_normal.pitch_hz} should be < 300 Hz"
    assert not res_normal.passed

    # 2. High-energy acute scream
    res_scream = filter_engine.evaluate(synthetic_scream)
    assert res_scream.passed, "Acute scream should pass Tier 2"
    assert res_scream.rms_passed, "Scream RMS should exceed the recalibrated 1,500 threshold"
    assert res_scream.pitch_hz > 300.0, f"Scream pitch {res_scream.pitch_hz} should be > 300 Hz"
    assert res_scream.rules_matched >= 2


def test_tier2_voting_thresholds(sample_rate):
    """Tests 2-of-3 voting boundary logic."""
    filter_engine = Tier2RuleFilter(sample_rate=sample_rate)

    # Case A: Only RMS passes (high-volume 100 Hz tone, low ZCR)
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    loud_low_tone = (0.5 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
    res_a = filter_engine.evaluate(loud_low_tone)
    assert res_a.rms_passed
    assert not res_a.pitch_passed  # 100 Hz < 300 Hz
    assert not res_a.zcr_passed    # pure sine has ZCR ~ 0.006
    assert not res_a.passed, "1 of 3 rules passed should NOT trigger Tier 2"

    # Case B: High pitch (500 Hz) + High RMS -> 2 of 3 rules match
    loud_high_tone = (0.5 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    res_b = filter_engine.evaluate(loud_high_tone)
    assert res_b.rms_passed
    assert res_b.pitch_passed
    assert res_b.passed, "2 of 3 rules passed SHOULD trigger Tier 2"


# ==========================================
# 4. FR-3.5: Mic Interruption Detector Tests
# ==========================================

def test_mic_interruption_watchdog(sample_rate, synthetic_silence, synthetic_normal_speech):
    detector = MicInterruptionDetector(sample_rate=sample_rate, interruption_timeout_sec=5.0)

    # 1. Normal audio stream is healthy
    status = detector.update(synthetic_normal_speech, wall_clock_time=100.0)
    assert status.is_healthy
    assert not status.interruption_flag

    # 2. 2 seconds of silence -> still within tolerance (not flagged yet)
    status = detector.update(synthetic_silence, wall_clock_time=101.0)
    status = detector.update(synthetic_silence, wall_clock_time=102.0)
    assert not status.interruption_flag

    # 3. Accumulated 6 seconds outage -> raises interruption flag
    for t_sec in range(103, 107):
        status = detector.update(synthetic_silence, wall_clock_time=float(t_sec))
    assert status.interruption_flag
    assert not status.is_healthy


# ==========================================
# 5. FR-3.4: Audio Cascade Engine Tests
# ==========================================

def test_cascade_engine_tier1_early_exit(sample_rate, synthetic_silence):
    engine = AudioCascadeEngine(sample_rate=sample_rate)
    decision = engine.process_window(synthetic_silence)
    assert isinstance(decision, CascadeDecision)
    assert decision.exit_stage == "tier1_discard"
    assert not decision.tier1_passed
    assert not decision.tier2_passed
    assert not decision.tier3_triggered
    assert decision.tier2_result is None
    # Tier 1 exit should be extremely fast (< 20 ms)
    assert decision.total_latency_ms < 25.0


def test_cascade_engine_tier2_early_exit(sample_rate, synthetic_normal_speech):
    engine = AudioCascadeEngine(sample_rate=sample_rate)
    decision = engine.process_window(synthetic_normal_speech)
    assert decision.exit_stage == "tier2_discard"
    assert decision.tier1_passed
    assert not decision.tier2_passed
    assert not decision.tier3_triggered
    assert decision.tier2_result is not None


def test_cascade_engine_tier3_trigger(sample_rate, synthetic_scream):
    engine = AudioCascadeEngine(sample_rate=sample_rate)
    decision = engine.process_window(synthetic_scream)
    assert decision.exit_stage == "tier3_triggered"
    assert decision.tier1_passed
    assert decision.tier2_passed
    assert decision.tier3_triggered
    assert "noise_reduction_ms" in decision.latencies_ms
    assert "tier1_vad_ms" in decision.latencies_ms
    assert "tier2_dsp_ms" in decision.latencies_ms
