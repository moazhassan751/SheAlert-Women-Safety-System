"""SheAlert Lightweight Rule-Based DSP Anomalous Audio Filter (Module 3, Tier 2, FR-3.3).

Executes digital signal processing checks on the noise-cancelled speech chunk:
1. RMS Amplitude: High acoustic volume (> 8,000 in 16-bit scale, or > 0.2441 in float scale).
2. Fundamental Pitch (f0): High fundamental vocal frequency (> 300 Hz, indicative of screaming/shrieking).
3. Zero-Crossing Rate (ZCR): High-frequency turbulence / friction (> 0.3).

Specification:
- FR-3.3: RMS > 8,000, Pitch > 300 Hz, ZCR > 0.3. At least 2 of 3 rules must pass.
- Discards standard conversational Urdu speech with zero neural inference cost.
"""

from typing import NamedTuple, List, Tuple
import numpy as np


class Tier2Result(NamedTuple):
    """Structured result returned by Tier 2 rule filter evaluation."""
    passed: bool
    rules_matched: int
    rms_value: float
    pitch_hz: float
    zcr_value: float
    rms_passed: bool
    pitch_passed: bool
    zcr_passed: bool
    matched_rule_names: List[str]


class Tier2RuleFilter:
    """Tier 2 rule-based screamer/stress detector using RMS, Pitch, and ZCR.
    
    Evaluates acoustic dynamics against fixed safety thresholds. Discards normal
    conversational speech before invoking heavyweight neural networks.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        rms_threshold_16bit: float = 8000.0,
        pitch_threshold_hz: float = 300.0,
        zcr_threshold: float = 0.3,
        min_rules_to_pass: int = 2,
        min_f0_search: float = 80.0,
        max_f0_search: float = 1200.0,
    ):
        """Initializes the Tier 2 rule filter.
        
        Args:
            sample_rate: Audio sampling frequency in Hz (default: 16000).
            rms_threshold_16bit: RMS threshold in 16-bit PCM scale (FR-3.3 specifies > 8,000).
            pitch_threshold_hz: Fundamental pitch threshold in Hz (FR-3.3 specifies > 300 Hz).
            zcr_threshold: Zero-crossing rate threshold (FR-3.3 specifies > 0.3).
            min_rules_to_pass: Minimum number of rules that must pass (FR-3.3 specifies 2 of 3).
            min_f0_search: Minimum pitch frequency bound for autocorrelation search (80 Hz).
            max_f0_search: Maximum pitch frequency bound for autocorrelation search (1200 Hz).
        """
        self.sample_rate = sample_rate
        self.rms_threshold_16bit = float(rms_threshold_16bit)
        self.rms_threshold_float = float(rms_threshold_16bit / 32768.0)
        self.pitch_threshold_hz = float(pitch_threshold_hz)
        self.zcr_threshold = float(zcr_threshold)
        self.min_rules_to_pass = int(min_rules_to_pass)
        self.min_f0_search = float(min_f0_search)
        self.max_f0_search = float(max_f0_search)

    def compute_rms(self, waveform: np.ndarray) -> float:
        """Computes the root-mean-square amplitude in 16-bit integer scale."""
        if len(waveform) == 0:
            return 0.0
        if waveform.dtype == np.int16:
            y = waveform.astype(np.float64)
            return float(np.sqrt(np.mean(y ** 2)))
        else:
            # float32 scale [-1, 1]
            y = waveform.astype(np.float64)
            rms_float = float(np.sqrt(np.mean(y ** 2)))
            return float(rms_float * 32768.0)

    def compute_zcr(self, waveform: np.ndarray) -> float:
        """Computes the normalized Zero-Crossing Rate."""
        if len(waveform) < 2:
            return 0.0
        signs = np.sign(waveform)
        # Handle zero samples cleanly
        signs[signs == 0] = 1
        diff = np.diff(signs)
        crossings = np.count_nonzero(diff)
        return float(crossings / (2.0 * (len(waveform) - 1)))

    def estimate_pitch(self, waveform: np.ndarray) -> float:
        """Estimates dominant fundamental pitch (f0) in Hz via fast autocorrelation.
        
        Extracts representative high-energy frames and finds prominent autocorrelation peaks.
        Returns 0.0 if unvoiced or below periodicity threshold.
        """
        if len(waveform) < 256:
            return 0.0

        if waveform.dtype == np.int16:
            y = waveform.astype(np.float32) / 32768.0
        else:
            y = waveform.astype(np.float32)

        # Select the highest-energy 40ms frame (640 samples) to evaluate pitch
        frame_len = min(len(y), 1024)
        if len(y) > frame_len:
            hop = frame_len // 2
            num_hops = (len(y) - frame_len) // hop + 1
            best_energy = -1.0
            best_start = 0
            for i in range(num_hops):
                start = i * hop
                energy = float(np.sum(y[start : start + frame_len] ** 2))
                if energy > best_energy:
                    best_energy = energy
                    best_start = start
            frame = y[best_start : best_start + frame_len]
        else:
            frame = y

        # Apply Hann window to remove boundary discontinuity
        w = np.hanning(len(frame))
        frame_windowed = (frame - np.mean(frame)) * w

        # Fast FFT-based Autocorrelation
        n_fft = 2048
        F = np.fft.rfft(frame_windowed, n_fft)
        acorr = np.fft.irfft(np.abs(F) ** 2)

        min_lag = int(self.sample_rate / self.max_f0_search)  # ~13 samples
        max_lag = int(self.sample_rate / self.min_f0_search)  # ~200 samples

        if acorr[0] <= 1e-9:
            return 0.0

        acorr_norm = acorr[: max_lag + 2] / acorr[0]

        # Detect prominent local peaks within the pitch range
        peaks: List[Tuple[int, float]] = []
        for lag in range(min_lag, min(max_lag, len(acorr_norm) - 1)):
            if acorr_norm[lag] > acorr_norm[lag - 1] and acorr_norm[lag] > acorr_norm[lag + 1]:
                if acorr_norm[lag] > 0.30:  # Voicing periodicity threshold
                    peaks.append((lag, float(acorr_norm[lag])))

        if not peaks:
            return 0.0

        # Select the highest prominent peak
        best_lag, _ = max(peaks, key=lambda x: x[1])
        pitch = float(self.sample_rate / best_lag)
        return pitch

    def evaluate(self, waveform: np.ndarray) -> Tier2Result:
        """Evaluates waveform against the 3 rules and returns the decision.
        
        Args:
            waveform: 1D numpy array of audio samples (float32 or int16).
            
        Returns:
            Tier2Result with metrics and 2-of-3 voting outcome.
        """
        rms_val = self.compute_rms(waveform)
        zcr_val = self.compute_zcr(waveform)
        pitch_val = self.estimate_pitch(waveform)

        rms_passed = bool(rms_val > self.rms_threshold_16bit)
        pitch_passed = bool(pitch_val > self.pitch_threshold_hz)
        zcr_passed = bool(zcr_val > self.zcr_threshold)

        matched_rules: List[str] = []
        if rms_passed:
            matched_rules.append("RMS_HIGH")
        if pitch_passed:
            matched_rules.append("PITCH_HIGH")
        if zcr_passed:
            matched_rules.append("ZCR_HIGH")

        rules_count = len(matched_rules)
        passed = bool(rules_count >= self.min_rules_to_pass)

        return Tier2Result(
            passed=passed,
            rules_matched=rules_count,
            rms_value=rms_val,
            pitch_hz=pitch_val,
            zcr_value=zcr_val,
            rms_passed=rms_passed,
            pitch_passed=pitch_passed,
            zcr_passed=zcr_passed,
            matched_rule_names=matched_rules,
        )

    def __call__(self, waveform: np.ndarray) -> bool:
        """Callable convenience wrapper returning boolean pass decision."""
        return self.evaluate(waveform).passed
