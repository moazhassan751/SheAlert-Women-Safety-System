"""SheAlert 3-Tier Cascaded Audio Pipeline Engine (Module 3 & 4 Integration).

Coordinates the multi-tier battery-saving cascade:
- FR-3.0: Spectral subtraction & Wiener noise reduction pre-processing.
- FR-3.2: Tier 1 WebRTC VAD + RMS floor (voice presence gate).
- FR-3.3: Tier 2 DSP rule-based screamer/stress detector (anomalous energy gate).
- FR-3.4: Tier 3 YAMNet inference trigger (only invoked when Tier 1 & 2 pass).
- FR-3.5: Microphone hardware interruption watchdog.

Early-Exit Design:
By discarding ambient silence at Tier 1 and normal conversational speech at Tier 2,
the phone's battery is protected from continuous heavyweight deep learning inference.
"""

from typing import Optional, Dict, Any, NamedTuple
import time
import numpy as np

from .noise_reduction import SpectralNoiseReducer
from .tier1_vad import Tier1VAD, VADResult
from .tier2_rules import Tier2RuleFilter, Tier2Result
from .mic_monitor import MicInterruptionDetector, MicHealthStatus


class CascadeDecision(NamedTuple):
    """Full decision output and timing diagnostic for an audio window."""
    exit_stage: str  # "tier1_discard", "tier2_discard", or "tier3_triggered"
    tier1_passed: bool
    tier2_passed: bool
    tier3_triggered: bool
    mic_interrupted: bool
    vad_result: VADResult
    tier2_result: Optional[Tier2Result]
    tier3_threat_score: Optional[float]
    latencies_ms: Dict[str, float]
    total_latency_ms: float


class AudioCascadeEngine:
    """Integrated 3-tier cascaded audio safety processing engine."""

    def __init__(
        self,
        sample_rate: int = 16000,
        enable_noise_reduction: bool = True,
        vad_aggressiveness: int = 2,
        vad_min_speech_ratio: float = 0.15,
        vad_min_rms: float = 0.005,
        tier2_min_rules: int = 2,
        mic_timeout_sec: float = 5.0,
        yamnet_classifier: Optional[Any] = None,
    ):
        """Initializes the cascaded audio safety pipeline.
        
        Args:
            sample_rate: Audio sampling frequency in Hz (16000 Hz).
            enable_noise_reduction: Whether to apply FR-3.0 noise reduction.
            vad_aggressiveness: WebRTC VAD mode (0, 1, 2, or 3).
            vad_min_speech_ratio: Minimum ratio of voiced frames for Tier 1.
            vad_min_rms: Minimum normalized RMS for Tier 1.
            tier2_min_rules: Number of DSP rules required to pass Tier 2 (default: 2 of 3).
            mic_timeout_sec: Maximum consecutive silence seconds before raising mic flag.
            yamnet_classifier: Optional callable or EndToEndYAMNetClassifier for Tier 3.
        """
        self.sample_rate = sample_rate
        self.enable_noise_reduction = enable_noise_reduction

        self.noise_reducer = SpectralNoiseReducer(sample_rate=sample_rate)
        self.tier1_vad = Tier1VAD(
            aggressiveness=vad_aggressiveness,
            sample_rate=sample_rate,
            min_speech_ratio=vad_min_speech_ratio,
            min_rms_threshold=vad_min_rms,
        )
        self.tier2_rules = Tier2RuleFilter(
            sample_rate=sample_rate,
            min_rules_to_pass=tier2_min_rules,
        )
        self.mic_monitor = MicInterruptionDetector(
            sample_rate=sample_rate,
            interruption_timeout_sec=mic_timeout_sec,
        )
        self.yamnet_classifier = yamnet_classifier

    def process_window(
        self,
        waveform: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> CascadeDecision:
        """Processes an audio buffer through the 3-tier cascade.
        
        Args:
            waveform: 1D numpy array of audio samples (float32 [-1, 1] or int16).
            timestamp: Optional wall-clock timestamp in seconds.
            
        Returns:
            CascadeDecision with stage exit, flags, intermediate results, and latencies.
        """
        latencies: Dict[str, float] = {}
        t_start = time.perf_counter()

        # Step 0: Monitor Microphone Stream Health (FR-3.5)
        mic_status = self.mic_monitor.update(waveform, wall_clock_time=timestamp)

        # Normalize waveform to float32 [-1.0, 1.0]
        if waveform.dtype == np.int16:
            y_float = waveform.astype(np.float32) / 32768.0
        else:
            y_float = waveform.astype(np.float32)

        # Step 1: Pre-processing & Noise Reduction (FR-3.0)
        if self.enable_noise_reduction:
            t0 = time.perf_counter()
            y_clean, _ = self.noise_reducer.reduce_noise(y_float)
            latencies["noise_reduction_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            y_clean = y_float
            latencies["noise_reduction_ms"] = 0.0

        # Step 2: Tier 1 WebRTC VAD + RMS Floor (FR-3.2)
        t0 = time.perf_counter()
        vad_res = self.tier1_vad.evaluate(y_clean)
        latencies["tier1_vad_ms"] = (time.perf_counter() - t0) * 1000.0

        if not vad_res.is_speech:
            # Voice Absent: Low-Power Idle early exit
            total_lat = (time.perf_counter() - t_start) * 1000.0
            return CascadeDecision(
                exit_stage="tier1_discard",
                tier1_passed=False,
                tier2_passed=False,
                tier3_triggered=False,
                mic_interrupted=mic_status.interruption_flag,
                vad_result=vad_res,
                tier2_result=None,
                tier3_threat_score=None,
                latencies_ms=latencies,
                total_latency_ms=total_lat,
            )

        # Step 3: Tier 2 Lightweight DSP Rule-Based Filter (FR-3.3)
        t0 = time.perf_counter()
        t2_res = self.tier2_rules.evaluate(y_clean)
        latencies["tier2_dsp_ms"] = (time.perf_counter() - t0) * 1000.0

        if not t2_res.passed:
            # Normal Speech: Early exit, discard window
            total_lat = (time.perf_counter() - t_start) * 1000.0
            return CascadeDecision(
                exit_stage="tier2_discard",
                tier1_passed=True,
                tier2_passed=False,
                tier3_triggered=False,
                mic_interrupted=mic_status.interruption_flag,
                vad_result=vad_res,
                tier2_result=t2_res,
                tier3_threat_score=None,
                latencies_ms=latencies,
                total_latency_ms=total_lat,
            )

        # Step 4: Tier 3 YAMNet Trigger (FR-3.4)
        tier3_threat = None
        if self.yamnet_classifier is not None:
            t0 = time.perf_counter()
            try:
                preds = self.yamnet_classifier(y_clean)
                if isinstance(preds, dict) and "probabilities" in preds:
                    probs = preds["probabilities"].numpy()
                    # threat = Distress (idx 0) + Aggression (idx 1)
                    tier3_threat = float(probs[0] + probs[1])
                elif hasattr(preds, "numpy"):
                    probs = preds.numpy()
                    tier3_threat = float(probs[0] + probs[1])
            except Exception as e:
                print(f"Tier 3 execution warning: {e}")
            latencies["tier3_yamnet_ms"] = (time.perf_counter() - t0) * 1000.0

        total_lat = (time.perf_counter() - t_start) * 1000.0
        return CascadeDecision(
            exit_stage="tier3_triggered",
            tier1_passed=True,
            tier2_passed=True,
            tier3_triggered=True,
            mic_interrupted=mic_status.interruption_flag,
            vad_result=vad_res,
            tier2_result=t2_res,
            tier3_threat_score=tier3_threat,
            latencies_ms=latencies,
            total_latency_ms=total_lat,
        )
