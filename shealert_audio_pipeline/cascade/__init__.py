"""SheAlert Module 3 Cascaded Audio Pipeline Package.

Provides production-grade implementations of:
- FR-3.0: SpectralNoiseReducer (Spectral Subtraction + Wiener Filter)
- FR-3.2: Tier1VAD (WebRTC Voice Activity Detector + RMS Energy Floor)
- FR-3.3: Tier2RuleFilter (Lightweight DSP Rule-Based Filter: RMS, Pitch, ZCR)
- FR-3.4: AudioCascadeEngine (Multi-Tier Early-Exit Orchestrator)
- FR-3.5: MicInterruptionDetector (Acoustic Stream Health & Interruption Watchdog)
"""

from .noise_reduction import SpectralNoiseReducer
from .tier1_vad import Tier1VAD, VADResult
from .tier2_rules import Tier2RuleFilter, Tier2Result
from .mic_monitor import MicInterruptionDetector, MicHealthStatus
from .cascade_engine import AudioCascadeEngine, CascadeDecision

__all__ = [
    "SpectralNoiseReducer",
    "Tier1VAD",
    "VADResult",
    "Tier2RuleFilter",
    "Tier2Result",
    "MicInterruptionDetector",
    "MicHealthStatus",
    "AudioCascadeEngine",
    "CascadeDecision",
]
