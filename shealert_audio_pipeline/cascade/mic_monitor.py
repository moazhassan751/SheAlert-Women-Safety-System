"""SheAlert Microphone Interruption & Hardware Failure Monitor (Module 3, FR-3.5).

Tracks continuous audio feed health and raises a hardware failure flag to the
Module 5 Late Fusion engine if acoustic input is lost, muted, or disconnected
for 5 or more consecutive seconds.

Specification:
- FR-3.5: Mic interruption detection: raise flag to fusion engine if audio lost for >= 5 consecutive seconds.
- Interfaces with Module 5 to trigger sensor-only fallback (FR-2.5).
"""

from typing import NamedTuple, Optional
import time
import numpy as np


class MicHealthStatus(NamedTuple):
    """Status snapshot of microphone audio stream."""
    is_healthy: bool
    interruption_flag: bool
    consecutive_silent_seconds: float
    total_elapsed_seconds: float
    signal_rms: float


class MicInterruptionDetector:
    """Monitors incoming audio stream for hardware loss, permissions revocation, or disconnection."""

    def __init__(
        self,
        sample_rate: int = 16000,
        interruption_timeout_sec: float = 5.0,
        zero_energy_threshold: float = 1e-6,
    ):
        """Initializes the mic health monitor.
        
        Args:
            sample_rate: Sampling frequency in Hz (16000 Hz).
            interruption_timeout_sec: Maximum tolerated outage before raising flag (default: 5.0 s).
            zero_energy_threshold: Float RMS threshold below which audio is considered dead.
        """
        self.sample_rate = sample_rate
        self.interruption_timeout_sec = float(interruption_timeout_sec)
        self.zero_energy_threshold = float(zero_energy_threshold)

        self.consecutive_silent_samples: int = 0
        self.total_samples_processed: int = 0
        self.last_healthy_timestamp: Optional[float] = None
        self.interruption_flag: bool = False

    def reset(self):
        """Resets the health monitor state."""
        self.consecutive_silent_samples = 0
        self.total_samples_processed = 0
        self.last_healthy_timestamp = None
        self.interruption_flag = False

    def update(self, waveform: np.ndarray, wall_clock_time: Optional[float] = None) -> MicHealthStatus:
        """Processes an incoming audio chunk and updates health status.
        
        Args:
            waveform: 1D numpy array of audio samples (float32 or int16).
            wall_clock_time: Optional explicit timestamp (seconds). Uses time.monotonic() if None.
            
        Returns:
            MicHealthStatus with current stream integrity flags.
        """
        now = wall_clock_time if wall_clock_time is not None else time.monotonic()
        if self.last_healthy_timestamp is None:
            self.last_healthy_timestamp = now

        num_samples = len(waveform)
        self.total_samples_processed += num_samples

        if num_samples == 0:
            rms = 0.0
            is_dead = True
        else:
            if waveform.dtype == np.int16:
                y = waveform.astype(np.float32) / 32768.0
            else:
                y = waveform.astype(np.float32)
            rms = float(np.sqrt(np.mean(y ** 2)))
            is_dead = bool(rms < self.zero_energy_threshold)

        chunk_duration = float(num_samples / self.sample_rate)

        if is_dead:
            self.consecutive_silent_samples += num_samples
        else:
            self.consecutive_silent_samples = 0
            self.last_healthy_timestamp = now

        consecutive_silent_sec = float(self.consecutive_silent_samples / self.sample_rate)
        time_since_healthy = float(now - self.last_healthy_timestamp)
        effective_outage_sec = max(consecutive_silent_sec, time_since_healthy)

        self.interruption_flag = bool(effective_outage_sec >= self.interruption_timeout_sec)
        is_healthy = not self.interruption_flag

        return MicHealthStatus(
            is_healthy=is_healthy,
            interruption_flag=self.interruption_flag,
            consecutive_silent_seconds=effective_outage_sec,
            total_elapsed_seconds=float(self.total_samples_processed / self.sample_rate),
            signal_rms=rms,
        )
