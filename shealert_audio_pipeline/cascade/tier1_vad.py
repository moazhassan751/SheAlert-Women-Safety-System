"""SheAlert Cascaded Voice Activity Detector (Module 3, Tier 1, FR-3.2).

Applies WebRTC VAD and an RMS energy floor to detect human voice activity.
Buffers without detected speech are discarded immediately at milliwatt budget,
preventing costly upstream downstream DSP and neural inference.

Specification:
- FR-3.2: WebRTC VAD + RMS energy floor. Voice absent -> Low-Power Idle / Discard.
- Operates on 16 kHz audio (16-bit PCM chunks or normalized float32).
"""

from typing import List, Dict, Any, NamedTuple
import numpy as np
import webrtcvad


class VADResult(NamedTuple):
    """Structured result returned by Tier 1 VAD evaluation."""
    is_speech: bool
    speech_ratio: float
    rms_energy: float
    total_frames: int
    voiced_frames: int


class Tier1VAD:
    """Tier 1 Voice Activity Detector using WebRTC VAD and an RMS energy floor.
    
    Frames the audio into 30ms segments, executes the WebRTC VAD C engine on each,
    and checks whether overall speech activity and RMS exceed operational thresholds.
    """

    def __init__(
        self,
        aggressiveness: int = 2,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        min_speech_ratio: float = 0.15,
        min_rms_threshold: float = 0.005,
    ):
        """Initializes the Tier 1 VAD.
        
        Args:
            aggressiveness: WebRTC VAD aggressiveness mode (0, 1, 2, or 3).
                            0 is least aggressive (more false speech),
                            3 is most aggressive (filters most noise).
                            Default 2 is balanced for mobile environments.
            sample_rate: Audio sampling rate in Hz (16000 Hz standard).
            frame_duration_ms: Frame length in ms (10, 20, or 30 ms). Default 30 ms.
            min_speech_ratio: Fraction of voiced frames required to declare speech present.
            min_rms_threshold: Minimum normalized float RMS energy to consider non-silent.
        """
        if aggressiveness not in (0, 1, 2, 3):
            raise ValueError(f"VAD aggressiveness must be 0, 1, 2, or 3; got {aggressiveness}")
        if frame_duration_ms not in (10, 20, 30):
            raise ValueError(f"Frame duration must be 10, 20, or 30 ms; got {frame_duration_ms}")

        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.min_speech_ratio = float(min_speech_ratio)
        self.min_rms_threshold = float(min_rms_threshold)

    def evaluate(self, waveform: np.ndarray) -> VADResult:
        """Evaluates whether an audio waveform contains valid voice activity.
        
        Args:
            waveform: 1D numpy array of float32 samples in [-1.0, 1.0] or int16 samples.
            
        Returns:
            VADResult containing detection decision, speech ratio, and RMS energy.
        """
        if len(waveform) == 0:
            return VADResult(
                is_speech=False,
                speech_ratio=0.0,
                rms_energy=0.0,
                total_frames=0,
                voiced_frames=0,
            )

        # Convert to float32 for RMS calculation
        if waveform.dtype == np.int16:
            waveform_float = waveform.astype(np.float32) / 32768.0
            waveform_pcm = waveform
        else:
            waveform_float = waveform.astype(np.float32)
            # Clip and convert to 16-bit PCM for WebRTC VAD
            clipped = np.clip(waveform_float, -1.0, 1.0)
            waveform_pcm = (clipped * 32767.0).astype(np.int16)

        rms_energy = float(np.sqrt(np.mean(waveform_float ** 2)))

        # If below RMS silence floor, discard immediately
        if rms_energy < self.min_rms_threshold:
            return VADResult(
                is_speech=False,
                speech_ratio=0.0,
                rms_energy=rms_energy,
                total_frames=0,
                voiced_frames=0,
            )

        # Frame-by-frame VAD check
        total_samples = len(waveform_pcm)
        num_frames = total_samples // self.frame_size

        if num_frames == 0:
            # Shorter than one frame; pad to frame_size
            padded_pcm = np.pad(waveform_pcm, (0, self.frame_size - total_samples))
            is_voiced = self.vad.is_speech(padded_pcm.tobytes(), self.sample_rate)
            speech_ratio = 1.0 if is_voiced else 0.0
            return VADResult(
                is_speech=(is_voiced and rms_energy >= self.min_rms_threshold),
                speech_ratio=speech_ratio,
                rms_energy=rms_energy,
                total_frames=1,
                voiced_frames=1 if is_voiced else 0,
            )

        voiced_count = 0
        for i in range(num_frames):
            frame = waveform_pcm[i * self.frame_size : (i + 1) * self.frame_size]
            if self.vad.is_speech(frame.tobytes(), self.sample_rate):
                voiced_count += 1

        speech_ratio = float(voiced_count / num_frames)
        is_speech = (speech_ratio >= self.min_speech_ratio) and (rms_energy >= self.min_rms_threshold)

        return VADResult(
            is_speech=is_speech,
            speech_ratio=speech_ratio,
            rms_energy=rms_energy,
            total_frames=num_frames,
            voiced_frames=voiced_count,
        )

    def __call__(self, waveform: np.ndarray) -> bool:
        """Callable convenience wrapper returning boolean voice activity decision."""
        return self.evaluate(waveform).is_speech
