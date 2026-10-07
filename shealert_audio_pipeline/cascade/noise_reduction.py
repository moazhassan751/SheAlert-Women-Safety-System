"""SheAlert Spectral Noise Reduction Pre-Processing Engine (Module 3, FR-3.0).

Implements fast spectral subtraction and Wiener filtering to suppress stationary
background noise (traffic, HVAC, stationary crowd hum) prior to VAD and feature extraction.

Specification:
- FR-3.0: Spectral subtraction + Wiener filter, CPU only, O(N log N) per frame.
- Operates on 16 kHz mono float32 waveforms (scale [-1.0, 1.0]).
"""

from typing import Optional, Tuple
import numpy as np
from scipy.signal import stft, istft


class SpectralNoiseReducer:
    """Pre-processing engine for stationary acoustic noise suppression.
    
    Applies Short-Time Fourier Transform (STFT), noise power spectrum density (PSD)
    estimation over initial low-energy frames, over-subtraction with a spectral floor,
    and Wiener smoothing before inverse STFT synthesis.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        alpha: float = 1.5,
        beta: float = 0.02,
        noise_init_frames: int = 6,
    ):
        """Initializes the spectral noise reducer.
        
        Args:
            sample_rate: Sampling frequency in Hz (default: 16,000 Hz).
            n_fft: FFT window size (512 samples = 32 ms at 16 kHz).
            hop_length: Frame hop size (256 samples = 16 ms at 16 kHz, 50% overlap).
            alpha: Over-subtraction factor to reduce residual noise peaks.
            beta: Spectral floor factor to prevent musical noise artifacts.
            noise_init_frames: Number of initial frames to estimate stationary noise PSD.
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.noise_init_frames = noise_init_frames

    def reduce_noise(
        self,
        waveform: np.ndarray,
        noise_profile: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Applies spectral subtraction and Wiener filtering to an audio waveform.
        
        Args:
            waveform: 1D numpy array of float32 audio samples in [-1.0, 1.0].
            noise_profile: Optional pre-estimated noise PSD (freq_bins, 1). If None,
                           estimated from initial frames or lowest-energy frames.
                           
        Returns:
            Tuple of (cleaned_waveform, estimated_noise_psd).
        """
        if len(waveform) < self.n_fft:
            # Waveform too short for STFT; return unmodified
            return waveform.astype(np.float32), np.zeros((self.n_fft // 2 + 1, 1), dtype=np.float32)

        # 1. Compute STFT
        f, t_pts, Zxx = stft(
            waveform,
            fs=self.sample_rate,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            boundary="zeros",
        )
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)

        # 2. Estimate Noise Power Spectral Density
        if noise_profile is not None:
            noise_psd = noise_profile
        else:
            # Estimate noise from the lowest 20% energy frames (stationary background floor)
            # This prevents loud transient distress events from being misidentified as background noise.
            frame_energies = np.sum(mag ** 2, axis=0)
            num_frames = mag.shape[1]
            k = max(2, int(0.20 * num_frames))
            sorted_indices = np.argsort(frame_energies)
            noise_psd = np.mean(mag[:, sorted_indices[:k]] ** 2, axis=1, keepdims=True)

        # 3. Spectral Subtraction with Spectral Floor
        signal_psd = mag ** 2
        subtracted_psd = signal_psd - self.alpha * noise_psd
        floor_psd = self.beta * signal_psd
        cleaned_psd = np.maximum(subtracted_psd, floor_psd)

        # 4. Wiener Filter Gain Smoothing
        # Gain H = PSD_clean / (PSD_clean + PSD_noise)
        snr_post = cleaned_psd / (noise_psd + 1e-10)
        wiener_gain = snr_post / (snr_post + 1.0)
        final_mag = wiener_gain * mag

        # 5. Inverse STFT Reconstruction
        Z_clean = final_mag * np.exp(1j * phase)
        _, y_clean = istft(
            Z_clean,
            fs=self.sample_rate,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            boundary=True,
        )

        # Ensure exact original length
        if len(y_clean) > len(waveform):
            y_clean = y_clean[:len(waveform)]
        elif len(y_clean) < len(waveform):
            y_clean = np.pad(y_clean, (0, len(waveform) - len(y_clean)))

        return y_clean.astype(np.float32), noise_psd.astype(np.float32)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        """Callable convenience wrapper returning cleaned waveform."""
        cleaned, _ = self.reduce_noise(waveform)
        return cleaned
