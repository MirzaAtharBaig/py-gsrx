"""Power spectral density and spectrogram generation.

Ports: generateSpectra.m (lines 1-52)

MATLAB generateSpectra.m uses:
    - pwelch() for PSD estimation
    - spectrogram() for time-frequency visualization
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sp_signal

logger = logging.getLogger("py_gsrx.rf.spectra")


def generate_psd(
    iq_samples: NDArray[np.complexfloating],
    fs_hz: float,
    nfft: int = 4096,
    window: str = "hann",
    overlap_frac: float = 0.5,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Power Spectral Density via Welch's method.

    MATLAB: generateSpectra.m lines 15-25
        [pxx, f] = pwelch(data, hanning(nfft), nfft/2, nfft, fs, 'centered');

    Args:
        iq_samples: Complex I/Q samples.
        fs_hz: Sampling frequency in Hz.
        nfft: FFT length for Welch segments.
        window: Window function name.
        overlap_frac: Fractional overlap between segments.

    Returns:
        (frequencies_hz, psd_dB) tuple. Frequencies are centered (DC at middle).
    """
    noverlap = int(nfft * overlap_frac)
    win = sp_signal.get_window(window, nfft)

    freqs, pxx = sp_signal.welch(
        iq_samples,
        fs=fs_hz,
        window=win,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        scaling="density",
    )

    # Center the spectrum (shift DC to middle) — matches MATLAB 'centered' flag
    freqs = np.fft.fftshift(freqs)
    pxx = np.fft.fftshift(pxx)

    # Convert to dB
    psd_dB = 10.0 * np.log10(pxx + 1e-20)

    logger.debug("PSD computed: %d bins, freq range [%.3f, %.3f] MHz",
                 len(freqs), freqs[0] / 1e6, freqs[-1] / 1e6)

    return freqs, psd_dB


def generate_spectrogram(
    iq_samples: NDArray[np.complexfloating],
    fs_hz: float,
    nfft: int = 256,
    window: str = "hann",
    overlap_frac: float = 0.75,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute time-frequency spectrogram.

    MATLAB: generateSpectra.m lines 30-45
        [S, F, T] = spectrogram(data, hanning(nfft), ..., fs);

    Returns:
        (frequencies_hz, times_s, spectrogram_dB) tuple.
    """
    noverlap = int(nfft * overlap_frac)
    win = sp_signal.get_window(window, nfft)

    freqs, times, sxx = sp_signal.spectrogram(
        iq_samples,
        fs=fs_hz,
        window=win,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        mode="psd",
    )

    # Center frequencies
    freqs = np.fft.fftshift(freqs)
    sxx = np.fft.fftshift(sxx, axes=0)

    sxx_dB = 10.0 * np.log10(sxx + 1e-20)

    return freqs, times, sxx_dB