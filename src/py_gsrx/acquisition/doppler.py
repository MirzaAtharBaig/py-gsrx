"""Doppler frequency grid generation.

MATLAB: searchFreqCodePhase.m lines 15-30
    dopplerSearchRange = settings.dopplerSearchRange;  % e.g., 10000 Hz
    dopplerBinSpacing = 1 / (coherentIntegrationTime); % e.g., 1000 Hz for 1ms
    numDopplerBins = 2 * dopplerSearchRange / dopplerBinSpacing + 1;
    dopplerFreqs = -dopplerSearchRange : dopplerBinSpacing : dopplerSearchRange;
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DopplerGrid:
    """Doppler frequency search grid.

    Attributes:
        freqs_hz: Array of Doppler frequency hypotheses (Hz).
        bin_spacing_hz: Spacing between adjacent Doppler bins.
        search_range_hz: Maximum |Doppler| searched.
        num_bins: Total number of frequency bins.
    """
    freqs_hz: NDArray[np.float64]
    bin_spacing_hz: float
    search_range_hz: float
    num_bins: int

    @classmethod
    def create(
        cls,
        search_range_hz: float = 10000.0,
        coherent_integration_ms: float = 1.0,
        bin_spacing_override: float | None = None,
    ) -> "DopplerGrid":
        """Create Doppler grid from acquisition parameters.

        MATLAB: searchFreqCodePhase.m
            dopplerBinSpacing = 1 / cohIntTime;  % [Hz]
            For 1ms integration: spacing = 1000 Hz
            For 2ms integration: spacing = 500 Hz

        Args:
            search_range_hz: ±Doppler search range.
                GPS L1 C/A: ±10 kHz (covers ±5 kHz satellite + ±5 kHz receiver)
                GLONASS L1: ±15 kHz (wider due to FDMA uncertainty)
            coherent_integration_ms: Coherent integration time.
            bin_spacing_override: Override automatic spacing.
        """
        coh_int_s = coherent_integration_ms / 1000.0

        if bin_spacing_override is not None:
            spacing = bin_spacing_override
        else:
            # MATLAB: dopplerBinSpacing = 1 / coherentIntegrationTime
            spacing = 1.0 / coh_int_s

        freqs = np.arange(
            -search_range_hz,
            search_range_hz + spacing / 2,
            spacing,
            dtype=np.float64,
        )

        return cls(
            freqs_hz=freqs,
            bin_spacing_hz=spacing,
            search_range_hz=search_range_hz,
            num_bins=len(freqs),
        )

    def carrier_wipeoff(
        self,
        num_samples: int,
        fs_hz: float,
        doppler_idx: int,
    ) -> NDArray[np.complexfloating]:
        """Generate complex carrier wipe-off signal for a Doppler bin.

        MATLAB: searchFreqCodePhase.m line 45
            carrier = exp(-1i * 2 * pi * dopplerFreq(dopplerBin) * t);

        Args:
            num_samples: Number of samples in coherent interval.
            fs_hz: Sampling frequency.
            doppler_idx: Index into self.freqs_hz.

        Returns:
            Complex exponential of shape (num_samples,).
        """
        f_doppler = self.freqs_hz[doppler_idx]
        t = np.arange(num_samples, dtype=np.float64) / fs_hz
        return np.exp(-1j * 2.0 * np.pi * f_doppler * t).astype(np.complex64)