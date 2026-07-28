"""Parallel Code Phase Search (PCPS) acquisition algorithm.

MATLAB source: searchFreqCodePhase.m (lines 1-120)

Algorithm (Borre et al., "A Software-Defined GPS and Galileo Receiver", Ch. 5):
    For each Doppler frequency hypothesis f_d:
        1. Generate carrier wipe-off: c[n] = exp(-j2π f_d n/fs)
        2. Multiply input signal by carrier: x[n] = r[n] × c[n]
        3. FFT of carrier-wiped signal: X[k] = FFT{x[n]}
        4. Multiply by conjugate FFT of local code: Y[k] = X[k] × conj(C[k])
        5. IFFT to get correlation: R[τ] = IFFT{Y[k]}
        6. Compute power: P[τ] = |R[τ]|²
    Non-coherent integration:
        P_acc[τ] = Σ_{m=1}^{M} P_m[τ]  (sum over M coherent intervals)
    Peak detection:
        Find max(P_acc), compute S/N metric

FFT backend: scipy.fft (default), with hooks for pyfftw / cupy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft

from .doppler import DopplerGrid

logger = logging.getLogger("py_gsrx.acq.pcps")


# --- FFT Backend Abstraction ---

class FFTBackend(Protocol):
    """Protocol for swappable FFT implementations."""
    def fft(self, x: NDArray, n: int) -> NDArray: ...
    def ifft(self, x: NDArray, n: int) -> NDArray: ...
    def name(self) -> str: ...


class ScipyFFTBackend:
    """Default FFT backend using scipy.fft (pocketfft)."""

    def fft(self, x: NDArray, n: int) -> NDArray:
        return sp_fft.fft(x, n=n, workers=-1)

    def ifft(self, x: NDArray, n: int) -> NDArray:
        return sp_fft.ifft(x, n=n, workers=-1)

    def name(self) -> str:
        return "scipy.fft"


class PyFFTWBackend:
    """High-performance FFT via pyfftw (requires: pip install pyfftw)."""

    def __init__(self):
        try:
            import pyfftw
            self._pyfftw = pyfftw
            pyfftw.interfaces.cache.enable()
        except ImportError:
            raise ImportError("pyfftw not installed. pip install pyfftw")

    def fft(self, x: NDArray, n: int) -> NDArray:
        return self._pyfftw.interfaces.numpy_fft.fft(x, n=n)

    def ifft(self, x: NDArray, n: int) -> NDArray:
        return self._pyfftw.interfaces.numpy_fft.ifft(x, n=n)

    def name(self) -> str:
        return "pyfftw"


class CuPyFFTBackend:
    """GPU-accelerated FFT via CuPy (requires: pip install cupy)."""

    def __init__(self):
        try:
            import cupy as cp
            self._cp = cp
        except ImportError:
            raise ImportError("cupy not installed. pip install cupy-cuda12x")

    def fft(self, x: NDArray, n: int) -> NDArray:
        x_gpu = self._cp.asarray(x)
        return self._cp.asnumpy(self._cp.fft.fft(x_gpu, n=n))

    def ifft(self, x: NDArray, n: int) -> NDArray:
        x_gpu = self._cp.asarray(x)
        return self._cp.asnumpy(self._cp.fft.ifft(x_gpu, n=n))

    def name(self) -> str:
        return "cupy"


def get_fft_backend(backend: str = "scipy") -> FFTBackend:
    """Factory for FFT backend selection.

    Args:
        backend: One of "scipy", "pyfftw", "cupy".
    """
    backends = {
        "scipy": ScipyFFTBackend,
        "pyfftw": PyFFTWBackend,
        "cupy": CuPyFFTBackend,
    }
    if backend not in backends:
        raise ValueError(f"Unknown FFT backend: {backend}. Choose from {list(backends)}")
    return backends[backend]()


# --- PCPS Core ---

@dataclass
class PCPSResult:
    """Result of PCPS acquisition for one satellite."""
    prn: int
    acquired: bool
    peak_power: float
    noise_floor: float
    sn_ratio: float           # S/N or S/(N+1) metric
    code_phase_samples: int   # Code phase at peak (in samples)
    code_phase_chips: float   # Code phase in chips
    doppler_hz: float         # Doppler frequency at peak
    doppler_bin_idx: int
    acquisition_surface: NDArray[np.float64]  # Shape: (num_doppler, num_code_phases)
    peak_doppler_idx: int
    peak_code_idx: int


@dataclass
class PCPSAcquisition:
    """Parallel Code Phase Search acquisition engine.

    MATLAB: searchFreqCodePhase.m

    Configuration mirrors MATLAB settings:
        settings.acqIntegrationTime  -> coherent_integration_ms
        settings.acqNonCohIntNumber  -> num_noncoherent
        settings.dopplerSearchRange  -> doppler_grid.search_range_hz
        settings.acqThreshold        -> detection_threshold
    """

    # Signal parameters
    code: NDArray[np.int8]              # Local PRN code (±1), length = code_length
    code_rate_hz: float                 # Chipping rate
    fs_hz: float                        # Sampling frequency
    code_length: int                    # Chips per code period

    # Acquisition parameters
    coherent_integration_ms: float = 1.0
    num_noncoherent: int = 10           # MATLAB: settings.acqNonCohIntNumber
    detection_threshold: float = 2.5    # MATLAB: settings.acqThreshold (S/N ratio)

    # Doppler grid
    doppler_grid: Optional[DopplerGrid] = None

    # FFT backend
    fft_backend: str = "scipy"

    # Internal
    _fft: FFTBackend = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self._fft = get_fft_backend(self.fft_backend)

        if self.doppler_grid is None:
            self.doppler_grid = DopplerGrid.create(
                search_range_hz=10000.0,
                coherent_integration_ms=self.coherent_integration_ms,
            )

        # Compute derived parameters
        self._samples_per_ms = int(self.fs_hz / 1000.0)
        self._samples_per_code = int(
            self.code_length * self.fs_hz / self.code_rate_hz
        )
        self._samples_per_coh_int = int(
            self.fs_hz * self.coherent_integration_ms / 1000.0
        )
        self._samples_per_chip = self.fs_hz / self.code_rate_hz

        logger.debug(
            "PCPS init: fs=%.3f MHz, code_len=%d, samples/code=%d, "
            "coh_int=%.1f ms (%d samples), noncoh=%d, doppler_bins=%d",
            self.fs_hz / 1e6, self.code_length, self._samples_per_code,
            self.coherent_integration_ms, self._samples_per_coh_int,
            self.num_noncoherent, self.doppler_grid.num_bins,
        )

    def _generate_local_code_fft(self) -> NDArray[np.complexfloating]:
        """Generate FFT of upsampled local code (conjugate).

        MATLAB: searchFreqCodePhase.m lines 35-40
            localCode = generatePrnCode(...);
            localCodeUpsampled = resample(localCode, fs, codeRate);
            localCodeFFT = conj(fft(localCodeUpsampled, nfft));

        Returns:
            Conjugate FFT of the local code, length = nfft.
        """
        nfft = self._samples_per_code

        # Upsample code to sample rate
        # MATLAB: localCodeUpsampled = repelem(localCode, samplesPerChip)
        # For non-integer samples_per_chip, use interpolation
        samples_per_chip = self._samples_per_chip

        if np.isclose(samples_per_chip, round(samples_per_chip)):
            # Integer case: simple repetition
            spc = int(round(samples_per_chip))
            local_upsampled = np.repeat(
                self.code.astype(np.float64), spc
            )[:nfft]
        else:
            # Non-integer: linear interpolation
            chip_indices = np.arange(nfft) / samples_per_chip
            local_upsampled = np.interp(
                chip_indices,
                np.arange(self.code_length),
                self.code.astype(np.float64),
            )

        # FFT and conjugate
        local_fft = self._fft.fft(local_upsampled, nfft)
        return np.conj(local_fft)

    def acquire(
        self,
        signal: NDArray[np.complexfloating],
        prn: int,
    ) -> PCPSResult:
        """Execute PCPS acquisition for one satellite.

        MATLAB: searchFreqCodePhase.m (full function)

        Args:
            signal: Complex I/Q samples, length >= samples_per_code × num_noncoherent.
            prn: Satellite PRN number (for labeling).

        Returns:
            PCPSResult with acquisition surface and peak metrics.
        """
        nfft = self._samples_per_code
        num_doppler = self.doppler_grid.num_bins

        # Pre-compute local code FFT (constant across Doppler bins)
        local_code_fft_conj = self._generate_local_code_fft()

        # Accumulator for non-coherent integration
        acq_surface = np.zeros((num_doppler, nfft), dtype=np.float64)

        # Process each non-coherent interval
        for nc_idx in range(self.num_noncoherent):
            start = nc_idx * nfft
            end = start + nfft

            if end > len(signal):
                logger.warning(
                    "Signal too short for non-coherent interval %d/%d",
                    nc_idx + 1, self.num_noncoherent,
                )
                break

            segment = signal[start:end]

            # For each Doppler bin
            for d_idx in range(num_doppler):
                # Carrier wipe-off
                carrier = self.doppler_grid.carrier_wipeoff(
                    nfft, self.fs_hz, d_idx
                )
                wiped = segment * carrier

                # FFT of wiped signal
                wiped_fft = self._fft.fft(wiped, nfft)

                # Multiply by conjugate local code FFT
                product = wiped_fft * local_code_fft_conj

                # IFFT → correlation in code-phase domain
                correlation = self._fft.ifft(product, nfft)

                # Power (magnitude squared) — non-coherent accumulation
                acq_surface[d_idx, :] += np.abs(correlation) ** 2

        # --- Peak Detection ---
        peak_idx = np.unravel_index(np.argmax(acq_surface), acq_surface.shape)
        peak_doppler_idx, peak_code_idx = peak_idx
        peak_power = acq_surface[peak_idx]

        # Noise floor: mean of surface excluding peak neighborhood
        # MATLAB: searchFreqCodePhase.m lines 95-110
        noise_floor = self._compute_noise_floor(acq_surface, peak_idx)

        # S/N metric
        sn_ratio = peak_power / noise_floor if noise_floor > 0 else 0.0

        # Acquisition decision
        acquired = sn_ratio > self.detection_threshold

        # Convert code phase from samples to chips
        code_phase_chips = peak_code_idx / self._samples_per_chip
        doppler_hz = self.doppler_grid.freqs_hz[peak_doppler_idx]

        logger.info(
            "PRN %02d: %s | S/N=%.2f (thr=%.1f) | code=%.1f chips | doppler=%.0f Hz",
            prn,
            "ACQUIRED" if acquired else "NOT ACQUIRED",
            sn_ratio, self.detection_threshold,
            code_phase_chips, doppler_hz,
        )

        return PCPSResult(
            prn=prn,
            acquired=acquired,
            peak_power=float(peak_power),
            noise_floor=float(noise_floor),
            sn_ratio=float(sn_ratio),
            code_phase_samples=int(peak_code_idx),
            code_phase_chips=float(code_phase_chips),
            doppler_hz=float(doppler_hz),
            doppler_bin_idx=int(peak_doppler_idx),
            acquisition_surface=acq_surface,
            peak_doppler_idx=int(peak_doppler_idx),
            peak_code_idx=int(peak_code_idx),
        )

    def _compute_noise_floor(
        self,
        surface: NDArray[np.float64],
        peak_idx: tuple[int, int],
        exclusion_radius: int = 5,
    ) -> float:
        """Compute noise floor excluding peak neighborhood.

        MATLAB: searchFreqCodePhase.m lines 100-108
            % Exclude peak and its neighbors from noise estimate
            surface_copy = surface;
            surface_copy(peakRow-2:peakRow+2, peakCol-2:peakCol+2) = [];
            noiseFloor = mean(surface_copy(:));
        """
        surface_copy = surface.copy()
        d_peak, c_peak = peak_idx

        # Zero out exclusion zone around peak
        d_min = max(0, d_peak - exclusion_radius)
        d_max = min(surface.shape[0], d_peak + exclusion_radius + 1)
        c_min = max(0, c_peak - exclusion_radius)
        c_max = min(surface.shape[1], c_peak + exclusion_radius + 1)

        surface_copy[d_min:d_max, c_min:c_max] = 0.0

        # Count valid (non-zero) elements
        num_valid = surface_copy.size - (d_max - d_min) * (c_max - c_min)
        if num_valid <= 0:
            return 1.0

        return float(np.sum(surface_copy) / num_valid)