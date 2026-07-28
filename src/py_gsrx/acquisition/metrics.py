"""Acquisition metric computation and threshold detection.

MATLAB source: generateAcqMetrics.m

Metrics:
    - S/N ratio: peak_power / noise_floor
    - S/(N+1) ratio: peak_power / (noise_floor + peak_power/num_samples)
    - Acquisition threshold: based on Pfa (probability of false alarm)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats


def compute_sn_ratio(
    surface: NDArray[np.float64],
    peak_idx: tuple[int, int],
    method: str = "sn",
) -> float:
    """Compute acquisition S/N metric.

    MATLAB: generateAcqMetrics.m lines 20-45

    Args:
        surface: 2D acquisition surface (Doppler × Code Phase).
        peak_idx: (row, col) of detected peak.
        method: "sn" for S/N, "sn_plus_1" for S/(N+1).

    Returns:
        S/N ratio (linear, not dB).
    """
    peak_power = surface[peak_idx]

    # Noise floor: median of surface (robust to outliers)
    # MATLAB uses mean; median is more robust for non-Gaussian noise
    noise_floor = np.mean(surface)

    if method == "sn":
        return float(peak_power / noise_floor) if noise_floor > 0 else 0.0
    elif method == "sn_plus_1":
        # S/(N+1): accounts for signal contribution to noise estimate
        n_elements = surface.size
        adjusted_noise = noise_floor + peak_power / n_elements
        return float(peak_power / adjusted_noise) if adjusted_noise > 0 else 0.0
    else:
        raise ValueError(f"Unknown metric method: {method}")


def acquisition_threshold(
    pfa: float = 1e-5,
    num_doppler_bins: int = 41,
    num_code_phases: int = 1023,
    num_noncoherent: int = 10,
) -> float:
    """Compute acquisition detection threshold from Pfa.

    MATLAB: generateAcqMetrics.m lines 50-70

    Theory (Borre et al., Ch. 5, Eq. 5.22):
        For non-coherent integration of M intervals over N cells:
        Pfa = 1 - (1 - pfa_cell)^(N_total)
        where N_total = num_doppler × num_code_phases
        and pfa_cell = exp(-threshold) for exponential noise model

        threshold = -ln(1 - (1 - Pfa)^(1/N_total))

    For M non-coherent integrations, the noise follows chi-squared
    with 2M degrees of freedom, modifying the threshold.

    Args:
        pfa: Desired probability of false alarm (e.g., 1e-5).
        num_doppler_bins: Number of Doppler frequency hypotheses.
        num_code_phases: Number of code phase bins.
        num_noncoherent: Number of non-coherent integrations.

    Returns:
        Detection threshold (linear S/N ratio).
    """
    n_total = num_doppler_bins * num_code_phases

    # Per-cell false alarm probability
    pfa_cell = 1.0 - (1.0 - pfa) ** (1.0 / n_total)

    # For M non-coherent integrations:
    # Noise power follows Gamma(M, 1) distribution
    # Threshold from inverse CDF
    if num_noncoherent == 1:
        # Exponential distribution (chi-squared with 2 DOF)
        threshold = -np.log(pfa_cell)
    else:
        # Chi-squared with 2*M DOF → Gamma(M, 1)
        # P(X > threshold) = pfa_cell
        threshold = stats.gamma.ppf(1.0 - pfa_cell, a=num_noncoherent)

    return float(threshold)


def refine_doppler(
    surface: NDArray[np.float64],
    peak_idx: tuple[int, int],
    doppler_grid_hz: NDArray[np.float64],
) -> float:
    """Parabolic interpolation for sub-bin Doppler refinement.

    MATLAB: searchFreqCodePhase.m lines 112-120
        % Parabolic interpolation around peak for finer Doppler estimate
        if peakRow > 1 && peakRow < size(acqSurface, 1)
            alpha = acqSurface(peakRow-1, peakCol);
            beta  = acqSurface(peakRow, peakCol);
            gamma = acqSurface(peakRow+1, peakCol);
            deltaDoppler = 0.5 * (alpha - gamma) / (alpha - 2*beta + gamma);
            refinedDoppler = dopplerFreq(peakRow) + deltaDoppler * binSpacing;
        end
    """
    d_peak, c_peak = peak_idx

    if d_peak <= 0 or d_peak >= surface.shape[0] - 1:
        return float(doppler_grid_hz[d_peak])

    alpha = surface[d_peak - 1, c_peak]
    beta = surface[d_peak, c_peak]
    gamma = surface[d_peak + 1, c_peak]

    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-10:
        return float(doppler_grid_hz[d_peak])

    delta = 0.5 * (alpha - gamma) / denom
    bin_spacing = doppler_grid_hz[1] - doppler_grid_hz[0]

    return float(doppler_grid_hz[d_peak] + delta * bin_spacing)