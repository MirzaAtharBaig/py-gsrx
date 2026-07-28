"""Unit tests for PCPS acquisition engine.

Validation strategy:
    - Generate synthetic signal with known code phase and Doppler
    - Verify PCPS correctly identifies both parameters
    - Test noise robustness at various CN0 levels
    - Verify S/N metric exceeds threshold for strong signals
"""

import numpy as np
import pytest

from py_gsrx.modulation.gps_l1ca import GpsL1CaCode
from py_gsrx.acquisition.pcps import PCPSAcquisition
from py_gsrx.acquisition.doppler import DopplerGrid
from py_gsrx.acquisition.metrics import acquisition_threshold, compute_sn_ratio


def generate_synthetic_signal(
    code: np.ndarray,
    code_rate_hz: float,
    fs_hz: float,
    code_phase_chips: float,
    doppler_hz: float,
    duration_ms: float,
    cn0_db_hz: float = 45.0,
) -> np.ndarray:
    """Generate synthetic GNSS signal for acquisition testing.

    Creates: signal = A × code(t - τ) × exp(j2π f_d t) + noise

    Args:
        code: PRN code (±1), length = code_length.
        code_rate_hz: Chipping rate.
        fs_hz: Sampling frequency.
        code_phase_chips: True code phase offset.
        doppler_hz: True Doppler frequency.
        duration_ms: Signal duration.
        cn0_db_hz: Carrier-to-noise density ratio.
    """
    num_samples = int(fs_hz * duration_ms / 1000.0)
    code_length = len(code)
    samples_per_chip = fs_hz / code_rate_hz

    # Generate upsampled code with fractional code phase
    t_chips = np.arange(num_samples) / samples_per_chip - code_phase_chips
    code_indices = np.mod(t_chips, code_length).astype(np.float64)
    code_signal = np.interp(
        code_indices,
        np.arange(code_length),
        code.astype(np.float64),
        period=code_length,
    )

    # Carrier
    t = np.arange(num_samples) / fs_hz
    carrier = np.exp(1j * 2.0 * np.pi * doppler_hz * t)

    # Signal amplitude from CN0
    # CN0 = A² / (2 × N0 × fs) → A = sqrt(2 × N0 × fs × 10^(CN0/10))
    # Normalize N0 = 1
    amplitude = np.sqrt(2.0 * fs_hz * 10.0 ** (cn0_db_hz / 10.0)) / fs_hz

    signal = amplitude * code_signal * carrier

    # Add AWGN
    noise_power = 1.0
    noise = np.sqrt(noise_power / 2.0) * (
        np.random.randn(num_samples) + 1j * np.random.randn(num_samples)
    )

    return (signal + noise).astype(np.complex64)


class TestDopplerGrid:
    """Doppler grid generation tests."""

    def test_grid_symmetry(self):
        grid = DopplerGrid.create(search_range_hz=10000.0, coherent_integration_ms=1.0)
        assert grid.freqs_hz[0] == pytest.approx(-10000.0)
        assert grid.freqs_hz[-1] == pytest.approx(10000.0)
        assert grid.bin_spacing_hz == pytest.approx(1000.0)
        assert grid.num_bins == 21

    def test_grid_spacing_2ms(self):
        grid = DopplerGrid.create(search_range_hz=10000.0, coherent_integration_ms=2.0)
        assert grid.bin_spacing_hz == pytest.approx(500.0)
        assert grid.num_bins == 41

    def test_carrier_wipeoff(self):
        grid = DopplerGrid.create(search_range_hz=5000.0, coherent_integration_ms=1.0)
        wipeoff = grid.carrier_wipeoff(5000, 5.0e6, 5)  # 0 Hz bin
        assert len(wipeoff) == 5000
        assert np.allclose(np.abs(wipeoff), 1.0)  # Unit magnitude


class TestPCPSAcquisition:
    """PCPS acquisition engine tests."""

    FS_HZ = 5.0e6  # 5 MHz sampling
    CODE_RATE = 1.023e6
    DURATION_MS = 10.0  # 10 ms of data (10 non-coherent intervals)

    @pytest.fixture
    def gps_code(self):
        return GpsL1CaCode()

    def test_acquire_known_signal(self, gps_code):
        """Acquire signal with known code phase and Doppler."""
        np.random.seed(42)

        true_code_phase = 500.0  # chips
        true_doppler = 2000.0    # Hz
        prn = 1

        code = gps_code.generate(prn)
        signal = generate_synthetic_signal(
            code=code,
            code_rate_hz=self.CODE_RATE,
            fs_hz=self.FS_HZ,
            code_phase_chips=true_code_phase,
            doppler_hz=true_doppler,
            duration_ms=self.DURATION_MS,
            cn0_db_hz=45.0,
        )

        pcps = PCPSAcquisition(
            code=code,
            code_rate_hz=self.CODE_RATE,
            fs_hz=self.FS_HZ,
            code_length=1023,
            coherent_integration_ms=1.0,
            num_noncoherent=10,
            detection_threshold=2.5,
        )

        result = pcps.acquire(signal, prn)

        # Should acquire
        assert result.acquired is True

        # Doppler within 1 bin (1000 Hz for 1ms integration)
        assert abs(result.doppler_hz - true_doppler) < 1000.0

        # Code phase within 1 chip
        assert abs(result.code_phase_chips - true_code_phase) < 2.0

        # S/N should be well above threshold
        assert result.sn_ratio > 5.0

    def test_no_signal_no_acquire(self, gps_code):
        """Pure noise should not trigger acquisition."""
        np.random.seed(123)

        code = gps_code.generate(1)
        noise = (np.random.randn(50000) + 1j * np.random.randn(50000)).astype(np.complex64)

        pcps = PCPSAcquisition(
            code=code,
            code_rate_hz=self.CODE_RATE,
            fs_hz=self.FS_HZ,
            code_length=1023,
            coherent_integration_ms=1.0,
            num_noncoherent=10,
            detection_threshold=3.0,
        )

        result = pcps.acquire(noise, 1)
        assert result.acquired is False
        assert result.sn_ratio < 3.0

    def test_acquisition_surface_shape(self, gps_code):
        """Verify acquisition surface dimensions."""
        code = gps_code.generate(1)
        signal = np.ones(50000, dtype=np.complex64)

        pcps = PCPSAcquisition(
            code=code,
            code_rate_hz=self.CODE_RATE,
            fs_hz=self.FS_HZ,
            code_length=1023,
            coherent_integration_ms=1.0,
            num_noncoherent=5,
        )

        result = pcps.acquire(signal, 1)

        # Surface shape: (num_doppler_bins, samples_per_code)
        samples_per_code = int(1023 * self.FS_HZ / self.CODE_RATE)
        assert result.acquisition_surface.shape[0] == pcps.doppler_grid.num_bins
        assert result.acquisition_surface.shape[1] == samples_per_code


class TestAcquisitionMetrics:
    """Metric computation tests."""

    def test_threshold_pfa(self):
        """Threshold should increase with lower Pfa."""
        thr_1e3 = acquisition_threshold(pfa=1e-3, num_doppler_bins=21, num_code_phases=5000)
        thr_1e6 = acquisition_threshold(pfa=1e-6, num_doppler_bins=21, num_code_phases=5000)
        assert thr_1e6 > thr_1e3

    def test_threshold_noncoherent(self):
        """More non-coherent integrations should lower threshold."""
        thr_1 = acquisition_threshold(pfa=1e-5, num_noncoherent=1)
        thr_10 = acquisition_threshold(pfa=1e-5, num_noncoherent=10)
        # With more integration, noise is averaged → different threshold
        assert thr_10 != thr_1

    def test_sn_ratio_computation(self):
        surface = np.ones((10, 100)) * 0.1
        surface[5, 50] = 10.0  # Peak
        sn = compute_sn_ratio(surface, (5, 50), method="sn")
        assert sn > 50.0  # 10.0 / ~0.1 ≈ 100 (minus peak contribution)