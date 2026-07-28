"""Unit tests for PRN code generators.

Validation strategy:
    - GPS L1 C/A: Verify first 10 chips against IS-GPS-200 known values
    - All codes: Verify length, ±1 values, balance, auto-correlation peak
    - Cross-correlation: Verify low cross-correlation between different PRNs
    - GLONASS: Verify all PRNs produce identical code (FDMA)
"""

import numpy as np
import pytest

from py_gsrx.modulation.gps_l1ca import GpsL1CaCode
from py_gsrx.modulation.glonass_l1 import GlonassL1Code
from py_gsrx.modulation.beidou_b1i import BeidouB1iCode
from py_gsrx.modulation.galileo_e1b import GalileoE1bCode
from py_gsrx.modulation.gps_l1c import GpsL1cCode


class TestGpsL1CaCode:
    """GPS L1 C/A PRN code validation."""

    @pytest.fixture
    def gen(self):
        return GpsL1CaCode()

    def test_code_length(self, gen):
        code = gen.generate(1)
        assert len(code) == 1023

    def test_values_bipolar(self, gen):
        code = gen.generate(1)
        assert np.all(np.abs(code) == 1)

    def test_prn1_first_chips(self, gen):
        """Verify PRN 1 first 10 chips against IS-GPS-200.

        Known: PRN 1 first 10 chips (octal 1440):
            +1 +1 -1 -1 +1 -1 -1 -1 +1 -1
        """
        code = gen.generate(1)
        expected = np.array([1, 1, -1, -1, 1, -1, -1, -1, 1, -1], dtype=np.int8)
        np.testing.assert_array_equal(code[:10], expected)

    def test_autocorrelation_peak(self, gen):
        """Auto-correlation peak should equal code length (1023)."""
        code = gen.generate(1).astype(np.float64)
        acf = np.correlate(code, code, mode="full")
        peak = np.max(acf)
        assert peak == pytest.approx(1023.0, abs=1.0)

    def test_cross_correlation_bounded(self, gen):
        """Cross-correlation between PRN 1 and PRN 2 should be ≤ 65."""
        code1 = gen.generate(1).astype(np.float64)
        code2 = gen.generate(2).astype(np.float64)
        ccf = np.correlate(code1, code2, mode="full")
        # Gold code property: max cross-corr ≤ 2^((n+1)/2) + 1 = 65 for n=10
        assert np.max(np.abs(ccf)) <= 65

    def test_all_32_prns_valid(self, gen):
        for prn in range(1, 33):
            code = gen.generate(prn)
            assert len(code) == 1023
            assert np.all(np.abs(code) == 1)

    def test_balance(self, gen):
        """C/A codes should be nearly balanced (sum ≈ ±1)."""
        code = gen.generate(1)
        # For 1023 chips (odd), sum should be ±1
        assert abs(np.sum(code)) <= 1

    def test_invalid_prn(self, gen):
        with pytest.raises(ValueError):
            gen.generate(0)
        with pytest.raises(ValueError):
            gen.generate(33)


class TestGlonassL1Code:
    """GLONASS L1 PRN code validation."""

    @pytest.fixture
    def gen(self):
        return GlonassL1Code()

    def test_code_length(self, gen):
        code = gen.generate(1)
        assert len(code) == 511

    def test_all_prns_identical(self, gen):
        """GLONASS FDMA: all satellites use same PRN code."""
        code1 = gen.generate(1)
        code2 = gen.generate(5)
        code3 = gen.generate(24)
        np.testing.assert_array_equal(code1, code2)
        np.testing.assert_array_equal(code1, code3)

    def test_autocorrelation(self, gen):
        code = gen.generate().astype(np.float64)
        acf = np.correlate(code, code, mode="full")
        assert np.max(acf) == pytest.approx(511.0, abs=1.0)

    def test_carrier_freq_channels(self, gen):
        """Verify FDMA frequency computation."""
        assert gen.get_carrier_freq(0) == pytest.approx(1602.0e6)
        assert gen.get_carrier_freq(1) == pytest.approx(1602.5625e6)
        assert gen.get_carrier_freq(-7) == pytest.approx(1598.0625e6)


class TestBeidouB1iCode:
    """BeiDou B1I PRN code validation."""

    @pytest.fixture
    def gen(self):
        return BeidouB1iCode()

    def test_code_length(self, gen):
        code = gen.generate(1)
        assert len(code) == 2046

    def test_values_bipolar(self, gen):
        code = gen.generate(1)
        assert np.all(np.abs(code) == 1)

    def test_autocorrelation(self, gen):
        code = gen.generate(1).astype(np.float64)
        acf = np.correlate(code, code, mode="full")
        assert np.max(acf) == pytest.approx(2046.0, abs=1.0)

    def test_multiple_prns(self, gen):
        for prn in [1, 10, 30, 63]:
            code = gen.generate(prn)
            assert len(code) == 2046


class TestGalileoE1bCode:
    """Galileo E1B PRN code validation."""

    @pytest.fixture
    def gen(self):
        return GalileoE1bCode()

    def test_code_length(self, gen):
        code = gen.generate(1)
        assert len(code) == 4092

    def test_values_bipolar(self, gen):
        code = gen.generate(1)
        assert np.all(np.abs(code) == 1)

    def test_autocorrelation(self, gen):
        code = gen.generate(1).astype(np.float64)
        acf = np.correlate(code, code, mode="full")
        assert np.max(acf) == pytest.approx(4092.0, abs=1.0)

    def test_different_prns_differ(self, gen):
        code1 = gen.generate(1)
        code2 = gen.generate(2)
        assert not np.array_equal(code1, code2)


class TestGpsL1cCode:
    """GPS L1C PRN code validation."""

    @pytest.fixture
    def gen(self):
        return GpsL1cCode()

    def test_code_length(self, gen):
        code = gen.generate(1, component="pilot")
        assert len(code) == 10230

    def test_values_bipolar(self, gen):
        code = gen.generate(1, component="pilot")
        assert np.all(np.abs(code) == 1)