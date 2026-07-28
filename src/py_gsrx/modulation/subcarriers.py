"""BOC and CBOC subcarrier generators.

MATLAB sources:
    - generateBoc.m
    - generateCboc.m

References:
    - GPS L1C: MBOC(6,1,1/11) = (10/11)×BOC(1,1) + (1/11)×BOC(6,1)
    - Galileo E1C: CBOC(6,1,1/11,'+') = BOC(1,1) + (1/11)×BOC(6,1)
    - Galileo E1B: BOC(1,1) (pure sine subcarrier)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import Subcarrier


class BOCSubcarrier(Subcarrier):
    """Binary Offset Carrier subcarrier.

    BOC(m,n): m = subcarrier rate / 1.023 MHz
              n = spreading code rate / 1.023 MHz

    BOC(1,1): subcarrier freq = 1.023 MHz, code rate = 1.023 Mcps
              → 2 subcarrier half-periods per chip
    BOC(6,1): subcarrier freq = 6.138 MHz, code rate = 1.023 Mcps
              → 12 subcarrier half-periods per chip

    MATLAB: generateBoc.m
        For BOC(m,n), each chip is multiplied by a square wave
        with 2*m/n transitions per chip period.
    """

    def __init__(self, m: int, n: int):
        """
        Args:
            m: Subcarrier rate order (e.g., 1 for BOC(1,1), 6 for BOC(6,1))
            n: Code rate order (typically 1)
        """
        self.m = m
        self.n = n
        self._transitions_per_chip = 2 * m // n  # Number of ±1 segments per chip

    def generate(self, samples_per_chip: int) -> NDArray[np.float64]:
        """Generate one chip-period of BOC subcarrier.

        MATLAB generateBoc.m:
            boc_chip = sign(sin(2*pi*m/n * (0:samples_per_chip-1)/samples_per_chip))

        For BOC(1,1) with samples_per_chip=4: [+1, +1, -1, -1]
        For BOC(6,1) with samples_per_chip=24: 12 transitions
        """
        t = np.arange(samples_per_chip, dtype=np.float64) / samples_per_chip
        # Square wave: sign of sine at subcarrier frequency
        subcarrier = np.sign(np.sin(2.0 * np.pi * (self.m / self.n) * t))
        # Handle zero crossings (assign +1)
        subcarrier[subcarrier == 0] = 1.0
        return subcarrier

    def full_subcarrier(
        self, code_length: int, samples_per_chip: int
    ) -> NDArray[np.float64]:
        """Generate full-code-length BOC subcarrier.

        Returns:
            Array of length code_length × samples_per_chip.
        """
        chip_sub = self.generate(samples_per_chip)
        return np.tile(chip_sub, code_length)

    def __repr__(self) -> str:
        return f"BOC({self.m},{self.n})"


class CBOCSubcarrier(Subcarrier):
    """Composite BOC subcarrier (Galileo E1C / GPS L1C MBOC).

    CBOC(6,1,1/11,'+'):
        sc(t) = BOC(1,1)(t) + (1/11) × BOC(6,1)(t)

    MBOC(6,1,1/11) [time-multiplexed, GPS L1C]:
        10/11 of chips use BOC(1,1)
        1/11 of chips use BOC(6,1)

    MATLAB: generateCboc.m
    """

    def __init__(
        self,
        m_high: int = 6,
        n_high: int = 1,
        m_low: int = 1,
        n_low: int = 1,
        ratio: float = 1.0 / 11.0,
        variant: str = "cboc_plus",  # "cboc_plus", "cboc_minus", "mboc"
    ):
        self.boc_low = BOCSubcarrier(m_low, n_low)
        self.boc_high = BOCSubcarrier(m_high, n_high)
        self.ratio = ratio
        self.variant = variant

    def generate(self, samples_per_chip: int) -> NDArray[np.float64]:
        """Generate one chip of CBOC subcarrier.

        MATLAB generateCboc.m:
            cboc = boc11 + (1/11)*boc61   [for CBOC(6,1,1/11,'+')]
        """
        low = self.boc_low.generate(samples_per_chip)
        high = self.boc_high.generate(samples_per_chip)

        if self.variant == "cboc_plus":
            return low + self.ratio * high
        elif self.variant == "cboc_minus":
            return low - self.ratio * high
        else:
            # MBOC: not applicable at single-chip level
            return low

    def full_subcarrier(
        self, code_length: int, samples_per_chip: int
    ) -> NDArray[np.float64]:
        """Generate full CBOC subcarrier.

        For MBOC (GPS L1C), specific chip positions use BOC(6,1).
        The MBOC pattern is defined in IS-GPS-800 Table 3.2-4.
        """
        if self.variant == "mboc":
            return self._generate_mboc(code_length, samples_per_chip)
        else:
            chip_sub = self.generate(samples_per_chip)
            return np.tile(chip_sub, code_length)

    def _generate_mboc(
        self, code_length: int, samples_per_chip: int
    ) -> NDArray[np.float64]:
        """Time-multiplexed MBOC(6,1,1/11) for GPS L1C.

        IS-GPS-800: 10/11 chips use BOC(1,1), 1/11 use BOC(6,1).
        The BOC(6,1) chip positions are PRN-specific (from lookup table).
        Here we use the default pattern (every 11th chip).
        """
        boc11 = self.boc_low.generate(samples_per_chip)
        boc61 = self.boc_high.generate(samples_per_chip)

        result = np.empty(code_length * samples_per_chip, dtype=np.float64)
        for chip_idx in range(code_length):
            start = chip_idx * samples_per_chip
            end = start + samples_per_chip
            # Default: every 11th chip uses BOC(6,1)
            if chip_idx % 11 == 0:
                result[start:end] = boc61
            else:
                result[start:end] = boc11

        return result

    def __repr__(self) -> str:
        return f"CBOC({self.boc_high.m},{self.boc_high.n},{self.ratio:.4f},{self.variant})"