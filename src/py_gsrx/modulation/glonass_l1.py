"""GLONASS L1 PRN code generator.

MATLAB source: glonassl1GeneratePrnCode.m
Reference: GLONASS ICD (L1 OF signal), Section 4.3

GLONASS L1 characteristics:
    - 9-stage LFSR
    - Polynomial: x^9 + x^5 + 1
    - Code length: 511 chips (truncated from 511 max)
    - Code rate: 0.511 Mcps
    - Code period: 1 ms
    - ALL satellites transmit the SAME PRN code (FDMA separation)
    - Initial state: 111111111 (all ones)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import PrimaryCode, SignalDescriptor

_CODE_LENGTH = 511
_CODE_RATE = 0.511e6  # 511 kcps

# Feedback polynomial: x^9 + x^5 + 1
# Taps at stages 5 and 9 (1-indexed), i.e., indices 4 and 8 (0-indexed)
_FB_TAPS = (4, 8)


class GlonassL1Code(PrimaryCode):
    """GLONASS L1 spreading code generator.

    MATLAB: glonassl1GeneratePrnCode.m

    NOTE: GLONASS uses FDMA — all satellites share the same PRN code.
    The `prn` parameter is accepted for API consistency but does not
    change the generated code.
    """

    @property
    def descriptor(self) -> SignalDescriptor:
        return SignalDescriptor(
            signal_id="GLO_L1",
            carrier_freq_hz=1602.0e6,  # Center; actual = 1602 + k*0.5625 MHz
            code_rate_hz=_CODE_RATE,
            code_length=_CODE_LENGTH,
            code_period_ms=1.0,
            modulation="BPSK(0.5)",
        )

    def generate(self, prn: int = 1) -> NDArray[np.int8]:
        """Generate GLONASS L1 PRN code (same for all satellites).

        Algorithm (glonassl1GeneratePrnCode.m):
            1. Initialize 9-bit register to all ones
            2. For 511 chips:
                a. Output = stage 7 (index 6, 0-based) — per ICD
                b. Feedback = stage 5 XOR stage 9
                c. Shift right, insert feedback
            3. Map {0,1} -> {+1,-1}
        """
        reg = np.ones(9, dtype=np.uint8)
        code = np.empty(_CODE_LENGTH, dtype=np.int8)

        for i in range(_CODE_LENGTH):
            # Output from 7th stage (0-indexed: 6)
            code[i] = reg[6]

            # Feedback: XOR of stages 5 and 9 (0-indexed: 4, 8)
            fb = reg[_FB_TAPS[0]] ^ reg[_FB_TAPS[1]]

            # Shift
            reg[1:] = reg[:-1]
            reg[0] = fb

        return (1 - 2 * code).astype(np.int8)

    def get_carrier_freq(self, freq_channel: int) -> float:
        """Compute actual carrier frequency for FDMA channel.

        GLONASS ICD: f_L1 = 1602.0 + k × 0.5625 MHz
        where k ∈ {-7, -6, ..., 6} is the frequency channel number.
        """
        return (1602.0 + freq_channel * 0.5625) * 1e6