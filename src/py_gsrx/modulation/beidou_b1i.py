"""BeiDou B1I PRN code generator.

MATLAB source: beidoub1iGeneratePrnCode.m
Reference: BeiDou SIS ICD v3.0, Section 6.2.2

BeiDou B1I characteristics:
    - Two 11-stage LFSRs (G1 and G2), similar to GPS C/A structure
    - G1 polynomial: x^11 + x^9 + x^8 + x^6 + x^3 + x + 1
    - G2 polynomial: x^11 + x^9 + x^8 + x^7 + x^6 + x^5 + x^4 + x^3 + x + 1
    - Code length: 2046 chips
    - Code rate: 2.046 Mcps
    - Code period: 1 ms
    - PRN selection via G2 phase taps (2-tap, similar to GPS)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import PrimaryCode, SignalDescriptor

_CODE_LENGTH = 2046
_CODE_RATE = 2.046e6  # 2.046 Mcps

# G1 feedback: x^11 + x^9 + x^8 + x^6 + x^3 + x + 1
# Taps (1-indexed): 1, 3, 6, 8, 9, 11 → (0-indexed): 0, 2, 5, 7, 8, 10
_G1_FB_TAPS = (0, 2, 5, 7, 8, 10)

# G2 feedback: x^11 + x^9 + x^8 + x^7 + x^6 + x^5 + x^4 + x^3 + x + 1
# Taps (1-indexed): 1, 3, 4, 5, 6, 7, 8, 9, 11 → (0-indexed): 0, 2, 3, 4, 5, 6, 7, 8, 10
_G2_FB_TAPS = (0, 2, 3, 4, 5, 6, 7, 8, 10)

# BeiDou B1I G2 phase taps for PRN 1-63 (subset shown)
# Source: BeiDou SIS ICD Table 6-2
_B1I_G2_TAPS = {
    1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (1, 4), 5: (1, 5),
    6: (1, 6), 7: (1, 7), 8: (1, 8), 9: (1, 9), 10: (1, 10),
    11: (1, 11), 12: (2, 3), 13: (2, 4), 14: (2, 5), 15: (2, 6),
    16: (2, 7), 17: (2, 8), 18: (2, 9), 19: (2, 10), 20: (2, 11),
    21: (3, 4), 22: (3, 5), 23: (3, 6), 24: (3, 7), 25: (3, 8),
    26: (3, 9), 27: (3, 10), 28: (3, 11), 29: (4, 5), 30: (4, 6),
    31: (4, 7), 32: (4, 8), 33: (4, 9), 34: (4, 10), 35: (4, 11),
    36: (5, 6), 37: (5, 7), 38: (5, 8), 39: (5, 9), 40: (5, 10),
    41: (5, 11), 42: (6, 7), 43: (6, 8), 44: (6, 9), 45: (6, 10),
    46: (6, 11), 47: (7, 8), 48: (7, 9), 49: (7, 10), 50: (7, 11),
    51: (8, 9), 52: (8, 10), 53: (8, 11), 54: (9, 10), 55: (9, 11),
    56: (10, 11), 57: (1, 5), 58: (2, 6), 59: (3, 7), 60: (4, 8),
    61: (5, 9), 62: (6, 10), 63: (7, 11),
}


class BeidouB1iCode(PrimaryCode):
    """BeiDou B1I Gold-like code generator.

    MATLAB: beidoub1iGeneratePrnCode.m
    """

    @property
    def descriptor(self) -> SignalDescriptor:
        return SignalDescriptor(
            signal_id="BDS_B1I",
            carrier_freq_hz=1561.098e6,
            code_rate_hz=_CODE_RATE,
            code_length=_CODE_LENGTH,
            code_period_ms=1.0,
            modulation="BPSK(2)",
        )

    def generate(self, prn: int) -> NDArray[np.int8]:
        """Generate BeiDou B1I code for PRN 1-63.

        Algorithm (beidoub1iGeneratePrnCode.m):
            1. Initialize G1, G2 to all ones (11 stages each)
            2. For 2046 chips:
                a. Output = G1[11] XOR G2[tap1] XOR G2[tap2]
                b. Compute feedback for both registers
                c. Shift right
            3. Map {0,1} -> {+1,-1}
        """
        if prn not in _B1I_G2_TAPS:
            raise ValueError(f"BeiDou B1I PRN must be 1-63, got {prn}")

        tap1, tap2 = _B1I_G2_TAPS[prn]
        tap1_idx = tap1 - 1  # 0-indexed
        tap2_idx = tap2 - 1

        g1 = np.ones(11, dtype=np.uint8)
        g2 = np.ones(11, dtype=np.uint8)
        code = np.empty(_CODE_LENGTH, dtype=np.int8)

        for i in range(_CODE_LENGTH):
            # Output
            code[i] = g1[10] ^ g2[tap1_idx] ^ g2[tap2_idx]

            # G1 feedback
            g1_fb = np.uint8(0)
            for t in _G1_FB_TAPS:
                g1_fb ^= g1[t]

            # G2 feedback
            g2_fb = np.uint8(0)
            for t in _G2_FB_TAPS:
                g2_fb ^= g2[t]

            # Shift
            g1[1:] = g1[:-1]
            g1[0] = g1_fb
            g2[1:] = g2[:-1]
            g2[0] = g2_fb

        return (1 - 2 * code).astype(np.int8)