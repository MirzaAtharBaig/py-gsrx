"""GPS L1 C/A PRN code generator.

MATLAB source: gpsl1GeneratePrnCode.m
Reference: IS-GPS-200M, Section 3.3.2, Table 3-I

G1 register: x^10 + x^3 + 1
    Feedback taps (1-indexed): 3, 10
G2 register: x^10 + x^9 + x^8 + x^6 + x^3 + x^2 + 1
    Feedback taps (1-indexed): 2, 3, 6, 8, 9, 10

PRN selection: Two-tap output from G2 (Table 3-I)
Code length: 1023 chips
Code rate: 1.023 Mcps
Code period: 1 ms
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import PrimaryCode, SignalDescriptor

# IS-GPS-200 Table 3-I: G2 phase assignment (1-indexed tap pairs)
_G2_PHASE_TAPS: NDArray[np.int8] = np.array([
    [2, 6],   # PRN 1
    [3, 7],   # PRN 2
    [4, 8],   # PRN 3
    [5, 9],   # PRN 4
    [1, 9],   # PRN 5
    [2, 10],  # PRN 6
    [1, 8],   # PRN 7
    [2, 9],   # PRN 8
    [3, 10],  # PRN 9
    [2, 3],   # PRN 10
    [3, 4],   # PRN 11
    [5, 6],   # PRN 12
    [6, 7],   # PRN 13
    [7, 8],   # PRN 14
    [8, 9],   # PRN 15
    [9, 10],  # PRN 16
    [1, 4],   # PRN 17
    [2, 5],   # PRN 18
    [3, 6],   # PRN 19
    [4, 7],   # PRN 20
    [5, 8],   # PRN 21
    [6, 9],   # PRN 22
    [1, 3],   # PRN 23
    [4, 6],   # PRN 24
    [5, 7],   # PRN 25
    [6, 8],   # PRN 26
    [7, 9],   # PRN 27
    [8, 10],  # PRN 28
    [1, 6],   # PRN 29
    [2, 7],   # PRN 30
    [3, 8],   # PRN 31
    [4, 9],   # PRN 32
], dtype=np.int8)

# G1 feedback: XOR of stages 3 and 10 (0-indexed: 2, 9)
_G1_FB_TAPS = (2, 9)
# G2 feedback: XOR of stages 2,3,6,8,9,10 (0-indexed: 1,2,5,7,8,9)
_G2_FB_TAPS = (1, 2, 5, 7, 8, 9)

_CODE_LENGTH = 1023


class GpsL1CaCode(PrimaryCode):
    """GPS L1 C/A Gold code generator.

    MATLAB: gpsl1GeneratePrnCode.m

    Usage:
        gen = GpsL1CaCode()
        code = gen.generate(prn=1)  # Returns 1023-element ±1 array
    """

    @property
    def descriptor(self) -> SignalDescriptor:
        return SignalDescriptor(
            signal_id="GPS_L1CA",
            carrier_freq_hz=1575.42e6,
            code_rate_hz=1.023e6,
            code_length=_CODE_LENGTH,
            code_period_ms=1.0,
            modulation="BPSK(1)",
        )

    def generate(self, prn: int) -> NDArray[np.int8]:
        """Generate C/A code for PRN 1-32.

        Algorithm (gpsl1GeneratePrnCode.m):
            1. Initialize G1, G2 registers to all-ones
            2. For each of 1023 chips:
                a. Output = G1[10] XOR G2[tap1] XOR G2[tap2]
                b. Compute feedback for G1 and G2
                c. Shift registers right, insert feedback at stage 1
            3. Map {0,1} -> {+1,-1}
        """
        if not 1 <= prn <= 32:
            raise ValueError(f"GPS L1 C/A PRN must be 1-32, got {prn}")

        tap1 = int(_G2_PHASE_TAPS[prn - 1, 0]) - 1  # 0-indexed
        tap2 = int(_G2_PHASE_TAPS[prn - 1, 1]) - 1

        g1 = np.ones(10, dtype=np.uint8)
        g2 = np.ones(10, dtype=np.uint8)
        code = np.empty(_CODE_LENGTH, dtype=np.int8)

        for i in range(_CODE_LENGTH):
            # Output
            code[i] = g1[9] ^ g2[tap1] ^ g2[tap2]

            # Feedback
            g1_fb = g1[_G1_FB_TAPS[0]] ^ g1[_G1_FB_TAPS[1]]
            g2_fb = g2[_G2_FB_TAPS[0]] ^ g2[_G2_FB_TAPS[1]] ^ \
                    g2[_G2_FB_TAPS[2]] ^ g2[_G2_FB_TAPS[3]] ^ \
                    g2[_G2_FB_TAPS[4]] ^ g2[_G2_FB_TAPS[5]]

            # Shift right
            g1[1:] = g1[:-1]
            g1[0] = g1_fb
            g2[1:] = g2[:-1]
            g2[0] = g2_fb

        # Map {0,1} -> {+1,-1}
        return (1 - 2 * code).astype(np.int8)

    def generate_all(self) -> NDArray[np.int8]:
        """Generate all 32 PRN codes. Shape: (32, 1023)."""
        return np.array([self.generate(prn) for prn in range(1, 33)])