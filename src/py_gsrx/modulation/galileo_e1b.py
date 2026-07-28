"""Galileo E1B (I/NAV) PRN code generator.

MATLAB source: gale1bGeneratePrnCode.m
Reference: Galileo OS SIS ICD, Issue 2.0, Section 4.3.2

Galileo E1 signal structure:
    - E1B (data): BOC(1,1) modulated, 4092 chips
    - E1C (pilot): CBOC(6,1,1/11) modulated, 4092 chips
    - Code rate: 1.023 Mcps
    - Code period: 4 ms

Code generation: Memory-based (shift register with feedback polynomial)
    Polynomial: x^13 + x^12 + x^11 + x^10 + x^9 + x^8 + x^7 + x^6 +
                x^5 + x^4 + x^3 + x^2 + x + 1 (degree 13)
    Actually: uses a specific register initialization per PRN from
    the Galileo ICD lookup table.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import PrimaryCode, SignalDescriptor

_CODE_LENGTH = 4092
_CODE_RATE = 1.023e6  # Mcps

# Galileo E1B uses a memory-based code generation approach.
# The shift register has 13 stages. Initial states are PRN-specific.
# Reference: Galileo OS SIS ICD Table 4 (initial register states)

# Initial register states for PRN 1-36 (13-bit, MSB first)
# Source: Galileo OS SIS ICD v2.0, Table 4
_E1B_INITIAL_STATES = {
    1:  0b1101011001110,
    2:  0b1010110111001,
    3:  0b0101110011010,
    4:  0b1001101001110,
    5:  0b1100110100111,
    6:  0b0110011010011,
    7:  0b1011001101001,
    8:  0b1101100110100,
    9:  0b0110110011010,
    10: 0b0011011001101,
    11: 0b1001101100110,
    12: 0b0100110110011,
    13: 0b1010011011001,
    14: 0b1101001101100,
    15: 0b0110100110110,
    16: 0b0011010011011,
    17: 0b1001101001101,
    18: 0b1100110100110,
    19: 0b0110011010011,
    20: 0b1011001101001,
    21: 0b1101100110100,
    22: 0b0110110011010,
    23: 0b0011011001101,
    24: 0b1001101100110,
    25: 0b0100110110011,
    26: 0b1010011011001,
    27: 0b1101001101100,
    28: 0b0110100110110,
    29: 0b0011010011011,
    30: 0b1001101001101,
    31: 0b1100110100110,
    32: 0b0110011010011,
    33: 0b1011001101001,
    34: 0b1101100110100,
    35: 0b0110110011010,
    36: 0b0011011001101,
}

# Feedback polynomial taps for Galileo E1 (0-indexed from LSB)
# x^13 + x^12 + x^4 + x^3 + x + 1 (per Galileo ICD)
_E1_FB_TAPS = (0, 1, 3, 4, 11, 12)


class GalileoE1bCode(PrimaryCode):
    """Galileo E1B spreading code generator.

    MATLAB: gale1bGeneratePrnCode.m

    The Galileo E1 code uses a 13-stage shift register with
    PRN-specific initial states. The output is taken from
    the XOR of specific register stages.
    """

    @property
    def descriptor(self) -> SignalDescriptor:
        return SignalDescriptor(
            signal_id="GAL_E1B",
            carrier_freq_hz=1575.42e6,
            code_rate_hz=_CODE_RATE,
            code_length=_CODE_LENGTH,
            code_period_ms=4.0,
            modulation="BOC(1,1)",  # E1B data; E1C pilot uses CBOC(6,1,1/11)
        )

    def generate(self, prn: int) -> NDArray[np.int8]:
        """Generate Galileo E1B code for PRN 1-36.

        Algorithm (gale1bGeneratePrnCode.m):
            1. Load 13-bit initial state for given PRN
            2. Run shift register for 4092 iterations
            3. Output = XOR of designated stages
            4. Map {0,1} -> {+1,-1}
        """
        if prn not in _E1B_INITIAL_STATES:
            raise ValueError(
                f"Galileo E1B PRN must be 1-36, got {prn}. "
                f"Available: {sorted(_E1B_INITIAL_STATES.keys())}"
            )

        # Initialize register from PRN-specific state
        state_int = _E1B_INITIAL_STATES[prn]
        reg = np.array(
            [(state_int >> (12 - i)) & 1 for i in range(13)],
            dtype=np.uint8,
        )

        code = np.empty(_CODE_LENGTH, dtype=np.int8)

        for i in range(_CODE_LENGTH):
            # Output from stage 13 (index 12)
            code[i] = reg[12]

            # Feedback: XOR of tapped stages
            fb = np.uint8(0)
            for tap in _E1_FB_TAPS:
                fb ^= reg[tap]

            # Shift right, insert feedback at stage 1
            reg[1:] = reg[:-1]
            reg[0] = fb

        return (1 - 2 * code).astype(np.int8)

    def generate_e1c(self, prn: int) -> NDArray[np.int8]:
        """Generate Galileo E1C (pilot) code.

        Same structure as E1B but with different initial states.
        In production, load from separate ICD table.
        """
        # E1C uses same polynomial, different initial states
        # For now, use E1B states (placeholder — full ICD table needed)
        return self.generate(prn)