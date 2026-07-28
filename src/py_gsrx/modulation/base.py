"""Abstract base classes for composable signal layers.

Design principle (per Phase 2 directive):
    Primary LFSR codes, secondary codes, and BOC/CBOC subcarriers
    are independent, composable layers that can be mixed and matched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SignalDescriptor:
    """Immutable descriptor for a GNSS signal's physical parameters."""
    signal_id: str              # e.g., "GPS_L1CA", "GAL_E1B"
    carrier_freq_hz: float      # L1 = 1575.42e6
    code_rate_hz: float         # Chipping rate
    code_length: int            # Chips per code period
    code_period_ms: float       # Duration of one full code
    modulation: str             # "BPSK", "BOC(1,1)", "CBOC(6,1,1/11)"


class PrimaryCode(ABC):
    """Layer 1: Spreading code generator (LFSR or memory-based).

    Produces a ±1 chip sequence of length `code_length`.
    """

    @abstractmethod
    def generate(self, prn: int) -> NDArray[np.int8]:
        """Generate the primary spreading code for satellite `prn`.

        Returns:
            Array of shape (code_length,) with values in {-1, +1}.
        """
        ...

    @property
    @abstractmethod
    def descriptor(self) -> SignalDescriptor:
        ...


class SecondaryCode(ABC):
    """Layer 2: Overlay / secondary code (e.g., Neumann-Hoffmann).

    Applied at symbol rate to modulate the primary code.
    """

    @abstractmethod
    def generate(self, prn: int) -> NDArray[np.int8]:
        """Generate secondary code sequence.

        Returns:
            Array of ±1 values, length = number of primary code periods
            per secondary code period.
        """
        ...

    @property
    @abstractmethod
    def length(self) -> int:
        """Number of chips in the secondary code."""
        ...


class Subcarrier(ABC):
    """Layer 3: BOC / CBOC subcarrier modulation.

    Multiplies the spreading code at a subcarrier rate to shape
    the power spectral density.
    """

    @abstractmethod
    def generate(self, samples_per_chip: int) -> NDArray[np.float64]:
        """Generate one chip-period of the subcarrier waveform.

        Args:
            samples_per_chip: Number of samples per spreading code chip.

        Returns:
            Array of length `samples_per_chip` with subcarrier values.
        """
        ...

    @abstractmethod
    def full_subcarrier(
        self, code_length: int, samples_per_chip: int
    ) -> NDArray[np.float64]:
        """Generate the full-code-length subcarrier sequence."""
        ...


@dataclass
class CompositeSignal:
    """Layer 4: Fully assembled signal waveform.

    Combines primary code × secondary code × subcarrier into
    a sample-level waveform ready for correlation.
    """
    code: NDArray[np.float64]           # Chip-level ±1 code
    subcarrier: Optional[NDArray[np.float64]]  # Sample-level subcarrier
    waveform: NDArray[np.float64]       # Final sample-level signal
    descriptor: SignalDescriptor
    samples_per_chip: int

    @property
    def num_samples(self) -> int:
        return len(self.waveform)