"""GNSS signal modulation and PRN code generation.

Architecture: Composable layers
    Layer 1: PrimaryCode   (LFSR / memory-based spreading codes)
    Layer 2: SecondaryCode (NH overlay codes, pilot/data separation)
    Layer 3: Subcarrier    (BOC, CBOC, QMBOC modulation)
    Layer 4: CompositeSignal (assembled chip-level waveform)

MATLAB sources:
    - gpsl1GeneratePrnCode.m
    - gpsl1cGeneratePrnCode.m  (Pääkkönen 2024, Ch. 3)
    - gale1bGeneratePrnCode.m
    - glonassl1GeneratePrnCode.m
    - beidoub1iGeneratePrnCode.m
    - generateBoc.m
    - generateCboc.m
"""

from .base import PrimaryCode, SecondaryCode, Subcarrier, CompositeSignal
from .gps_l1ca import GpsL1CaCode
from .gps_l1c import GpsL1cCode
from .galileo_e1b import GalileoE1bCode
from .glonass_l1 import GlonassL1Code
from .beidou_b1i import BeidouB1iCode
from .subcarriers import BOCSubcarrier, CBOCSubcarrier

__all__ = [
    "PrimaryCode", "SecondaryCode", "Subcarrier", "CompositeSignal",
    "GpsL1CaCode", "GpsL1cCode", "GalileoE1bCode",
    "GlonassL1Code", "BeidouB1iCode",
    "BOCSubcarrier", "CBOCSubcarrier",
]