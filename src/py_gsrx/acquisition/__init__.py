"""Signal acquisition subsystem — Parallel Code Phase Search (PCPS).

MATLAB sources:
    - acquireSignal.m          (orchestration, channel assignment)
    - searchFreqCodePhase.m    (core PCPS algorithm)
    - generateAcqMetrics.m     (S/N computation, threshold)

Architecture:
    AcqEngine (orchestrator)
        ├── DopplerGrid (frequency hypothesis generation)
        ├── CodePhaseCorrelator (FFT-based correlation)
        └── PeakDetector (metric extraction, threshold test)
"""

from .engine import AcqEngine, AcqResult
from .pcps import PCPSAcquisition
from .doppler import DopplerGrid
from .metrics import compute_sn_ratio, acquisition_threshold

__all__ = [
    "AcqEngine", "AcqResult",
    "PCPSAcquisition", "DopplerGrid",
    "compute_sn_ratio", "acquisition_threshold",
]