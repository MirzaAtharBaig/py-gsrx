"""Acquisition orchestration engine.

MATLAB source: acquireSignal.m (lines 1-95)

Responsibilities:
    - Iterate over satellite PRN list
    - Dispatch PCPS acquisition per satellite
    - Collect results, assign channels to acquired satellites
    - Handle multi-signal acquisition (GPS L1CA + Galileo E1B, etc.)
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from ..modulation.base import PrimaryCode
from .pcps import PCPSAcquisition, PCPSResult

logger = logging.getLogger("py_gsrx.acq.engine")


@dataclass
class AcqResult:
    """Aggregated acquisition results for all satellites."""
    results: Dict[int, PCPSResult] = field(default_factory=dict)
    acquired_prns: List[int] = field(default_factory=list)
    total_searched: int = 0
    total_acquired: int = 0

    def summary(self) -> str:
        lines = [
            f"Acquisition Summary: {self.total_acquired}/{self.total_searched} acquired",
            "-" * 50,
        ]
        for prn in sorted(self.results.keys()):
            r = self.results[prn]
            status = "✓ ACQ" if r.acquired else "✗ ---"
            lines.append(
                f"  PRN {prn:2d}: {status} | S/N={r.sn_ratio:6.2f} | "
                f"code={r.code_phase_chips:7.1f} ch | doppler={r.doppler_hz:+8.0f} Hz"
            )
        return "\n".join(lines)


@dataclass
class AcqEngine:
    """Multi-satellite acquisition orchestrator.

    MATLAB: acquireSignal.m

    Usage:
        engine = AcqEngine(
            signal_data=iq_samples,
            fs_hz=5.0e6,
            code_generator=GpsL1CaCode(),
            prn_list=list(range(1, 33)),
        )
        results = engine.run()
        print(results.summary())
    """

    # Input data
    signal_data: NDArray[np.complexfloating]
    fs_hz: float

    # Signal configuration
    code_generator: PrimaryCode
    prn_list: List[int]

    # Acquisition parameters
    coherent_integration_ms: float = 1.0
    num_noncoherent: int = 10
    doppler_search_range_hz: float = 10000.0
    detection_threshold: float = 2.5
    fft_backend: str = "scipy"

    # Parallelism
    num_workers: int = 1  # >1 enables multiprocessing

    def run(self) -> AcqResult:
        """Execute acquisition search over all PRNs.

        MATLAB: acquireSignal.m main loop
            for satIdx = 1:length(settings.satelliteList)
                [acqResults(satIdx)] = searchFreqCodePhase(...);
            end
        """
        result = AcqResult(total_searched=len(self.prn_list))

        logger.info(
            "Starting acquisition: %d PRNs, signal=%d samples (%.1f ms), "
            "coh_int=%.1f ms, noncoh=%d, doppler=±%.0f Hz",
            len(self.prn_list),
            len(self.signal_data),
            len(self.signal_data) / self.fs_hz * 1000.0,
            self.coherent_integration_ms,
            self.num_noncoherent,
            self.doppler_search_range_hz,
        )

        if self.num_workers > 1:
            result = self._run_parallel(result)
        else:
            result = self._run_sequential(result)

        result.total_acquired = len(result.acquired_prns)
        logger.info("Acquisition complete: %s", result.summary())

        return result

    def _run_sequential(self, result: AcqResult) -> AcqResult:
        """Sequential acquisition (single-threaded)."""
        for prn in self.prn_list:
            pcps_result = self._acquire_single(prn)
            result.results[prn] = pcps_result
            if pcps_result.acquired:
                result.acquired_prns.append(prn)
        return result

    def _run_parallel(self, result: AcqResult) -> AcqResult:
        """Parallel acquisition using ProcessPoolExecutor.

        NOTE: For GPU (CuPy) backend, sequential is preferred
        to avoid multi-process GPU contention.
        """
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self._acquire_single, prn): prn
                for prn in self.prn_list
            }
            for future in as_completed(futures):
                prn = futures[future]
                try:
                    pcps_result = future.result()
                    result.results[prn] = pcps_result
                    if pcps_result.acquired:
                        result.acquired_prns.append(prn)
                except Exception as e:
                    logger.error("Acquisition failed for PRN %d: %s", prn, e)

        return result

    def _acquire_single(self, prn: int) -> PCPSResult:
        """Acquire a single satellite.

        MATLAB: searchFreqCodePhase.m (called per satellite)
        """
        # Generate local code
        code = self.code_generator.generate(prn)

        # Create PCPS instance
        pcps = PCPSAcquisition(
            code=code,
            code_rate_hz=self.code_generator.descriptor.code_rate_hz,
            fs_hz=self.fs_hz,
            code_length=self.code_generator.descriptor.code_length,
            coherent_integration_ms=self.coherent_integration_ms,
            num_noncoherent=self.num_noncoherent,
            detection_threshold=self.detection_threshold,
            fft_backend=self.fft_backend,
        )

        # Override Doppler grid if needed
        from .doppler import DopplerGrid
        pcps.doppler_grid = DopplerGrid.create(
            search_range_hz=self.doppler_search_range_hz,
            coherent_integration_ms=self.coherent_integration_ms,
        )

        return pcps.acquire(self.signal_data, prn)