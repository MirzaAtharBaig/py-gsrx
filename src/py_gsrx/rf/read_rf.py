"""Memory-mapped RF binary file reader.

Ports: readRfData.m (lines 1-87)

Supports:
    - Interleaved real I/Q (int8, int16, float32)
    - Complex interleaved (int8+int8j, int16+int16j, float32+float32j)
    - Chunked streaming via generator protocol
    - numpy.memmap for zero-copy access to large files

Key MATLAB mappings:
    settings.sampleSize     -> SampleFormat enum
    settings.complexData    -> is_complex flag
    settings.numberOfMs     -> duration_ms
    settings.samplingFreq   -> fs_hz
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger("py_gsrx.rf")


class SampleFormat(Enum):
    """Maps MATLAB settings.sampleSize + settings.complexData to numpy dtype.

    MATLAB readRfData.m dispatch:
        sampleSize=1, complexData=0 -> 'int8'
        sampleSize=2, complexData=0 -> 'int16'
        sampleSize=4, complexData=0 -> 'float32'
        sampleSize=1, complexData=1 -> complex from int8 pairs
        sampleSize=2, complexData=1 -> complex from int16 pairs
        sampleSize=4, complexData=1 -> 'complex64' (float32 pairs)
    """
    INT8_REAL = ("int8", False)
    INT16_REAL = ("int16", False)
    FLOAT32_REAL = ("float32", False)
    INT8_COMPLEX = ("int8", True)
    INT16_COMPLEX = ("int16", True)
    FLOAT32_COMPLEX = ("float32", True)

    def __init__(self, base_dtype: str, is_complex: bool):
        self.base_dtype = base_dtype
        self.is_complex = is_complex

    @property
    def numpy_dtype(self) -> np.dtype:
        if self.is_complex and self.base_dtype == "float32":
            return np.dtype("complex64")
        return np.dtype(self.base_dtype)

    @property
    def bytes_per_sample(self) -> int:
        base = np.dtype(self.base_dtype).itemsize
        return base * 2 if self.is_complex else base

    @classmethod
    def from_settings(cls, sample_size: int, complex_data: bool) -> "SampleFormat":
        """Reconstruct from MATLAB settings fields."""
        mapping = {
            (1, False): cls.INT8_REAL,
            (2, False): cls.INT16_REAL,
            (4, False): cls.FLOAT32_REAL,
            (1, True): cls.INT8_COMPLEX,
            (2, True): cls.INT16_COMPLEX,
            (4, True): cls.FLOAT32_COMPLEX,
        }
        key = (sample_size, complex_data)
        if key not in mapping:
            raise ValueError(
                f"Unsupported sample format: sampleSize={sample_size}, "
                f"complexData={complex_data}"
            )
        return mapping[key]


@dataclass(frozen=True)
class RfChunk:
    """A single chunk of I/Q samples with metadata."""
    samples: NDArray[np.complexfloating]  # Always complex64 output
    chunk_index: int
    start_sample: int
    end_sample: int
    timestamp_ms: float  # Milliseconds from file start


@dataclass
class RfDataReader:
    """Memory-mapped RF file reader with chunked streaming.

    MATLAB equivalent: readRfData.m

    Usage:
        reader = RfDataReader(
            file_path="data/gps_l1_5ms.bin",
            sample_format=SampleFormat.INT8_COMPLEX,
            fs_hz=5.0e6,
            duration_ms=5.0,
        )
        # Full read (small files)
        iq = reader.read_all()

        # Chunked streaming (large files)
        for chunk in reader.iter_chunks(chunk_ms=1.0):
            process(chunk.samples)
    """

    file_path: Union[str, Path]
    sample_format: SampleFormat
    fs_hz: float
    duration_ms: float = 0.0  # 0 = read entire file
    skip_bytes: int = 0  # Header offset (MATLAB: settings.skipNumberOfBytes)

    # Internal state
    _mmap: Optional[np.memmap] = field(default=None, init=False, repr=False)
    _total_samples: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        self.file_path = Path(self.file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"RF file not found: {self.file_path}")

        file_size = os.path.getsize(self.file_path) - self.skip_bytes
        bytes_per_sample = self.sample_format.bytes_per_sample
        self._total_samples = file_size // bytes_per_sample

        if self.duration_ms > 0:
            requested = int(self.fs_hz * self.duration_ms / 1000.0)
            self._total_samples = min(self._total_samples, requested)

        logger.info(
            "RF file: %s | format=%s | fs=%.3f MHz | samples=%d (%.2f ms)",
            self.file_path.name,
            self.sample_format.name,
            self.fs_hz / 1e6,
            self._total_samples,
            self._total_samples / self.fs_hz * 1000.0,
        )

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def duration_seconds(self) -> float:
        return self._total_samples / self.fs_hz

    def _open_mmap(self) -> np.memmap:
        """Open memory-mapped view of the raw binary file."""
        if self._mmap is None:
            raw_dtype = self.sample_format.numpy_dtype
            self._mmap = np.memmap(
                self.file_path,
                dtype=raw_dtype,
                mode="r",
                offset=self.skip_bytes,
                shape=(self._total_samples * (2 if self.sample_format.is_complex
                                             and self.sample_format.base_dtype != "float32"
                                             else 1),),
            )
        return self._mmap

    def _to_complex(self, raw: NDArray) -> NDArray[np.complexfloating]:
        """Convert raw samples to complex64 I/Q.

        MATLAB readRfData.m lines 40-70:
            if complexData
                data = data(1:2:end) + 1i*data(2:2:end);
            end
        """
        if self.sample_format.is_complex:
            if self.sample_format.base_dtype == "float32":
                # Already complex64 in file
                return raw.astype(np.complex64)
            else:
                # Interleaved I, Q pairs
                i_samples = raw[0::2].astype(np.float32)
                q_samples = raw[1::2].astype(np.float32)
                return (i_samples + 1j * q_samples).astype(np.complex64)
        else:
            # Real-only: treat as I channel, Q=0
            return raw.astype(np.complex64)

    def read_all(self) -> NDArray[np.complexfloating]:
        """Read entire file into memory as complex64.

        WARNING: For files > 1 GB, use iter_chunks() instead.
        """
        mmap = self._open_mmap()
        raw = np.array(mmap[:])  # Copy out of mmap
        return self._to_complex(raw)

    def read_range(
        self, start_sample: int, num_samples: int
    ) -> NDArray[np.complexfloating]:
        """Read a specific sample range (zero-copy via mmap slice)."""
        mmap = self._open_mmap()

        if self.sample_format.is_complex and self.sample_format.base_dtype != "float32":
            raw_start = start_sample * 2
            raw_end = (start_sample + num_samples) * 2
            raw = np.array(mmap[raw_start:raw_end])
        else:
            raw = np.array(mmap[start_sample : start_sample + num_samples])

        return self._to_complex(raw)

    def iter_chunks(
        self, chunk_ms: float = 1.0
    ) -> Generator[RfChunk, None, None]:
        """Yield successive chunks of I/Q data.

        MATLAB equivalent: The loop structure in acquireSignal.m
        that processes data in coherent integration intervals.

        Args:
            chunk_ms: Duration of each chunk in milliseconds.

        Yields:
            RfChunk with complex64 samples and timing metadata.
        """
        samples_per_chunk = int(self.fs_hz * chunk_ms / 1000.0)
        num_chunks = self._total_samples // samples_per_chunk

        logger.debug(
            "Chunked iteration: %d chunks × %d samples (%.1f ms each)",
            num_chunks, samples_per_chunk, chunk_ms,
        )

        for idx in range(num_chunks):
            start = idx * samples_per_chunk
            end = start + samples_per_chunk
            samples = self.read_range(start, samples_per_chunk)
            yield RfChunk(
                samples=samples,
                chunk_index=idx,
                start_sample=start,
                end_sample=end,
                timestamp_ms=idx * chunk_ms,
            )

    def close(self):
        """Release mmap resources."""
        if self._mmap is not None:
            del self._mmap
            self._mmap = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()