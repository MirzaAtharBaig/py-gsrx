"""Unit tests for RF data reader."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from py_gsrx.rf.read_rf import RfDataReader, SampleFormat


class TestSampleFormat:
    def test_from_settings_int8_real(self):
        fmt = SampleFormat.from_settings(1, False)
        assert fmt == SampleFormat.INT8_REAL
        assert fmt.bytes_per_sample == 1

    def test_from_settings_int16_complex(self):
        fmt = SampleFormat.from_settings(2, True)
        assert fmt == SampleFormat.INT16_COMPLEX
        assert fmt.bytes_per_sample == 4  # 2 bytes × 2 (I+Q)

    def test_from_settings_invalid(self):
        with pytest.raises(ValueError):
            SampleFormat.from_settings(3, False)


class TestRfDataReader:
    def test_read_int8_real(self, tmp_path):
        """Write synthetic int8 file and read back."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int8)
        filepath = tmp_path / "test.bin"
        data.tofile(filepath)

        reader = RfDataReader(
            file_path=filepath,
            sample_format=SampleFormat.INT8_REAL,
            fs_hz=1.0e6,
        )

        iq = reader.read_all()
        assert len(iq) == 8
        assert iq.dtype == np.complex64
        # Real-only: Q should be 0
        np.testing.assert_array_equal(iq.real, data.astype(np.float32))
        np.testing.assert_array_equal(iq.imag, 0.0)

    def test_read_int8_complex(self, tmp_path):
        """Interleaved I/Q int8."""
        # I=1, Q=2, I=3, Q=4
        data = np.array([1, 2, 3, 4], dtype=np.int8)
        filepath = tmp_path / "test_cplx.bin"
        data.tofile(filepath)

        reader = RfDataReader(
            file_path=filepath,
            sample_format=SampleFormat.INT8_COMPLEX,
            fs_hz=1.0e6,
        )

        iq = reader.read_all()
        assert len(iq) == 2  # 4 raw bytes → 2 complex samples
        assert iq[0] == pytest.approx(1.0 + 2.0j)
        assert iq[1] == pytest.approx(3.0 + 4.0j)

    def test_chunked_iteration(self, tmp_path):
        """Verify chunk generator produces correct number of chunks."""
        num_samples = 10000
        data = np.random.randint(-128, 127, num_samples, dtype=np.int8)
        filepath = tmp_path / "test_chunks.bin"
        data.tofile(filepath)

        reader = RfDataReader(
            file_path=filepath,
            sample_format=SampleFormat.INT8_REAL,
            fs_hz=10000.0,  # 10 kHz → 1ms = 10 samples
        )

        chunks = list(reader.iter_chunks(chunk_ms=1.0))
        assert len(chunks) == 1000  # 10000 samples / 10 per chunk
        assert len(chunks[0].samples) == 10

    def test_duration_limit(self, tmp_path):
        """Duration parameter should limit samples read."""
        data = np.zeros(100000, dtype=np.int8)
        filepath = tmp_path / "test_dur.bin"
        data.tofile(filepath)

        reader = RfDataReader(
            file_path=filepath,
            sample_format=SampleFormat.INT8_REAL,
            fs_hz=1.0e6,
            duration_ms=5.0,  # Only 5ms = 5000 samples
        )

        assert reader.total_samples == 5000