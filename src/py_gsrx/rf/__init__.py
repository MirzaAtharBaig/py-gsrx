"""RF data ingestion and spectral analysis subsystem.

MATLAB sources:
    - readRfData.m       (file I/O, format dispatch)
    - generateSpectra.m   (PSD / spectrogram)
"""
from .read_rf import RfDataReader, RfChunk
from .spectra import generate_psd, generate_spectrogram

__all__ = ["RfDataReader", "RfChunk", "generate_psd", "generate_spectrogram"]