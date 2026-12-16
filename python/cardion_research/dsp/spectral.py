"""Spectral measurements.

Used descriptively only. A cardiac-band power ratio is a measure of where
energy sits in the spectrum; it is not evidence that a heartbeat is present.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


class SpectralError(ValueError):
    """Raised when a spectrum cannot be computed."""


def welch_psd(
    x: np.ndarray,
    fs_hz: float,
    nperseg_s: float = 8.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density with a length-aware segment size."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 8:
        raise SpectralError("need at least 8 samples to estimate a spectrum")
    if fs_hz <= 0:
        raise SpectralError("fs_hz must be positive")
    if not 0 <= overlap < 1:
        raise SpectralError("overlap must lie in [0, 1)")

    nperseg = int(round(nperseg_s * fs_hz))
    nperseg = max(8, min(nperseg, x.size))
    noverlap = int(round(nperseg * overlap))
    noverlap = min(noverlap, nperseg - 1)
    frequencies, power = scipy_signal.welch(
        x,
        fs=fs_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    return frequencies, power


def band_power(frequencies: np.ndarray, power: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Integrate spectral density over a band."""
    if high_hz <= low_hz:
        raise SpectralError("high_hz must exceed low_hz")
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(power[mask], frequencies[mask]))


def dominant_frequency(
    frequencies: np.ndarray,
    power: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(mask):
        return float("nan")
    band_frequencies = frequencies[mask]
    band_power_values = power[mask]
    if band_power_values.size == 0:
        return float("nan")
    return float(band_frequencies[int(np.argmax(band_power_values))])


def spectral_entropy(frequencies: np.ndarray, power: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Normalised Shannon entropy of the spectrum inside a band."""
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    values = power[mask]
    total = float(np.sum(values))
    if total <= 0:
        return float("nan")
    probabilities = values / total
    probabilities = probabilities[probabilities > 0]
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    normaliser = np.log(max(probabilities.size, 2))
    return float(entropy / normaliser) if normaliser > 0 else float("nan")


def spectral_summary(
    x: np.ndarray,
    fs_hz: float,
    cardiac_band: tuple[float, float] = (0.8, 2.0),
    respiratory_band: tuple[float, float] = (0.15, 0.5),
    reference_band: tuple[float, float] = (0.5, 30.0),
    nperseg_s: float = 8.0,
) -> dict:
    """Band-power ratios and dominant frequency, for descriptive reporting."""
    frequencies, power = welch_psd(x, fs_hz, nperseg_s=nperseg_s)
    reference = band_power(frequencies, power, *reference_band)
    cardiac = band_power(frequencies, power, *cardiac_band)
    respiratory = band_power(frequencies, power, *respiratory_band)
    nyquist = fs_hz / 2.0
    high_band = (min(30.0, nyquist * 0.95), nyquist * 0.99)
    high = band_power(frequencies, power, *high_band) if high_band[1] > high_band[0] else 0.0

    return {
        "total_power": float(np.trapezoid(power, frequencies)),
        "reference_power": reference,
        "cardiac_power": cardiac,
        "cardiac_band_ratio": cardiac / reference if reference > 0 else float("nan"),
        "respiratory_band_ratio": respiratory / reference if reference > 0 else float("nan"),
        "high_band_ratio": high / reference if reference > 0 else float("nan"),
        "dominant_frequency_hz": dominant_frequency(frequencies, power, *reference_band),
        "cardiac_dominant_frequency_hz": dominant_frequency(frequencies, power, *cardiac_band),
        "spectral_entropy": spectral_entropy(frequencies, power, *reference_band),
        "n_frequencies": int(frequencies.size),
    }
