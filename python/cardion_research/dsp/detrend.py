"""Detrending and gravity handling.

``scg.csv`` already appears to have gravity removed, but the processing that
produced it is undocumented. ``uncalibrated_scg.csv`` retains gravity. Both
are kept available; nothing here overwrites the source data.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


def detrend_mean(x: np.ndarray) -> np.ndarray:
    """Subtract the mean."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    return x - float(np.mean(x))


def detrend_linear(x: np.ndarray) -> np.ndarray:
    """Remove a fitted linear trend.

    Appropriate for slow baseline drift; does not handle step changes.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return detrend_mean(x)
    return scipy_signal.detrend(x, type="linear")


def detrend_savgol(x: np.ndarray, fs_hz: float, window_s: float = 0.5, polyorder: int = 2) -> np.ndarray:
    """Remove a Savitzky-Golay trend.

    Preserves waveform amplitude better than a mean subtraction when the
    baseline wanders, but the window is a parameter with no validated value.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    window = int(round(window_s * fs_hz))
    if window % 2 == 0:
        window += 1
    if window <= polyorder or window > x.size:
        return detrend_mean(x)
    trend = scipy_signal.savgol_filter(x, window_length=window, polyorder=polyorder)
    return x - trend


def remove_gravity(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the mean acceleration vector from a raw (gravity-retaining) trace."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected an (n, 3) array")
    if xyz.shape[0] == 0:
        raise ValueError("cannot remove gravity from an empty recording")
    mean_vector = xyz.mean(axis=0)
    return xyz - mean_vector, mean_vector


def magnitude_trace(xyz: np.ndarray) -> np.ndarray:
    """Acceleration magnitude with its mean removed.

    The magnitude is strictly non-negative, so the mean is subtracted before
    any spectral analysis; otherwise the DC term dominates.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected an (n, 3) array")
    if xyz.shape[0] == 0:
        raise ValueError("cannot compute magnitude of an empty recording")
    magnitude = np.sqrt(np.sum(xyz**2, axis=1))
    return magnitude - float(np.mean(magnitude))


def gravity_aligned_axis(xyz: np.ndarray, gravity_direction: np.ndarray) -> np.ndarray:
    """Project the signal onto the gravity direction.

    Gives a dorsoventral-like component that is independent of how the phone
    was rotated about that axis. Orientation metadata is not recorded by the
    dataset, so this is one of the few rotation-invariant views available.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    direction = np.asarray(gravity_direction, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError("gravity direction must be non-zero")
    return xyz @ (direction / norm)
