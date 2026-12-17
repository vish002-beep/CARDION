"""Exploratory motion estimation from the accelerometer alone.

No gyroscope is available in MSCardio, so motion cannot be separated from
cardiac vibration by sensing modality. Everything here is a coarse proxy used
to mark windows where the signal is dominated by gross movement. It is not a
validated motion-artifact classifier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotionProfile:
    window_s: float
    rms: np.ndarray
    jerk: np.ndarray
    motion_fraction: float
    motion_threshold: float


def _windowed_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float64, copy=True)
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="same")


def _local_mean_valid(values: np.ndarray, window: int) -> np.ndarray:
    """Sliding mean dividing by actual in-bounds count so constant offsets vanish identically."""
    n = int(values.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if window <= 1:
        return values.astype(np.float64, copy=True)
    left = window // 2
    right = window - 1 - left
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(values, out=csum[1:])
    indices = np.arange(n)
    starts = np.maximum(0, indices - left)
    stops = np.minimum(n, indices + right + 1)
    return (csum[stops] - csum[starts]) / (stops - starts)


def motion_profile(
    xyz: np.ndarray,
    fs_hz: float,
    window_s: float = 0.5,
    factor: float = 3.0,
    *,
    remove_gravity: bool = False,
) -> MotionProfile:
    """Compute a rolling motion proxy and the fraction above threshold.

    The proxy is the rolling RMS of the acceleration magnitude relative to the
    recording's own median RMS. When ``remove_gravity`` is True, each axis's
    sliding local mean is subtracted before computing magnitude so static
    gravitational acceleration does not dominate the baseline threshold.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected an (n, 3) array of accelerometer samples")
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")

    window = max(1, int(round(window_s * fs_hz)))
    if remove_gravity:
        dynamic_x = xyz[:, 0] - _local_mean_valid(xyz[:, 0], window)
        dynamic_y = xyz[:, 1] - _local_mean_valid(xyz[:, 1], window)
        dynamic_z = xyz[:, 2] - _local_mean_valid(xyz[:, 2], window)
        magnitude = np.sqrt(dynamic_x**2 + dynamic_y**2 + dynamic_z**2)
    else:
        magnitude = np.sqrt(np.sum(xyz**2, axis=1))
    rms = np.sqrt(np.maximum(_windowed_mean(magnitude**2, window), 0.0))

    jerk_magnitude = np.abs(np.diff(magnitude, prepend=magnitude[0]))
    jerk = _windowed_mean(jerk_magnitude, window)

    baseline = float(np.median(rms)) if rms.size else 0.0
    threshold = factor * baseline if baseline > 0 else float("inf")
    motion_fraction = float(np.count_nonzero(rms > threshold) / rms.size) if rms.size else 0.0

    return MotionProfile(
        window_s=window_s,
        rms=rms,
        jerk=jerk,
        motion_fraction=motion_fraction,
        motion_threshold=threshold,
    )


def motion_mask(
    xyz: np.ndarray,
    fs_hz: float,
    window_s: float = 0.5,
    factor: float = 3.0,
) -> np.ndarray:
    """Boolean mask, ``True`` where the sample is classified as motion."""
    profile = motion_profile(xyz, fs_hz, window_s=window_s, factor=factor)
    return profile.rms > profile.motion_threshold


def valid_segments(mask: np.ndarray, min_samples: int = 1) -> list[tuple[int, int]]:
    """Contiguous runs of ``False`` in ``mask``, as half-open bounds."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    valid = ~mask
    edges = np.diff(np.concatenate(([0], valid.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    segments = [(int(a), int(b)) for a, b in zip(starts, stops) if (b - a) >= min_samples]
    return segments


def longest_valid_segment(mask: np.ndarray, min_samples: int = 1) -> tuple[int, int] | None:
    segments = valid_segments(mask, min_samples=min_samples)
    if not segments:
        return None
    return max(segments, key=lambda bounds: bounds[1] - bounds[0])
