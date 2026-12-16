"""Amplitude-domain signal measurements.

These are measurements only. No claim is made that any value here indicates
the presence or absence of a cardiac signal: a recording can be technically
clean and contain no heartbeat information at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxisStats:
    std: float
    rms: float
    p999_abs: float
    n_unique: int
    quant_step: float


@dataclass(frozen=True)
class SignalStats:
    std_x: float
    std_y: float
    std_z: float
    rms_mag: float
    amp_p999: float
    duplicate_sample_frac: float
    longest_flat_run: int
    flatline_axis_count: int
    clip_fraction: float
    clip_count: int
    quant_step_min: float
    n_unique_min: int


def axis_stats(values: np.ndarray) -> AxisStats:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot compute axis statistics on an empty array")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("axis contains no finite values")
    unique = np.unique(finite)
    quant_step = float(np.min(np.diff(unique))) if unique.size > 1 else 0.0
    return AxisStats(
        std=float(np.std(finite)),
        rms=float(np.sqrt(np.mean(finite**2))),
        p999_abs=float(np.percentile(np.abs(finite), 99.9)),
        n_unique=int(unique.size),
        quant_step=quant_step,
    )


def duplicate_runs(xyz: np.ndarray) -> tuple[float, int]:
    """Fraction of consecutive identical sample pairs, and the longest run.

    Each sample is compared with the immediately preceding sample; a run
    length of two means one value was delivered twice. A device that repeats
    every sample reports roughly twice the information rate its content
    actually carries. The nominal sampling frequency computed from timestamps
    would not reveal that on its own.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[0] < 2:
        return 0.0, 0
    same = np.all(np.diff(xyz, axis=0) == 0.0, axis=1)
    if same.size == 0:
        return 0.0, 0
    fraction = float(np.count_nonzero(same) / same.size)

    as_int = same.astype(np.int8)
    edges = np.diff(np.concatenate(([0], as_int, [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    longest = int((stops - starts).max()) if starts.size else 0
    return fraction, longest


def clip_fraction(xyz: np.ndarray) -> tuple[float, int]:
    """Fraction of samples sitting exactly at an axis extreme.

    Saturation shows up as many samples sharing the same extreme value. A
    handful of samples at the maximum is normal; a rail is not.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.size == 0:
        return 0.0, 0
    worst_fraction = 0.0
    worst_count = 0
    for column in range(xyz.shape[1]):
        values = xyz[:, column]
        peak = float(np.max(np.abs(values)))
        if peak <= 0:
            continue
        count = int(np.count_nonzero(np.abs(values) == peak))
        fraction = count / values.size
        if fraction > worst_fraction:
            worst_fraction = fraction
            worst_count = count
    return float(worst_fraction), int(worst_count)


def signal_stats(xyz: np.ndarray, flatline_std: float = 1e-6) -> SignalStats:
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("expected an (n, 3) array of accelerometer samples")
    if xyz.shape[0] == 0:
        raise ValueError("cannot compute signal statistics on an empty recording")

    stats = [axis_stats(xyz[:, i]) for i in range(3)]
    magnitude = np.sqrt(np.sum(xyz**2, axis=1))
    dup_fraction, longest = duplicate_runs(xyz)
    clip_frac, clip_count = clip_fraction(xyz)

    return SignalStats(
        std_x=stats[0].std,
        std_y=stats[1].std,
        std_z=stats[2].std,
        rms_mag=float(np.sqrt(np.mean(magnitude**2))),
        amp_p999=float(np.percentile(np.abs(xyz), 99.9)),
        duplicate_sample_frac=dup_fraction,
        longest_flat_run=longest,
        flatline_axis_count=int(sum(1 for s in stats if s.std < flatline_std)),
        clip_fraction=clip_frac,
        clip_count=clip_count,
        quant_step_min=float(min(s.quant_step for s in stats)),
        n_unique_min=int(min(s.n_unique for s in stats)),
    )


def gravity_estimate(raw_xyz: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean acceleration vector and its magnitude, from uncalibrated data.

    Used only as a descriptive check that the signal carries a gravity offset
    consistent with m/s^2, and to record device orientation at capture time.
    """
    raw_xyz = np.asarray(raw_xyz, dtype=np.float64)
    if raw_xyz.ndim != 2 or raw_xyz.shape[0] == 0:
        raise ValueError("expected a non-empty (n, 3) array")
    mean_vector = raw_xyz.mean(axis=0)
    magnitude = float(np.linalg.norm(mean_vector))
    if magnitude > 0:
        direction = mean_vector / magnitude
    else:
        direction = np.zeros(3, dtype=np.float64)
    return magnitude, direction
