"""Timestamp analysis: sampling-rate estimation, gaps, jitter, segmentation.

Everything here is a *measurement*. Thresholds live in ``qc.flags`` so that
measurements can be recomputed and reinterpreted without re-reading 891 MB of
CSV files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RateEstimate:
    """Sampling-rate measurements for one recording."""

    fs_median_hz: float
    fs_iqr_hz: float
    fs_slope_hz: float
    fs_window_cv: float
    fs_min_hz: float
    fs_max_hz: float
    dt_min_s: float
    dt_max_s: float
    jitter_cv: float
    n_windows: int


@dataclass(frozen=True)
class GapReport:
    count: int
    max_s: float
    total_s: float
    indices: np.ndarray  # index i means the gap lies between i and i+1


def interval_seconds(time_ns: np.ndarray) -> np.ndarray:
    """Inter-sample intervals in seconds."""
    time_ns = np.asarray(time_ns)
    if time_ns.size < 2:
        raise ValueError("need at least two timestamps to compute intervals")
    return np.diff(time_ns.astype(np.int64)).astype(np.float64) / 1e9


def count_nonmonotonic(time_ns: np.ndarray) -> int:
    """Number of negative inter-sample intervals."""
    time_ns = np.asarray(time_ns)
    if time_ns.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(time_ns.astype(np.int64)) < 0))


def count_duplicate_timestamps(time_ns: np.ndarray) -> int:
    time_ns = np.asarray(time_ns)
    if time_ns.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(time_ns.astype(np.int64)) == 0))


def _windowed_rates(time_ns: np.ndarray, window_s: float) -> np.ndarray:
    """Sampling rate measured inside consecutive fixed windows.

    Only windows that are actually covered by data are returned. The last
    window is usually partial: treating it as a full window would divide a
    small sample count by a full window length and fabricate a rate collapse.
    """
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    t = (time_ns.astype(np.int64) - int(time_ns[0])) / 1e9
    total = float(t[-1])
    if total <= 0:
        return np.empty(0, dtype=np.float64)

    n_windows = max(1, int(np.ceil(total / window_s)))
    edges = np.minimum(
        np.arange(n_windows + 1, dtype=np.float64) * window_s, total
    )
    edges = np.maximum.accumulate(edges)
    counts, _ = np.histogram(t, bins=edges)
    durations = np.diff(edges)

    # Only windows whose duration equals the nominal window are used. A
    # partial window would divide a small sample count by a full window length
    # and fabricate a rate collapse; a near-full window carries a boundary
    # bias of one sample per window.
    usable = np.isclose(durations, window_s, rtol=1e-9, atol=0.0)
    if not np.any(usable):
        return np.empty(0, dtype=np.float64)
    return counts[usable] / durations[usable]


def estimate_rate(time_ns: np.ndarray, window_s: float = 10.0) -> RateEstimate:
    """Estimate sampling frequency from timestamps in several independent ways.

    Three estimators are reported because they fail differently:

    * median interval - robust to a few irregular samples, blind to drift;
    * regression slope - sensitive to slow drift, robust to jitter;
    * windowed rates - exposes within-recording changes in delivery rate.
    """
    time_ns = np.asarray(time_ns)
    if time_ns.size < 2:
        raise ValueError("need at least two timestamps to estimate a rate")

    dt = interval_seconds(time_ns)
    dt_finite = dt[np.isfinite(dt) & (dt > 0)]
    if dt_finite.size == 0:
        raise ValueError("no positive inter-sample intervals")

    median_dt = float(np.median(dt_finite))
    q75, q25 = np.percentile(dt_finite, [75, 25])
    fs_median = 1.0 / median_dt

    t = (time_ns.astype(np.int64) - int(time_ns[0])) / 1e9
    index = np.arange(time_ns.size, dtype=np.float64)
    slope = float(np.polyfit(index, t, 1)[0])
    fs_slope = 1.0 / slope if slope > 0 else float("nan")

    rates = _windowed_rates(time_ns, window_s)
    if rates.size >= 2 and float(np.mean(rates)) > 0:
        fs_window_cv = float(np.std(rates) / np.mean(rates))
    else:
        fs_window_cv = 0.0

    return RateEstimate(
        fs_median_hz=float(fs_median),
        fs_iqr_hz=float((q75 - q25) / median_dt**2) if median_dt > 0 else float("nan"),
        fs_slope_hz=float(fs_slope),
        fs_window_cv=fs_window_cv,
        fs_min_hz=float(1.0 / dt_finite.max()),
        fs_max_hz=float(1.0 / dt_finite.min()),
        dt_min_s=float(dt_finite.min()),
        dt_max_s=float(dt_finite.max()),
        jitter_cv=float(np.std(dt_finite) / np.mean(dt_finite)),
        n_windows=int(rates.size),
    )


def find_gaps(
    time_ns: np.ndarray,
    fs_median_hz: float,
    rel_factor: float = 3.0,
    abs_floor_s: float = 0.05,
) -> GapReport:
    """Locate intervals that are long enough to imply missing samples."""
    if fs_median_hz <= 0:
        raise ValueError("fs_median_hz must be positive")
    dt = interval_seconds(time_ns)
    median_dt = 1.0 / fs_median_hz
    threshold = max(rel_factor * median_dt, abs_floor_s)
    indices = np.flatnonzero(dt > threshold)
    if indices.size == 0:
        return GapReport(0, 0.0, 0.0, indices)
    excess = dt[indices] - median_dt
    return GapReport(
        count=int(indices.size),
        max_s=float(dt[indices].max()),
        total_s=float(excess.sum()),
        indices=indices,
    )


def split_segments(n_samples: int, gap_indices: np.ndarray) -> list[tuple[int, int]]:
    """Split ``[0, n)`` into contiguous segments at the given gap boundaries.

    Segment bounds are half-open (``start``, ``stop``).
    """
    n_samples = int(n_samples)
    if n_samples <= 0:
        return []
    gaps = sorted({int(i) for i in np.asarray(gap_indices).ravel() if 0 <= int(i) < n_samples - 1})
    segments: list[tuple[int, int]] = []
    start = 0
    for index in gaps:
        stop = index + 1
        if stop > start:
            segments.append((start, stop))
        start = stop
    if start < n_samples:
        segments.append((start, n_samples))
    return segments


def longest_segment(n_samples: int, gap_indices: np.ndarray) -> tuple[int, int, int]:
    """Return ``(n_segments, longest_length, longest_index)``."""
    segments = split_segments(n_samples, gap_indices)
    if not segments:
        return 0, 0, -1
    lengths = [stop - start for start, stop in segments]
    best = int(np.argmax(lengths))
    return len(segments), int(lengths[best]), best
