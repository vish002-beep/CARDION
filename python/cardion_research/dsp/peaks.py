"""Candidate peak detection.

Naming is deliberate. A detected peak is a *candidate*: MSCardio provides no
beat annotations, so there is no way in this phase to establish that a peak
corresponds to a cardiac event. Nothing here produces a heart-rate measurement.

Two detectors are provided:

* ``adaptive`` - analytic-envelope peaks with a refractory distance and a
  prominence threshold scaled to the recording's own envelope distribution.
* ``template`` - one global median template built from the adaptive
  detections, matched by absolute correlation scaled by local RMS across the
  trace. More selective, more assumption-laden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as scipy_signal


@dataclass(frozen=True)
class PeakResult:
    indices: np.ndarray
    times_s: np.ndarray
    intervals_s: np.ndarray
    interval_cv: float
    detector: str
    threshold: float
    analyzed_duration_s: float = 0.0

    @property
    def n(self) -> int:
        return int(self.indices.size)

    @property
    def candidate_rate_per_min(self) -> float:
        """Candidate peaks per minute of analysed signal.

        Defined as ``n * 60 / analyzed_duration_s`` where ``n`` is the number
        of candidate peaks and ``analyzed_duration_s`` is the elapsed time
        spanned by the analysed segment(s), not the first-to-last peak span.
        This is a descriptive count. It is not a validated heart rate and must
        never be reported as one.
        """
        duration = float(self.analyzed_duration_s)
        if not np.isfinite(duration) or duration <= 0:
            return 0.0
        return float(self.indices.size * 60.0 / duration)


def _empty(
    detector: str,
    threshold: float = 0.0,
    reason: str = "",
    analyzed_duration_s: float = 0.0,
) -> PeakResult:
    return PeakResult(
        indices=np.empty(0, dtype=np.int64),
        times_s=np.empty(0, dtype=np.float64),
        intervals_s=np.empty(0, dtype=np.float64),
        interval_cv=0.0,
        detector=f"{detector}:{reason}" if reason else detector,
        threshold=float(threshold),
        analyzed_duration_s=float(analyzed_duration_s),
    )


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or values.size == 0:
        return values.copy()
    window = min(window, values.size)
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="same")


def envelope(x: np.ndarray, fs_hz: float, smoothing_s: float = 0.10) -> np.ndarray:
    """Smoothed analytic-envelope magnitude."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    centred = x - float(np.mean(x)) if x.size > 1 else x
    if x.size >= 8:
        magnitude = np.abs(scipy_signal.hilbert(centred))
    else:
        magnitude = np.abs(centred)
    return _moving_average(magnitude, max(1, int(round(smoothing_s * fs_hz))))


def _validate_time_axis(time_axis_s: np.ndarray | None, n_samples: int) -> np.ndarray | None:
    if time_axis_s is None:
        return None
    axis = np.asarray(time_axis_s, dtype=np.float64)
    if axis.ndim != 1:
        raise ValueError("time_axis_s must be one-dimensional")
    if axis.size != n_samples:
        raise ValueError(
            f"time_axis_s length ({axis.size}) must match signal length ({n_samples})"
        )
    if not np.all(np.isfinite(axis)):
        raise ValueError("time_axis_s contains non-finite values")
    if axis.size >= 2 and not np.all(np.diff(axis) > 0):
        raise ValueError("time_axis_s must be strictly increasing")
    return axis


def _build(
    indices: np.ndarray,
    fs_hz: float,
    detector: str,
    threshold: float,
    n_samples: int,
    time_axis_s: np.ndarray | None = None,
) -> PeakResult:
    indices = np.asarray(indices, dtype=np.int64)
    if time_axis_s is not None:
        axis = np.asarray(time_axis_s, dtype=np.float64)
        times = axis[indices]
        duration = float(axis[-1] - axis[0]) if axis.size >= 2 else 0.0
    else:
        times = indices.astype(np.float64) / float(fs_hz)
        duration = float(n_samples) / float(fs_hz)
    intervals = np.diff(times)
    if intervals.size >= 2 and float(np.mean(intervals)) > 0:
        cv = float(np.std(intervals) / np.mean(intervals))
    else:
        cv = 0.0
    return PeakResult(
        indices=indices,
        times_s=times,
        intervals_s=intervals,
        interval_cv=cv,
        detector=detector,
        threshold=float(threshold),
        analyzed_duration_s=duration,
    )


def detect_peaks_adaptive(
    x: np.ndarray,
    fs_hz: float,
    refractory_s: float = 0.30,
    k: float = 1.0,
    smoothing_s: float = 0.10,
    time_axis_s: np.ndarray | None = None,
) -> PeakResult:
    """Detect candidate peaks on the smoothed analytic envelope.

    ``k`` scales both the absolute height and the required prominence, so it
    acts as a single sensitivity knob. Larger ``k`` yields fewer, more
    conservative candidate peaks. When ``time_axis_s`` is supplied, peak times
    and intervals are taken from those recorded timestamps rather than from
    sample index divided by the median rate.
    """
    x = np.asarray(x, dtype=np.float64)
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    time_axis = _validate_time_axis(time_axis_s, x.size)
    if x.size < 8:
        return _empty("adaptive", 0.0, "too_short")

    env = envelope(x, fs_hz, smoothing_s=smoothing_s)
    global_scale = float(np.percentile(env, 95))
    if not np.isfinite(global_scale) or global_scale <= 0:
        return _empty("adaptive", 0.0, "no_envelope_scale")

    n = int(env.size)
    window_samples = max(8, int(round(4.0 * fs_hz)))
    if n <= window_samples:
        env_normalised = env / global_scale
    else:
        floor_scale = max(1e-12, 0.25 * float(np.percentile(env, 75)))
        step = max(1, window_samples // 8)
        half = window_samples // 2
        positions = list(range(0, n - 1, step))
        positions.append(n - 1)
        pos_arr = np.asarray(positions, dtype=np.float64)
        grid_scales = np.empty(len(positions), dtype=np.float64)
        for idx, pos in enumerate(positions):
            start = max(0, pos - half)
            stop = min(n, start + window_samples)
            if stop == n and stop - start < window_samples:
                start = max(0, n - window_samples)
            local_p95 = float(np.percentile(env[start:stop], 95))
            grid_scales[idx] = max(local_p95, floor_scale)
        local_scale = np.interp(np.arange(n, dtype=np.float64), pos_arr, grid_scales)
        env_normalised = env / local_scale

    distance = max(1, int(round(refractory_s * fs_hz)))
    height = 0.30 * k
    prominence = 0.10 * k

    peaks, _ = scipy_signal.find_peaks(
        env_normalised,
        distance=distance,
        height=min(height, 1.0),
        prominence=min(prominence, 1.0),
    )
    if peaks.size == 0:
        return _empty("adaptive", height, "no_candidates")
    return _build(peaks, fs_hz, "adaptive", height, x.size, time_axis_s=time_axis)


def detect_peaks_template(
    x: np.ndarray,
    fs_hz: float,
    refractory_s: float = 0.30,
    k: float = 1.0,
    half_window_s: float = 0.15,
    smoothing_s: float = 0.10,
    time_axis_s: np.ndarray | None = None,
) -> PeakResult:
    """Match one global median template built from adaptive detections.

    The template is matched by absolute correlation scaled by local RMS.
    """
    x = np.asarray(x, dtype=np.float64)
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    time_axis = _validate_time_axis(time_axis_s, x.size)

    base = detect_peaks_adaptive(
        x,
        fs_hz,
        refractory_s=refractory_s,
        k=k,
        smoothing_s=smoothing_s,
        time_axis_s=time_axis,
    )
    if base.n < 3:
        return _empty("template", 0.0, "insufficient_seed_peaks")

    half = int(round(half_window_s * fs_hz))
    if half < 2:
        return _empty("template", 0.0, "window_too_short")

    windows = [
        x[index - half : index + half + 1]
        for index in base.indices
        if index - half >= 0 and index + half + 1 <= x.size
    ]
    if len(windows) < 3:
        return _empty("template", 0.0, "insufficient_seed_windows")

    template = np.median(np.vstack(windows), axis=0)
    template = template - float(np.mean(template))
    norm = float(np.linalg.norm(template))
    if norm <= 0 or not np.isfinite(norm):
        return _empty("template", 0.0, "degenerate_template")
    template = template / norm

    score = scipy_signal.correlate(x, template, mode="same")
    width = template.size
    local_energy = _moving_average(x**2, width) * width
    denominator = np.sqrt(np.maximum(local_energy, 1e-12))
    normalised = np.abs(score) / denominator

    distance = max(1, int(round(refractory_s * fs_hz)))
    peaks, _ = scipy_signal.find_peaks(
        normalised,
        distance=distance,
        height=min(0.5 * k, 1.0),
        prominence=min(0.2 * k, 1.0),
    )
    if peaks.size == 0:
        return _empty("template", 0.5 * k, "no_candidates")
    return _build(peaks, fs_hz, "template", 0.5 * k, x.size, time_axis_s=time_axis)


def detect(
    x: np.ndarray,
    fs_hz: float,
    detector: str = "adaptive",
    refractory_s: float = 0.30,
    k: float = 1.0,
    smoothing_s: float = 0.10,
    half_window_s: float = 0.15,
    time_axis_s: np.ndarray | None = None,
) -> PeakResult:
    """Dispatch to the requested detector."""
    if detector == "adaptive":
        return detect_peaks_adaptive(
            x,
            fs_hz,
            refractory_s=refractory_s,
            k=k,
            smoothing_s=smoothing_s,
            time_axis_s=time_axis_s,
        )
    if detector == "template":
        return detect_peaks_template(
            x,
            fs_hz,
            refractory_s=refractory_s,
            k=k,
            half_window_s=half_window_s,
            smoothing_s=smoothing_s,
            time_axis_s=time_axis_s,
        )
    raise ValueError(f"unknown detector {detector!r}")


def interval_statistics(intervals_s: np.ndarray) -> dict:
    """Descriptive statistics of candidate inter-peak intervals."""
    intervals = np.asarray(intervals_s, dtype=np.float64)
    if intervals.size == 0:
        return {
            "n_intervals": 0,
            "interval_median_s": float("nan"),
            "interval_iqr_s": float("nan"),
            "interval_cv": float("nan"),
        }
    q25, median, q75 = np.percentile(intervals, [25, 50, 75])
    return {
        "n_intervals": int(intervals.size),
        "interval_median_s": float(median),
        "interval_iqr_s": float(q75 - q25),
        "interval_cv": float(np.std(intervals) / np.mean(intervals)) if np.mean(intervals) > 0 else float("nan"),
    }
