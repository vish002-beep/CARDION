"""Experimental PPG candidate pulse-peak analysis and rate estimation.

This stage consumes quality-assessed, preprocessed gap-free PPG segments. It
detects candidate systolic peaks directly on each usable segment's filtered
optical waveform using a PPG-specific robust amplitude-ratio peak rule and
configurable polarity handling, forms intervals only between candidates from the
same segment (never across a missing span, gap, or interruption), and reports an
explicitly experimental rate estimate only when configured temporal-consistency
and evidence rules are met.

The estimate is not a validated pulse or heartbeat detection and is not a
clinical measurement. Candidate peaks may be dicrotic-notch/diastolic false
detections or noise, and true systolic pulses may be missed. When evidence is
insufficient, inconsistent, out of range, or stale, the result is explicitly
``unavailable`` with a reason code and diagnostics.

This module does not reuse SCG's PCA-dominant-axis/envelope peak detector or
SCG's spacing thresholds: PPG operates on its single filtered optical channel.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import signal as scipy_signal

from ..engine_contracts import (
    EstimateStatus,
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from .config import PPGConfig
from .preprocessing import PPGPreprocessResult
from .quality import PPGQualityResult


@dataclass(frozen=True)
class PPGEstimationResult:
    """Result of one PPG experimental estimation pass.

    ``heart_rate_bpm`` is present exactly when ``estimate_status`` is
    ``experimental_estimate``. Otherwise it is ``None`` and ``reason_code`` is
    set. The marker ``experimental_only`` is always ``True``.
    """

    processing_mode: ProcessingMode
    config_digest: str
    estimate_status: EstimateStatus
    heart_rate_bpm: float | None
    quality_category: QualityCategory
    quality_score: float | None
    measurement_timestamp_s: float | None
    analyzed_duration_s: float
    analyzed_sample_count: int
    reason_code: UnavailableReason | None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    experimental_only: bool = True

    def __post_init__(self) -> None:
        if self.experimental_only is not True:
            raise ValueError("experimental_only must remain True")
        if not isinstance(self.processing_mode, ProcessingMode):
            raise ValueError("processing_mode must be a ProcessingMode value")
        if not isinstance(self.config_digest, str) or not self.config_digest.strip():
            raise ValueError("config_digest must be a non-empty string")
        if not isinstance(self.estimate_status, EstimateStatus):
            raise ValueError("estimate_status must be an EstimateStatus value")
        if not isinstance(self.quality_category, QualityCategory):
            raise ValueError("quality_category must be a QualityCategory value")
        if self.reason_code is not None and not isinstance(
            self.reason_code, UnavailableReason
        ):
            raise ValueError("reason_code must be an UnavailableReason or None")
        if not isinstance(self.diagnostics, Mapping) or any(
            not isinstance(key, str) for key in self.diagnostics
        ):
            raise ValueError("diagnostics must be a mapping with string keys")
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        if not _is_finite_number(self.analyzed_duration_s) or self.analyzed_duration_s < 0:
            raise ValueError("analyzed_duration_s must be finite and >= 0")
        if (
            isinstance(self.analyzed_sample_count, bool)
            or not isinstance(self.analyzed_sample_count, int)
            or self.analyzed_sample_count < 0
        ):
            raise ValueError("analyzed_sample_count must be a non-negative integer")
        if self.measurement_timestamp_s is not None and not _is_finite_number(
            self.measurement_timestamp_s
        ):
            raise ValueError("measurement_timestamp_s must be finite or None")
        if self.quality_category is QualityCategory.UNRATED:
            if self.quality_score is not None:
                raise ValueError("quality_score must be None when unrated")
        elif not _is_finite_number(self.quality_score) or not 0.0 <= float(
            self.quality_score
        ) <= 1.0:
            raise ValueError("rated quality requires finite quality_score in [0, 1]")

        if self.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE:
            if not _is_finite_number(self.heart_rate_bpm) or self.heart_rate_bpm <= 0:
                raise ValueError(
                    "experimental estimate requires finite positive heart_rate_bpm"
                )
            if self.reason_code is not None:
                raise ValueError("reason_code must be None for an estimate")
            if self.measurement_timestamp_s is None:
                raise ValueError("experimental estimate requires measurement_timestamp_s")
            if self.quality_category is QualityCategory.UNRATED:
                raise ValueError("experimental estimate requires rated quality")
            if self.analyzed_duration_s <= 0 or self.analyzed_sample_count <= 0:
                raise ValueError(
                    "experimental estimate requires positive analyzed duration and samples"
                )
        else:
            if self.heart_rate_bpm is not None:
                raise ValueError("heart_rate_bpm must be None when unavailable")
            if self.reason_code is None:
                raise ValueError("unavailable result requires reason_code")


def estimate_ppg(
    preprocessed: PPGPreprocessResult,
    quality: PPGQualityResult,
    config: PPGConfig,
    *,
    now_s: float | None = None,
) -> PPGEstimationResult:
    """Estimate an experimental PPG rate from quality-usable segments.

    ``now_s`` is an optional current-time stamp on the same seconds clock as
    the input timestamps. When supplied, an estimate whose last candidate peak
    is older than ``config.estimation.stale_after_s`` is returned as unavailable
    with ``estimate_stale``. When omitted, staleness is not evaluated.
    """
    if not isinstance(preprocessed, PPGPreprocessResult):
        raise TypeError("preprocessed must be a PPGPreprocessResult instance")
    if not isinstance(quality, PPGQualityResult):
        raise TypeError("quality must be a PPGQualityResult instance")
    if not isinstance(config, PPGConfig):
        raise TypeError("config must be a PPGConfig instance")
    mode = config.processing_mode
    if (
        preprocessed.processing_mode is not mode
        or quality.processing_mode is not mode
    ):
        raise ValueError("preprocessing, quality, and config processing modes differ")
    if now_s is not None and (
        isinstance(now_s, (bool, np.bool_)) or not _is_finite_number(now_s)
    ):
        raise ValueError("now_s must be finite or None")

    digest = config.digest()
    nominal_fs_raw = preprocessed.diagnostics.get("nominal_sampling_rate_hz")
    if not _is_finite_number(nominal_fs_raw) or float(nominal_fs_raw) <= 0:
        raise ValueError("preprocessing diagnostics lack a valid nominal sampling rate")
    nominal_fs = float(nominal_fs_raw)
    effective_fs_raw = preprocessed.diagnostics.get("effective_sampling_rate_hz")
    effective_fs = (
        float(effective_fs_raw)
        if _is_finite_number(effective_fs_raw) and float(effective_fs_raw) > 0
        else None
    )

    experiment = config.estimation
    min_interval_s = 60.0 / float(experiment.max_bpm)
    max_interval_s = 60.0 / float(experiment.min_bpm)
    diagnostics: dict[str, Any] = {
        "stage": "estimation",
        "config_digest": digest,
        "processing_mode": mode.value,
        "nominal_sampling_rate_hz": nominal_fs,
        "effective_sampling_rate_hz": effective_fs,
        "quality_reason_code": (
            quality.reason_code.value if quality.reason_code is not None else None
        ),
        "usable_segment_indices": list(quality.usable_segment_indices),
        "n_usable_segments": len(quality.usable_segment_indices),
        "min_bpm": float(experiment.min_bpm),
        "max_bpm": float(experiment.max_bpm),
        "min_interval_s": float(min_interval_s),
        "max_interval_s": float(max_interval_s),
        "min_interval_count": int(experiment.min_interval_count),
        "max_interval_cv": float(experiment.max_interval_cv),
        "refractory_s": float(min_interval_s),
        "polarity_setting": experiment.polarity,
        "min_prominence_ratio": float(experiment.min_prominence_ratio),
        "min_height_ratio": float(experiment.min_height_ratio),
        "n_segments_detected": 0,
        "n_candidates_total": 0,
        "n_intervals_total": 0,
        "n_intervals_too_short": 0,
        "n_intervals_too_long": 0,
        "n_cross_gap_intervals": 0,
        "interval_cv": None,
        "interval_mean_s": None,
        "interval_median_s": None,
        "segment_candidates": [],
        "stale_evaluated": now_s is not None,
        "now_s": float(now_s) if now_s is not None else None,
        "stale_after_s": float(experiment.stale_after_s),
        "stale_age_s": None,
        "stale": False,
    }

    if not quality.usable_segment_indices:
        reason = (
            quality.reason_code
            if quality.reason_code is not None
            else UnavailableReason.SIGNAL_QUALITY
        )
        diagnostics["unavailable_detail"] = "no quality-usable segments"
        return _unavailable(
            mode=mode,
            digest=digest,
            reason=reason,
            quality_category=quality.quality_category,
            quality_score=quality.quality_score,
            measurement_timestamp_s=None,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
            diagnostics=diagnostics,
        )

    if effective_fs is None:
        raise ValueError("preprocessing diagnostics lack a valid effective sampling rate")

    segment_by_index = {
        segment.segment_index: segment for segment in preprocessed.segments
    }
    usable_segments = []
    for index in quality.usable_segment_indices:
        if index not in segment_by_index:
            raise ValueError(
                f"quality references segment_index {index} not present in preprocessing"
            )
        usable_segments.append(segment_by_index[index])
    usable_segments.sort(
        key=lambda segment: (segment.start_sample, segment.segment_index)
    )

    all_intervals: list[float] = []
    segment_times: list[np.ndarray] = []
    total_candidates = 0
    last_candidate_timestamp: float | None = None
    segment_candidate_diagnostics: list[dict[str, Any]] = []
    analyzed_duration_s = float(sum(segment.duration_s for segment in usable_segments))
    analyzed_sample_count = int(
        sum(segment.stop_sample - segment.start_sample for segment in usable_segments)
    )
    distance_samples = max(1, int(round(min_interval_s * effective_fs)))

    for segment in usable_segments:
        detection = _detect_segment_peaks(
            segment=segment,
            config=config,
            effective_fs=effective_fs,
            min_interval_s=min_interval_s,
            distance_samples=distance_samples,
        )
        times = detection["candidate_times_s"]
        segment_times.append(times)
        intervals = (
            np.diff(times) if times.size >= 2 else np.empty(0, dtype=np.float64)
        )
        all_intervals.extend(float(value) for value in intervals)
        total_candidates += int(times.size)
        if times.size:
            last_candidate_timestamp = float(times[-1])
            diagnostics["n_segments_detected"] += 1
        segment_candidate_diagnostics.append(
            {
                "segment_index": int(segment.segment_index),
                "start_sample": int(segment.start_sample),
                "stop_sample": int(segment.stop_sample),
                "detector": "filtered_waveform_peaks",
                "polarity_setting": experiment.polarity,
                "polarity_sign": int(detection["polarity_sign"]),
                "skewness": detection["skewness"],
                "scale_p95_p5": detection["scale"],
                "distance_samples": int(distance_samples),
                "height_threshold": detection["height_threshold"],
                "prominence_threshold": detection["prominence_threshold"],
                "n_candidates": int(times.size),
                "n_intervals": int(intervals.size),
                "candidate_times_s": [float(value) for value in times],
            }
        )

    diagnostics["segment_candidates"] = segment_candidate_diagnostics
    diagnostics["n_candidates_total"] = int(total_candidates)
    diagnostics["n_intervals_total"] = int(len(all_intervals))
    # Intervals are formed only from consecutive candidates inside each segment.
    diagnostics["n_cross_gap_intervals"] = 0
    diagnostics["consistent_subwindow_used"] = False

    if len(all_intervals) < int(experiment.min_interval_count):
        diagnostics["unavailable_detail"] = (
            "insufficient candidate intervals: "
            f"{len(all_intervals)} < min_interval_count={experiment.min_interval_count}"
        )
        return _unavailable(
            mode=mode,
            digest=digest,
            reason=UnavailableReason.NO_CONSISTENT_ESTIMATE,
            quality_category=quality.quality_category,
            quality_score=quality.quality_score,
            measurement_timestamp_s=last_candidate_timestamp,
            analyzed_duration_s=analyzed_duration_s,
            analyzed_sample_count=analyzed_sample_count,
            diagnostics=diagnostics,
        )

    intervals = np.asarray(all_intervals, dtype=np.float64)
    if not np.all(np.isfinite(intervals)) or np.any(intervals <= 0):
        diagnostics["unavailable_detail"] = (
            "non-finite or non-positive candidate intervals"
        )
        return _unavailable(
            mode=mode,
            digest=digest,
            reason=UnavailableReason.NO_CONSISTENT_ESTIMATE,
            quality_category=quality.quality_category,
            quality_score=quality.quality_score,
            measurement_timestamp_s=last_candidate_timestamp,
            analyzed_duration_s=analyzed_duration_s,
            analyzed_sample_count=analyzed_sample_count,
            diagnostics=diagnostics,
        )

    tolerance = 1e-9
    too_short = int(np.count_nonzero(intervals < min_interval_s - tolerance))
    too_long = int(np.count_nonzero(intervals > max_interval_s + tolerance))
    diagnostics["n_intervals_too_short"] = too_short
    diagnostics["n_intervals_too_long"] = too_long

    mean_interval = float(np.mean(intervals))
    median_interval = float(np.median(intervals))
    cv = (
        float(np.std(intervals) / mean_interval)
        if mean_interval > 0
        else float("nan")
    )
    diagnostics["interval_mean_s"] = mean_interval
    diagnostics["interval_median_s"] = median_interval
    diagnostics["interval_cv"] = cv

    rate_tolerance = 1e-9 * float(experiment.max_bpm)
    whole_bpm = 60.0 / median_interval if median_interval > 0 else float("nan")
    whole_valid = (
        too_short == 0
        and too_long == 0
        and np.isfinite(cv)
        and cv <= float(experiment.max_interval_cv)
        and np.isfinite(whole_bpm)
        and float(experiment.min_bpm) - rate_tolerance
        <= whole_bpm
        <= float(experiment.max_bpm) + rate_tolerance
    )

    if whole_valid:
        bpm = float(whole_bpm)
        estimate_timestamp = last_candidate_timestamp
    else:
        subwindow = _best_consistent_ppg_subwindow(
            segment_times=segment_times,
            min_interval_s=min_interval_s,
            max_interval_s=max_interval_s,
            min_bpm=float(experiment.min_bpm),
            max_bpm=float(experiment.max_bpm),
            min_interval_count=int(experiment.min_interval_count),
            max_interval_cv=float(experiment.max_interval_cv),
            min_span_s=float(config.timing.min_segment_duration_s),
        )
        if subwindow is None:
            if too_short > 0 or too_long > 0:
                diagnostics["unavailable_detail"] = (
                    "candidate intervals fall outside configured BPM bounds or imply "
                    "false/missed candidate peaks"
                )
            elif not np.isfinite(cv) or cv > float(experiment.max_interval_cv):
                diagnostics["unavailable_detail"] = (
                    f"candidate interval CV {cv:.6f} exceeds "
                    f"max_interval_cv={experiment.max_interval_cv}"
                )
            else:
                diagnostics["unavailable_detail"] = (
                    "candidate rate falls outside configured min_bpm/max_bpm bounds"
                )
            return _unavailable(
                mode=mode,
                digest=digest,
                reason=UnavailableReason.NO_CONSISTENT_ESTIMATE,
                quality_category=quality.quality_category,
                quality_score=quality.quality_score,
                measurement_timestamp_s=last_candidate_timestamp,
                analyzed_duration_s=analyzed_duration_s,
                analyzed_sample_count=analyzed_sample_count,
                diagnostics=diagnostics,
            )
        diagnostics["consistent_subwindow_used"] = True
        diagnostics["consistent_subwindow_start_s"] = subwindow["start_s"]
        diagnostics["consistent_subwindow_stop_s"] = subwindow["stop_s"]
        diagnostics["consistent_subwindow_duration_s"] = subwindow["duration_s"]
        diagnostics["consistent_subwindow_interval_count"] = subwindow["n_intervals"]
        diagnostics["consistent_subwindow_cv"] = subwindow["cv"]
        bpm = subwindow["bpm"]
        estimate_timestamp = subwindow["stop_s"]

    diagnostics["candidate_heart_rate_bpm"] = (
        float(bpm) if np.isfinite(bpm) else None
    )

    if estimate_timestamp is None:
        diagnostics["unavailable_detail"] = "no candidate timestamp available"
        return _unavailable(
            mode=mode,
            digest=digest,
            reason=UnavailableReason.NO_CONSISTENT_ESTIMATE,
            quality_category=quality.quality_category,
            quality_score=quality.quality_score,
            measurement_timestamp_s=None,
            analyzed_duration_s=analyzed_duration_s,
            analyzed_sample_count=analyzed_sample_count,
            diagnostics=diagnostics,
        )

    if now_s is not None:
        age = float(now_s) - float(estimate_timestamp)
        diagnostics["stale_age_s"] = float(age)
        if age > float(experiment.stale_after_s):
            diagnostics["stale"] = True
            diagnostics["unavailable_detail"] = (
                f"estimate age {age:.6f}s exceeds stale_after_s={experiment.stale_after_s}"
            )
            return _unavailable(
                mode=mode,
                digest=digest,
                reason=UnavailableReason.ESTIMATE_STALE,
                quality_category=quality.quality_category,
                quality_score=quality.quality_score,
                measurement_timestamp_s=estimate_timestamp,
                analyzed_duration_s=analyzed_duration_s,
                analyzed_sample_count=analyzed_sample_count,
                diagnostics=diagnostics,
            )

    return PPGEstimationResult(
        processing_mode=mode,
        config_digest=digest,
        estimate_status=EstimateStatus.EXPERIMENTAL_ESTIMATE,
        heart_rate_bpm=float(bpm),
        quality_category=quality.quality_category,
        quality_score=quality.quality_score,
        measurement_timestamp_s=float(estimate_timestamp),
        analyzed_duration_s=analyzed_duration_s,
        analyzed_sample_count=analyzed_sample_count,
        reason_code=None,
        diagnostics=diagnostics,
    )


def _best_consistent_ppg_subwindow(
    *,
    segment_times: list[np.ndarray],
    min_interval_s: float,
    max_interval_s: float,
    min_bpm: float,
    max_bpm: float,
    min_interval_count: int,
    max_interval_cv: float,
    min_span_s: float,
) -> dict[str, Any] | None:
    """Find longest contiguous intra-segment pulse-peak slice meeting interval rules."""
    tolerance = 1e-9
    rate_tolerance = 1e-9 * max_bpm
    best: dict[str, Any] | None = None
    best_rank: tuple[int, float, float, float] | None = None

    for times in segment_times:
        m = int(times.size)
        if m < min_interval_count + 1:
            continue
        intervals = np.diff(times)
        valid = (
            np.isfinite(intervals)
            & (intervals > 0.0)
            & (intervals >= min_interval_s - tolerance)
            & (intervals <= max_interval_s + tolerance)
        )
        idx = 0
        n_iv = int(intervals.size)
        while idx < n_iv:
            if not bool(valid[idx]):
                idx += 1
                continue
            run_start = idx
            while idx < n_iv and bool(valid[idx]):
                idx += 1
            run_stop = idx
            if run_stop - run_start < min_interval_count:
                continue
            for i in range(run_start, run_stop - min_interval_count + 1):
                for j in range(run_stop, i + min_interval_count - 1, -1):
                    span_s = float(times[j] - times[i])
                    if span_s < min_span_s:
                        break
                    sub = intervals[i:j]
                    sub_mean = float(np.mean(sub))
                    if sub_mean <= 0.0:
                        continue
                    sub_cv = float(np.std(sub) / sub_mean)
                    if not np.isfinite(sub_cv) or sub_cv > max_interval_cv:
                        continue
                    sub_median = float(np.median(sub))
                    if sub_median <= 0.0:
                        continue
                    sub_bpm = 60.0 / sub_median
                    if not np.isfinite(sub_bpm):
                        continue
                    if (
                        sub_bpm < min_bpm - rate_tolerance
                        or sub_bpm > max_bpm + rate_tolerance
                    ):
                        continue
                    rank = (
                        int(j - i),
                        round(span_s, 9),
                        -round(sub_cv, 9),
                        float(times[j]),
                    )
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best = {
                            "start_s": float(times[i]),
                            "stop_s": float(times[j]),
                            "duration_s": span_s,
                            "n_intervals": int(j - i),
                            "median_interval_s": sub_median,
                            "cv": sub_cv,
                            "bpm": float(sub_bpm),
                        }
                    break
    return best


def _detect_segment_peaks(
    *,
    segment,
    config: PPGConfig,
    effective_fs: float,
    min_interval_s: float,
    distance_samples: int,
) -> dict[str, Any]:
    """Detect candidate systolic peaks on one filtered PPG segment.

    The filtered signal is mean-centered, oriented according to the configured
    polarity policy (using the segment's own skewness in ``auto`` mode), and
    thresholded relative to its robust p95-p5 amplitude span. Sample indices are
    converted to times only through the segment's recorded timestamps.
    """
    signal = np.asarray(segment.signal, dtype=np.float64)
    if signal.size == 0:
        return {
            "candidate_times_s": np.empty(0, dtype=np.float64),
            "polarity_sign": 1,
            "skewness": 0.0,
            "scale": 0.0,
            "height_threshold": 0.0,
            "prominence_threshold": 0.0,
        }
    centred = signal - float(np.mean(signal))
    std = float(np.std(centred))
    skewness = float(np.mean((centred / std) ** 3)) if std > 0 else 0.0
    polarity_setting = config.estimation.polarity
    if polarity_setting == "positive":
        polarity_sign = 1
    elif polarity_setting == "negative":
        polarity_sign = -1
    else:
        polarity_sign = 1 if skewness >= 0 else -1
    oriented = polarity_sign * centred
    p5, p95 = np.percentile(oriented, [5.0, 95.0])
    scale = float(p95 - p5)
    if not np.isfinite(scale) or scale <= 0 or signal.size < 3:
        return {
            "candidate_times_s": np.empty(0, dtype=np.float64),
            "polarity_sign": polarity_sign,
            "skewness": skewness,
            "scale": scale if np.isfinite(scale) else 0.0,
            "height_threshold": float("nan"),
            "prominence_threshold": float("nan"),
        }
    median_value = float(np.median(oriented))
    prominence_ratio = float(config.estimation.min_prominence_ratio)
    height_ratio = float(config.estimation.min_height_ratio)
    prominence_threshold = prominence_ratio * scale
    height_threshold = median_value + height_ratio * scale

    n = int(oriented.size)
    window_samples = max(8, int(round(4.0 * effective_fs)))
    if n <= window_samples:
        peaks, _ = scipy_signal.find_peaks(
            oriented,
            distance=int(distance_samples),
            prominence=prominence_threshold,
            height=height_threshold,
        )
    else:
        global_iqr = float(np.percentile(oriented, 75.0) - np.percentile(oriented, 25.0))
        floor_scale = max(1e-12, 0.25 * global_iqr)
        step = max(1, window_samples // 8)
        half = window_samples // 2
        positions = list(range(0, n - 1, step))
        positions.append(n - 1)
        pos_arr = np.asarray(positions, dtype=np.float64)
        grid_medians = np.empty(len(positions), dtype=np.float64)
        grid_scales = np.empty(len(positions), dtype=np.float64)
        for idx, pos in enumerate(positions):
            start = max(0, pos - half)
            stop = min(n, start + window_samples)
            if stop == n and stop - start < window_samples:
                start = max(0, n - window_samples)
            chunk = oriented[start:stop]
            lp5, lp50, lp95 = np.percentile(chunk, [5.0, 50.0, 95.0])
            grid_medians[idx] = float(lp50)
            grid_scales[idx] = max(float(lp95 - lp5), floor_scale)
        idx_axis = np.arange(n, dtype=np.float64)
        local_median = np.interp(idx_axis, pos_arr, grid_medians)
        local_scale = np.interp(idx_axis, pos_arr, grid_scales)
        normalised = (oriented - local_median) / local_scale
        peaks, _ = scipy_signal.find_peaks(
            normalised,
            distance=int(distance_samples),
            prominence=prominence_ratio,
            height=height_ratio,
        )
    times = np.asarray(segment.timestamps_s, dtype=np.float64)[peaks]
    return {
        "candidate_times_s": np.asarray(times, dtype=np.float64),
        "polarity_sign": int(polarity_sign),
        "skewness": float(skewness),
        "scale": float(scale),
        "height_threshold": float(height_threshold),
        "prominence_threshold": float(prominence_threshold),
    }


def _unavailable(
    *,
    mode: ProcessingMode,
    digest: str,
    reason: UnavailableReason,
    quality_category: QualityCategory,
    quality_score: float | None,
    measurement_timestamp_s: float | None,
    analyzed_duration_s: float,
    analyzed_sample_count: int,
    diagnostics: Mapping[str, Any],
) -> PPGEstimationResult:
    return PPGEstimationResult(
        processing_mode=mode,
        config_digest=digest,
        estimate_status=EstimateStatus.UNAVAILABLE,
        heart_rate_bpm=None,
        quality_category=quality_category,
        quality_score=quality_score,
        measurement_timestamp_s=measurement_timestamp_s,
        analyzed_duration_s=analyzed_duration_s,
        analyzed_sample_count=analyzed_sample_count,
        reason_code=reason,
        diagnostics=diagnostics,
    )


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(float(value)))
    )
