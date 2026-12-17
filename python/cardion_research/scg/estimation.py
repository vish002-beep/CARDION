"""Experimental SCG candidate-event analysis and rate estimation.

This stage consumes quality-assessed, preprocessed gap-free segments. It runs
adaptive envelope candidate detection independently inside each usable
segment, forms intervals only between candidates from the same segment (never
across a missing span, gap, or interruption), and reports an explicitly
experimental rate estimate only when configured temporal-consistency and
evidence rules are met.

The estimate is not a validated heartbeat detection or clinical measurement.
Candidate peaks may be false detections, and true cardiac events may be missed.
When evidence is insufficient, inconsistent, out of range, or stale, the result
is explicitly ``unavailable`` with a reason code and diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..dsp.peaks import detect_peaks_adaptive
from ..engine_contracts import (
    EstimateStatus,
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from .config import SCGConfig
from .preprocessing import SCGPreprocessResult
from .quality import SCGQualityResult


@dataclass(frozen=True)
class SCGEstimationResult:
    """Result of one SCG experimental estimation pass.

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


def estimate_scg(
    preprocessed: SCGPreprocessResult,
    quality: SCGQualityResult,
    config: SCGConfig,
    *,
    now_s: float | None = None,
) -> SCGEstimationResult:
    """Estimate an experimental SCG rate from quality-usable segments.

    ``now_s`` is an optional current-time stamp on the same seconds clock as
    the input timestamps. When supplied, an estimate whose last candidate event
    is older than ``config.estimation.stale_after_s`` is returned as
    unavailable with ``estimate_stale``. When omitted, staleness is not
    evaluated.
    """
    if not isinstance(preprocessed, SCGPreprocessResult):
        raise TypeError("preprocessed must be an SCGPreprocessResult instance")
    if not isinstance(quality, SCGQualityResult):
        raise TypeError("quality must be an SCGQualityResult instance")
    if not isinstance(config, SCGConfig):
        raise TypeError("config must be an SCGConfig instance")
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
    effective_fs_raw = preprocessed.diagnostics.get("effective_sampling_rate_hz")
    effective_fs: float | None = (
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
        "smoothing_s": float(experiment.smoothing_s),
        "peak_k": float(experiment.peak_k),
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
        raise ValueError(
            "preprocessing diagnostics lack a valid effective sampling rate"
        )

    segment_by_index = {segment.segment_index: segment for segment in preprocessed.segments}
    usable_segments = []
    for index in quality.usable_segment_indices:
        if index not in segment_by_index:
            raise ValueError(
                f"quality references segment_index {index} not present in preprocessing"
            )
        usable_segments.append(segment_by_index[index])
    usable_segments.sort(key=lambda segment: (segment.start_sample, segment.segment_index))

    all_intervals: list[float] = []
    segment_times: list[np.ndarray] = []
    total_candidates = 0
    last_candidate_timestamp: float | None = None
    segment_candidate_diagnostics: list[dict[str, Any]] = []
    analyzed_duration_s = float(sum(segment.duration_s for segment in usable_segments))
    analyzed_sample_count = int(
        sum(segment.stop_sample - segment.start_sample for segment in usable_segments)
    )

    for segment in usable_segments:
        detection_signal, explained_variance_ratio = _principal_component(segment)
        peak_result = detect_peaks_adaptive(
            detection_signal,
            effective_fs,
            refractory_s=min_interval_s,
            k=float(experiment.peak_k),
            smoothing_s=float(experiment.smoothing_s),
            time_axis_s=segment.timestamps_s,
        )
        times = np.asarray(peak_result.times_s, dtype=np.float64)
        segment_times.append(times)
        intervals = np.diff(times) if times.size >= 2 else np.empty(0, dtype=np.float64)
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
                "detection_signal": "principal_component",
                "explained_variance_ratio": explained_variance_ratio,
                "detector": peak_result.detector,
                "threshold": float(peak_result.threshold),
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
        diagnostics["unavailable_detail"] = "non-finite or non-positive candidate intervals"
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
    cv = float(np.std(intervals) / mean_interval) if mean_interval > 0 else float("nan")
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
        median_interval = float(np.median(intervals))
        bpm = float(whole_bpm)
        estimate_timestamp = last_candidate_timestamp
    else:
        subwindow = _best_consistent_subwindow(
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
                    "false/missed candidates"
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
        median_interval = subwindow["median_interval_s"]
        bpm = subwindow["bpm"]
        estimate_timestamp = subwindow["stop_s"]

    diagnostics["candidate_heart_rate_bpm"] = float(bpm) if np.isfinite(bpm) else None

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

    return SCGEstimationResult(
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


def _best_consistent_subwindow(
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
    """Find longest contiguous intra-segment candidate slice meeting interval rules."""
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
                    # For fixed start i, maximal valid j gives maximal count.
                    break
    return best


def _principal_component(segment) -> tuple[np.ndarray, float]:
    """Project one segment's filtered axes onto the dominant variance direction.

    No fixed anatomical axis is assumed. The returned signal is a linear
    combination of the three filtered axes; its sign is arbitrary, which does
    not affect envelope-based candidate detection.
    """
    xyz = np.column_stack((segment.x, segment.y, segment.z)).astype(
        np.float64, copy=False
    )
    if xyz.shape[0] == 0:
        return np.empty(0, dtype=np.float64), 0.0
    centred = xyz - np.mean(xyz, axis=0, keepdims=True)
    covariance = centred.T @ centred
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)
    principal = eigenvectors[:, order[-1]]
    signal = centred @ principal
    total = float(np.sum(eigenvalues))
    ratio = float(eigenvalues[order[-1]] / total) if total > 0 else 0.0
    if not np.isfinite(ratio):
        ratio = 0.0
    return np.asarray(signal, dtype=np.float64), float(min(max(ratio, 0.0), 1.0))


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
) -> SCGEstimationResult:
    return SCGEstimationResult(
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
