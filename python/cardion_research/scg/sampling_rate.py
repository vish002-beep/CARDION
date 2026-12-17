"""Deterministic SCG effective sampling-rate estimation.

The estimator derives an effective sampling cadence from recorded timestamps.
It never changes timestamps, fills missing samples, or assumes the declared
nominal rate is the delivered rate. The same algorithm is mirrored in Kotlin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_RATE_EVIDENCE_INTERVALS = 3
MIN_STABILITY_BLOCK_INTERVALS = 16
# A sustained block-median shift of 20% is a material rate change. This is
# deliberately below the configured 25% per-interval irregularity tolerance so
# a lasting rate change is not hidden by that tolerance.
RATE_CHANGE_RELATIVE_THRESHOLD = 0.20
# Optional caller metadata is cross-checked against the timestamp-derived rate.
EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE = 0.01


@dataclass(frozen=True)
class SamplingRateEstimate:
    """Result of timestamp-derived SCG sampling-rate characterization."""

    status: str
    stability_status: str
    validation_reason: str | None
    effective_sampling_rate_hz: float | None
    effective_sampling_interval_s: float | None
    mean_interval_s: float | None
    min_interval_s: float | None
    max_interval_s: float | None
    std_interval_s: float | None
    mad_interval_s: float | None
    robust_cv: float | None
    n_total_intervals: int
    n_usable_intervals: int
    n_estimation_intervals: int
    n_missing_adjacent_intervals: int
    n_interruption_related_intervals: int
    n_gap_intervals: int
    n_irregular_intervals: int
    n_non_positive_intervals: int
    n_duplicate_timestamps: int
    n_non_monotonic_intervals: int
    discontinuity_detected: bool
    rate_change_detected: bool
    rate_change_ratio: float | None
    max_block_median_deviation_ratio: float | None
    stability_block_medians_s: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stability_status": self.stability_status,
            "validation_reason": self.validation_reason,
            "effective_sampling_rate_hz": self.effective_sampling_rate_hz,
            "effective_sampling_interval_s": self.effective_sampling_interval_s,
            "mean_interval_s": self.mean_interval_s,
            "min_interval_s": self.min_interval_s,
            "max_interval_s": self.max_interval_s,
            "std_interval_s": self.std_interval_s,
            "mad_interval_s": self.mad_interval_s,
            "robust_cv": self.robust_cv,
            "n_total_intervals": self.n_total_intervals,
            "n_usable_intervals": self.n_usable_intervals,
            "n_estimation_intervals": self.n_estimation_intervals,
            "n_missing_adjacent_intervals": self.n_missing_adjacent_intervals,
            "n_interruption_related_intervals": self.n_interruption_related_intervals,
            "n_gap_intervals": self.n_gap_intervals,
            "n_irregular_intervals": self.n_irregular_intervals,
            "n_non_positive_intervals": self.n_non_positive_intervals,
            "n_duplicate_timestamps": self.n_duplicate_timestamps,
            "n_non_monotonic_intervals": self.n_non_monotonic_intervals,
            "discontinuity_detected": self.discontinuity_detected,
            "rate_change_detected": self.rate_change_detected,
            "rate_change_ratio": self.rate_change_ratio,
            "max_block_median_deviation_ratio": self.max_block_median_deviation_ratio,
            "stability_block_medians_s": list(self.stability_block_medians_s),
        }


def _median(values: np.ndarray) -> float:
    return float(np.median(values))


def _robust_center(values: np.ndarray) -> float:
    """Symmetric robust interval centre: midpoint of the 25th/75th percentiles.

    The midhinge remains stable for symmetric alternating/jittered intervals
    where an odd-count median can lock onto one of two modes.
    """
    return float((np.percentile(values, 25.0) + np.percentile(values, 75.0)) / 2.0)


def _empty_estimate(
    *,
    status: str,
    stability_status: str,
    reason: str | None,
    n_total_intervals: int = 0,
    n_duplicate: int = 0,
    n_non_monotonic: int = 0,
    n_non_positive: int = 0,
    n_usable: int = 0,
    n_missing_adjacent: int = 0,
    n_interruption_related: int = 0,
) -> SamplingRateEstimate:
    return SamplingRateEstimate(
        status=status,
        stability_status=stability_status,
        validation_reason=reason,
        effective_sampling_rate_hz=None,
        effective_sampling_interval_s=None,
        mean_interval_s=None,
        min_interval_s=None,
        max_interval_s=None,
        std_interval_s=None,
        mad_interval_s=None,
        robust_cv=None,
        n_total_intervals=int(n_total_intervals),
        n_usable_intervals=int(n_usable),
        n_estimation_intervals=0,
        n_missing_adjacent_intervals=int(n_missing_adjacent),
        n_interruption_related_intervals=int(n_interruption_related),
        n_gap_intervals=0,
        n_irregular_intervals=0,
        n_non_positive_intervals=int(n_non_positive),
        n_duplicate_timestamps=int(n_duplicate),
        n_non_monotonic_intervals=int(n_non_monotonic),
        discontinuity_detected=False,
        rate_change_detected=False,
        rate_change_ratio=None,
        max_block_median_deviation_ratio=None,
        stability_block_medians_s=(),
    )


def estimate_scg_sampling_rate(
    timestamps_s: np.ndarray,
    missing_mask: np.ndarray | None = None,
    interruptions: Sequence[Any] = (),
    *,
    gap_rel_factor: float = 3.0,
    gap_abs_floor_s: float = 0.05,
    max_interval_deviation_ratio: float = 0.25,
) -> SamplingRateEstimate:
    """Estimate effective SCG sampling rate from recorded timestamps.

    Valid intervals exclude intervals adjacent to missing samples or
    interruptions. Robust median and MAD characterize cadence and variability;
    gap outliers are excluded using the configured gap formula before the
    effective interval is accepted. A sustained change in block medians is
    flagged as rate_change instead of silently applying one global rate.
    """
    raw = np.asarray(timestamps_s, dtype=np.float64)
    if raw.ndim != 1:
        return _empty_estimate(
            status="invalid_timestamps",
            stability_status="invalid_timestamps",
            reason="timestamps must be one-dimensional",
        )
    n = int(raw.size)
    if not np.all(np.isfinite(raw)):
        return _empty_estimate(
            status="invalid_timestamps",
            stability_status="invalid_timestamps",
            reason="non_finite_timestamps",
        )
    if n < 2:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="fewer_than_two_timestamps",
            n_total_intervals=0,
        )

    dt = np.diff(raw)
    n_duplicate = int(np.count_nonzero(dt == 0.0))
    n_non_monotonic = int(np.count_nonzero(dt < 0.0))
    n_non_positive = n_duplicate + n_non_monotonic
    if n_non_positive > 0:
        reason = "duplicate_timestamps" if n_duplicate > 0 else "non_monotonic_timestamps"
        return _empty_estimate(
            status="invalid_timestamps",
            stability_status="invalid_timestamps",
            reason=reason,
            n_total_intervals=int(dt.size),
            n_duplicate=n_duplicate,
            n_non_monotonic=n_non_monotonic,
            n_non_positive=n_non_positive,
        )

    mask = np.zeros(n, dtype=np.bool_) if missing_mask is None else np.asarray(missing_mask, dtype=np.bool_)
    if mask.ndim != 1 or mask.size != n:
        raise ValueError("missing_mask must have shape (n,) matching timestamps_s")

    interrupted = np.zeros(n, dtype=np.bool_)
    interruption_list = list(interruptions)
    for item in interruption_list:
        start = float(item.start_time_s)
        stop = float(item.stop_time_s)
        interrupted |= (raw >= start) & (raw <= stop)

    usable_list: list[float] = []
    n_missing_adjacent = 0
    n_interruption_related = 0
    for i in range(n - 1):
        dt_i = float(dt[i])
        missing_adjacent = bool(mask[i] or mask[i + 1])
        overlaps_interruption = any(
            float(item.start_time_s) < raw[i + 1] and float(item.stop_time_s) > raw[i]
            for item in interruption_list
        )
        interruption_related = bool(
            interrupted[i] or interrupted[i + 1] or overlaps_interruption
        )
        if missing_adjacent:
            n_missing_adjacent += 1
        elif interruption_related:
            n_interruption_related += 1
        if missing_adjacent or interruption_related:
            continue
        if not np.isfinite(dt_i) or dt_i <= 0.0:
            n_non_positive += 1
            continue
        usable_list.append(dt_i)

    if not usable_list:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="no_usable_intervals",
            n_total_intervals=int(dt.size),
            n_missing_adjacent=n_missing_adjacent,
            n_interruption_related=n_interruption_related,
        )
    usable = np.asarray(usable_list, dtype=np.float64)
    if usable.size < MIN_RATE_EVIDENCE_INTERVALS:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="insufficient_usable_intervals",
            n_total_intervals=int(dt.size),
            n_usable=int(usable.size),
            n_missing_adjacent=n_missing_adjacent,
            n_interruption_related=n_interruption_related,
        )

    median_est = _robust_center(usable)
    estimation = usable
    for _ in range(2):
        gap_threshold = max(
            float(gap_rel_factor) * median_est,
            float(gap_abs_floor_s),
        )
        candidate = usable[usable <= gap_threshold]
        if candidate.size < MIN_RATE_EVIDENCE_INTERVALS:
            break
        estimation = candidate
        median_est = _robust_center(candidate)
    if estimation.size < MIN_RATE_EVIDENCE_INTERVALS:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="insufficient_non_gap_intervals",
            n_total_intervals=int(dt.size),
            n_usable=int(usable.size),
            n_missing_adjacent=n_missing_adjacent,
            n_interruption_related=n_interruption_related,
        )
    final_gap_threshold = max(
        float(gap_rel_factor) * median_est,
        float(gap_abs_floor_s),
    )
    estimation = usable[usable <= final_gap_threshold]
    if estimation.size < MIN_RATE_EVIDENCE_INTERVALS:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="insufficient_non_gap_intervals",
            n_total_intervals=int(dt.size),
            n_usable=int(usable.size),
            n_missing_adjacent=n_missing_adjacent,
            n_interruption_related=n_interruption_related,
        )
    effective_interval = _robust_center(estimation)
    if not np.isfinite(effective_interval) or effective_interval <= 0.0:
        return _empty_estimate(
            status="insufficient_evidence",
            stability_status="insufficient_evidence",
            reason="invalid_effective_interval",
            n_total_intervals=int(dt.size),
            n_usable=int(usable.size),
            n_missing_adjacent=n_missing_adjacent,
            n_interruption_related=n_interruption_related,
        )

    mean_interval = float(np.mean(estimation))
    std_interval = float(np.std(estimation, ddof=0))
    min_interval = float(np.min(estimation))
    max_interval = float(np.max(estimation))
    absolute_deviation = np.abs(estimation - effective_interval)
    mad_interval = _median(absolute_deviation)
    robust_cv = float(mad_interval / effective_interval) if effective_interval > 0.0 else float("nan")
    irregular_threshold = float(max_interval_deviation_ratio) * effective_interval
    n_irregular = int(np.count_nonzero(absolute_deviation > irregular_threshold))
    n_gap = int(usable.size - estimation.size)

    block_medians: list[float] = []
    rate_change = False
    rate_change_ratio: float | None = None
    max_block_deviation_ratio: float | None = None
    n_full_blocks = estimation.size // MIN_STABILITY_BLOCK_INTERVALS
    if n_full_blocks >= 2:
        for block_index in range(n_full_blocks):
            start = block_index * MIN_STABILITY_BLOCK_INTERVALS
            stop = start + MIN_STABILITY_BLOCK_INTERVALS
            block_medians.append(_robust_center(estimation[start:stop]))
        min_block = min(block_medians)
        max_block = max(block_medians)
        if min_block > 0.0:
            rate_change_ratio = float((max_block - min_block) / min_block)
        max_block_deviation_ratio = float(
            max(abs(value - effective_interval) / effective_interval for value in block_medians)
        )
        if (
            rate_change_ratio is not None
            and rate_change_ratio > RATE_CHANGE_RELATIVE_THRESHOLD
        ):
            rate_change = True

    high_dispersion = bool(
        np.isfinite(robust_cv) and robust_cv > float(max_interval_deviation_ratio)
    )
    if rate_change:
        stability_status = "rate_change"
        validation_reason = "significant_sampling_rate_change"
    elif high_dispersion:
        stability_status = "high_dispersion"
        validation_reason = "high_interval_variability"
    else:
        stability_status = "stable"
        validation_reason = None

    if rate_change or high_dispersion:
        status = "unstable"
    else:
        status = "valid"

    effective_rate = float(1.0 / effective_interval)
    return SamplingRateEstimate(
        status=status,
        stability_status=stability_status,
        validation_reason=validation_reason,
        effective_sampling_rate_hz=effective_rate,
        effective_sampling_interval_s=effective_interval,
        mean_interval_s=mean_interval,
        min_interval_s=min_interval,
        max_interval_s=max_interval,
        std_interval_s=std_interval,
        mad_interval_s=mad_interval,
        robust_cv=robust_cv,
        n_total_intervals=int(dt.size),
        n_usable_intervals=int(usable.size),
        n_estimation_intervals=int(estimation.size),
        n_missing_adjacent_intervals=int(n_missing_adjacent),
        n_interruption_related_intervals=int(n_interruption_related),
        n_gap_intervals=int(n_gap),
        n_irregular_intervals=int(n_irregular),
        n_non_positive_intervals=int(n_non_positive),
        n_duplicate_timestamps=int(n_duplicate),
        n_non_monotonic_intervals=int(n_non_monotonic),
        discontinuity_detected=bool(n_gap > 0),
        rate_change_detected=bool(rate_change),
        rate_change_ratio=rate_change_ratio,
        max_block_median_deviation_ratio=max_block_deviation_ratio,
        stability_block_medians_s=tuple(float(v) for v in block_medians),
    )
