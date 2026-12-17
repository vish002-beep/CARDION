"""Deterministic PPG effective sampling-rate estimation.

The estimator derives an effective frame cadence directly from recorded
Camera2 timestamps. It never alters recorded timestamps, fills dropped frames,
or assumes a nominal 30 Hz camera stream. The same algorithm is mirrored in
Kotlin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PPG_MIN_RATE_EVIDENCE_INTERVALS = 3
PPG_MIN_STABILITY_BLOCK_INTERVALS = 16
# Sustained block-cadence shift of 20% indicates a stream rate switch rather than
# per-frame Camera2 exposure jitter (which is bounded by 25% per interval).
PPG_RATE_CHANGE_RELATIVE_THRESHOLD = 0.20
PPG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE = 0.01


@dataclass(frozen=True)
class PPGSamplingRateEstimate:
    """Result of timestamp-derived PPG sampling-rate characterization."""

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
    """Midhinge (P25+P75)/2 stays unbiased under symmetric frame-timing jitter."""
    p25 = float(np.percentile(values, 25.0))
    p75 = float(np.percentile(values, 75.0))
    return 0.5 * (p25 + p75)


def _unassessed(
    *,
    status: str,
    validation_reason: str,
    n_total_intervals: int,
    n_usable_intervals: int = 0,
    n_missing_adjacent_intervals: int = 0,
    n_interruption_related_intervals: int = 0,
    n_gap_intervals: int = 0,
    n_non_positive_intervals: int = 0,
    n_duplicate_timestamps: int = 0,
    n_non_monotonic_intervals: int = 0,
) -> PPGSamplingRateEstimate:
    return PPGSamplingRateEstimate(
        status=status,
        stability_status="unassessed",
        validation_reason=validation_reason,
        effective_sampling_rate_hz=None,
        effective_sampling_interval_s=None,
        mean_interval_s=None,
        min_interval_s=None,
        max_interval_s=None,
        std_interval_s=None,
        mad_interval_s=None,
        robust_cv=None,
        n_total_intervals=n_total_intervals,
        n_usable_intervals=n_usable_intervals,
        n_estimation_intervals=0,
        n_missing_adjacent_intervals=n_missing_adjacent_intervals,
        n_interruption_related_intervals=n_interruption_related_intervals,
        n_gap_intervals=n_gap_intervals,
        n_irregular_intervals=0,
        n_non_positive_intervals=n_non_positive_intervals,
        n_duplicate_timestamps=n_duplicate_timestamps,
        n_non_monotonic_intervals=n_non_monotonic_intervals,
        discontinuity_detected=n_gap_intervals > 0,
        rate_change_detected=False,
        rate_change_ratio=None,
        max_block_median_deviation_ratio=None,
        stability_block_medians_s=(),
    )


def estimate_ppg_sampling_rate(
    timestamps_s: np.ndarray | Sequence[float],
    missing_mask: np.ndarray | Sequence[bool] | None = None,
    interruptions: Sequence[Any] = (),
    *,
    gap_rel_factor: float = 2.5,
    gap_abs_floor_s: float = 0.10,
    max_interval_deviation_ratio: float = 0.25,
) -> PPGSamplingRateEstimate:
    """Estimate effective PPG sampling cadence from recorded timestamps."""
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if timestamps.ndim != 1:
        raise ValueError("timestamps_s must be 1-dimensional")
    n = int(timestamps.size)

    if gap_rel_factor <= 0.0 or not np.isfinite(gap_rel_factor):
        raise ValueError("gap_rel_factor must be finite and positive")
    if gap_abs_floor_s < 0.0 or not np.isfinite(gap_abs_floor_s):
        raise ValueError("gap_abs_floor_s must be finite and non-negative")
    if (
        max_interval_deviation_ratio <= 0.0
        or not np.isfinite(max_interval_deviation_ratio)
    ):
        raise ValueError("max_interval_deviation_ratio must be finite and positive")

    if missing_mask is None:
        missing = np.zeros(n, dtype=np.bool_)
    else:
        missing = np.asarray(missing_mask, dtype=np.bool_)
        if missing.shape != (n,):
            raise ValueError(f"missing_mask must have shape ({n},)")

    if n < 2:
        return _unassessed(
            status="insufficient_evidence",
            validation_reason="fewer_than_two_samples",
            n_total_intervals=0,
        )

    if not np.all(np.isfinite(timestamps)):
        return _unassessed(
            status="invalid_timestamps",
            validation_reason="non_finite_timestamps",
            n_total_intervals=n - 1,
        )

    dt = np.diff(timestamps)
    n_duplicate = int(np.count_nonzero(dt == 0.0))
    n_non_monotonic = int(np.count_nonzero(dt < 0.0))
    n_non_positive = n_duplicate + n_non_monotonic
    if n_non_monotonic > 0:
        return _unassessed(
            status="invalid_timestamps",
            validation_reason="non_monotonic_timestamps",
            n_total_intervals=int(dt.size),
            n_non_positive_intervals=n_non_positive,
            n_duplicate_timestamps=n_duplicate,
            n_non_monotonic_intervals=n_non_monotonic,
        )
    if n_duplicate > 0:
        return _unassessed(
            status="invalid_timestamps",
            validation_reason="duplicate_timestamps",
            n_total_intervals=int(dt.size),
            n_non_positive_intervals=n_non_positive,
            n_duplicate_timestamps=n_duplicate,
            n_non_monotonic_intervals=0,
        )

    interrupted = np.zeros(n, dtype=np.bool_)
    interruption_overlap = np.zeros(n - 1, dtype=np.bool_)
    for item in interruptions:
        start_s = float(getattr(item, "start_time_s", item.start_time_s))
        stop_s = float(getattr(item, "stop_time_s", item.stop_time_s))
        interrupted |= (timestamps >= start_s) & (timestamps <= stop_s)
        interruption_overlap |= (start_s < timestamps[1:]) & (stop_s > timestamps[:-1])

    missing_adjacent = missing[:-1] | missing[1:]
    interruption_related = (~missing_adjacent) & (
        interrupted[:-1] | interrupted[1:] | interruption_overlap
    )
    usable_mask = (~missing_adjacent) & (~interruption_related)
    n_missing_adjacent = int(np.count_nonzero(missing_adjacent))
    n_interruption_related = int(np.count_nonzero(interruption_related))
    usable = dt[usable_mask]

    if usable.size < PPG_MIN_RATE_EVIDENCE_INTERVALS:
        return _unassessed(
            status="insufficient_evidence",
            validation_reason="fewer_than_three_usable_intervals",
            n_total_intervals=int(dt.size),
            n_usable_intervals=int(usable.size),
            n_missing_adjacent_intervals=n_missing_adjacent,
            n_interruption_related_intervals=n_interruption_related,
        )

    rough_center = _median(usable)
    rough_gap_threshold = max(
        float(gap_rel_factor) * rough_center, float(gap_abs_floor_s)
    )
    rough_non_gap = usable[usable <= rough_gap_threshold]
    if rough_non_gap.size < PPG_MIN_RATE_EVIDENCE_INTERVALS:
        return _unassessed(
            status="insufficient_evidence",
            validation_reason="fewer_than_three_estimation_intervals",
            n_total_intervals=int(dt.size),
            n_usable_intervals=int(usable.size),
            n_missing_adjacent_intervals=n_missing_adjacent,
            n_interruption_related_intervals=n_interruption_related,
            n_gap_intervals=int(usable.size - rough_non_gap.size),
        )

    pass_one_center = _robust_center(rough_non_gap)
    refined_gap_threshold = max(
        float(gap_rel_factor) * pass_one_center, float(gap_abs_floor_s)
    )
    estimation = usable[usable <= refined_gap_threshold]
    if estimation.size < PPG_MIN_RATE_EVIDENCE_INTERVALS:
        return _unassessed(
            status="insufficient_evidence",
            validation_reason="fewer_than_three_estimation_intervals",
            n_total_intervals=int(dt.size),
            n_usable_intervals=int(usable.size),
            n_missing_adjacent_intervals=n_missing_adjacent,
            n_interruption_related_intervals=n_interruption_related,
            n_gap_intervals=int(usable.size - estimation.size),
        )

    effective_interval = _robust_center(estimation)
    if effective_interval <= 0.0 or not np.isfinite(effective_interval):
        return _unassessed(
            status="invalid_timestamps",
            validation_reason="non_positive_effective_interval",
            n_total_intervals=int(dt.size),
            n_usable_intervals=int(usable.size),
            n_missing_adjacent_intervals=n_missing_adjacent,
            n_interruption_related_intervals=n_interruption_related,
        )

    mean_interval = float(np.mean(estimation))
    std_interval = float(np.std(estimation, ddof=0))
    min_interval = float(np.min(estimation))
    max_interval = float(np.max(estimation))
    absolute_deviation = np.abs(estimation - effective_interval)
    mad_interval = _median(absolute_deviation)
    robust_cv = (
        float(mad_interval / effective_interval)
        if effective_interval > 0.0
        else float("nan")
    )
    irregular_threshold = float(max_interval_deviation_ratio) * effective_interval
    n_irregular = int(np.count_nonzero(absolute_deviation > irregular_threshold))
    n_gap = int(usable.size - estimation.size)

    block_medians: list[float] = []
    rate_change = False
    rate_change_ratio: float | None = None
    max_block_deviation_ratio: float | None = None
    n_full_blocks = estimation.size // PPG_MIN_STABILITY_BLOCK_INTERVALS
    if n_full_blocks >= 2:
        for block_index in range(n_full_blocks):
            start = block_index * PPG_MIN_STABILITY_BLOCK_INTERVALS
            stop = start + PPG_MIN_STABILITY_BLOCK_INTERVALS
            block_medians.append(_robust_center(estimation[start:stop]))
        min_block = min(block_medians)
        max_block = max(block_medians)
        if min_block > 0.0:
            rate_change_ratio = float((max_block - min_block) / min_block)
        max_block_deviation_ratio = float(
            max(
                abs(value - effective_interval) / effective_interval
                for value in block_medians
            )
        )
        if (
            rate_change_ratio is not None
            and rate_change_ratio > PPG_RATE_CHANGE_RELATIVE_THRESHOLD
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

    status = "unstable" if (rate_change or high_dispersion) else "valid"
    effective_rate = float(1.0 / effective_interval)
    return PPGSamplingRateEstimate(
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
        n_missing_adjacent_intervals=n_missing_adjacent,
        n_interruption_related_intervals=n_interruption_related,
        n_gap_intervals=n_gap,
        n_irregular_intervals=n_irregular,
        n_non_positive_intervals=n_non_positive,
        n_duplicate_timestamps=n_duplicate,
        n_non_monotonic_intervals=n_non_monotonic,
        discontinuity_detected=bool(n_gap > 0),
        rate_change_detected=bool(rate_change),
        rate_change_ratio=rate_change_ratio,
        max_block_median_deviation_ratio=max_block_deviation_ratio,
        stability_block_medians_s=tuple(float(v) for v in block_medians),
    )
