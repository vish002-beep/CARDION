"""Deterministic SCG sampling-rate estimator tests using synthetic timestamps."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.scg.inputs import SensorInterruption
from cardion_research.scg.sampling_rate import (
    MIN_RATE_EVIDENCE_INTERVALS,
    RATE_CHANGE_RELATIVE_THRESHOLD,
    estimate_scg_sampling_rate,
)


def _strict_times(intervals: np.ndarray, start: float = 0.0) -> np.ndarray:
    return np.concatenate(([start], start + np.cumsum(intervals)))


def test_stable_50hz_timestamps_validate_as_stable():
    timestamps = np.arange(1500, dtype=np.float64) / 50.0
    estimate = estimate_scg_sampling_rate(timestamps)
    assert estimate.status == "valid"
    assert estimate.stability_status == "stable"
    assert estimate.effective_sampling_rate_hz == pytest.approx(50.0, rel=1e-9)
    assert estimate.effective_sampling_interval_s == pytest.approx(0.02, rel=1e-9)
    assert estimate.n_usable_intervals == 1499
    assert estimate.n_estimation_intervals == 1499
    assert estimate.n_gap_intervals == 0
    assert estimate.n_irregular_intervals == 0
    assert estimate.discontinuity_detected is False
    assert estimate.rate_change_detected is False


def test_stable_approximately_125hz_timestamps_validate_as_stable():
    fs = 124.65270337182785
    timestamps = np.arange(2000, dtype=np.float64) / fs
    estimate = estimate_scg_sampling_rate(timestamps)
    assert estimate.status == "valid"
    assert estimate.stability_status == "stable"
    assert estimate.effective_sampling_rate_hz == pytest.approx(fs, rel=1e-9)
    assert estimate.effective_sampling_interval_s == pytest.approx(1.0 / fs, rel=1e-9)
    assert estimate.n_irregular_intervals == 0
    assert estimate.validation_reason is None


def test_small_interval_jitter_remains_stable_and_preserves_effective_median():
    intervals = np.tile(np.array([0.009, 0.011]), 750)
    timestamps = _strict_times(intervals)
    estimate = estimate_scg_sampling_rate(timestamps)
    assert estimate.status == "valid"
    assert estimate.stability_status == "stable"
    assert estimate.effective_sampling_rate_hz == pytest.approx(100.0, rel=1e-9)
    assert estimate.robust_cv == pytest.approx(0.1, rel=1e-9)
    assert estimate.n_irregular_intervals == 0


def test_large_interval_outlier_gap_excluded_from_effective_rate():
    intervals = np.full(1000, 0.01)
    intervals[500] = 0.2  # clearly above max(3*0.01, 0.05)
    estimate = estimate_scg_sampling_rate(_strict_times(intervals))
    assert estimate.status == "valid"
    assert estimate.effective_sampling_rate_hz == pytest.approx(100.0, rel=1e-9)
    assert estimate.n_usable_intervals == 1000
    assert estimate.n_estimation_intervals == 999
    assert estimate.n_gap_intervals == 1
    assert estimate.discontinuity_detected is True


def test_missing_samples_exclude_adjacent_intervals_from_estimation():
    timestamps = np.arange(600, dtype=np.float64) / 125.0
    missing = np.zeros(600, dtype=np.bool_)
    missing[100:104] = True
    estimate = estimate_scg_sampling_rate(timestamps, missing_mask=missing)
    assert estimate.status == "valid"
    assert estimate.effective_sampling_rate_hz == pytest.approx(125.0, rel=1e-9)
    # Intervals touching the four missing slots are excluded from rate evidence.
    assert estimate.n_missing_adjacent_intervals == 5
    assert estimate.n_usable_intervals == 599 - 5


def test_interruption_intervals_are_excluded_from_rate_evidence():
    timestamps = np.arange(3000, dtype=np.float64) / 100.0
    interruption = SensorInterruption(14.0, 16.0, "paused")
    estimate = estimate_scg_sampling_rate(
        timestamps, interruptions=(interruption,)
    )
    assert estimate.status == "valid"
    assert estimate.effective_sampling_rate_hz == pytest.approx(100.0, rel=1e-9)
    assert estimate.n_interruption_related_intervals >= 1
    assert estimate.n_estimation_intervals < estimate.n_usable_intervals or (
        estimate.n_interruption_related_intervals > 0
    )


def test_all_samples_inside_interruption_yields_insufficient_evidence():
    timestamps = np.arange(500, dtype=np.float64) / 100.0
    interruption = SensorInterruption(-1.0, 20.0, "paused")
    estimate = estimate_scg_sampling_rate(
        timestamps, interruptions=(interruption,)
    )
    assert estimate.status == "insufficient_evidence"
    assert estimate.stability_status == "insufficient_evidence"
    assert estimate.effective_sampling_rate_hz is None
    assert estimate.n_usable_intervals == 0


@pytest.mark.parametrize(
    "timestamps,reason",
    [
        (np.array([0.0, float("nan"), 0.02]), "non_finite_timestamps"),
        (np.array([0.0, 0.01, 0.01, 0.02]), "duplicate_timestamps"),
        (np.array([0.0, 0.02, 0.01, 0.03]), "non_monotonic_timestamps"),
    ],
)
def test_invalid_timestamp_sequences_are_explicit(timestamps, reason):
    estimate = estimate_scg_sampling_rate(timestamps)
    assert estimate.status == "invalid_timestamps"
    assert estimate.stability_status == "invalid_timestamps"
    assert estimate.validation_reason == reason
    assert estimate.effective_sampling_rate_hz is None


def test_insufficient_samples_yield_insufficient_evidence():
    estimate = estimate_scg_sampling_rate(np.array([1.0]))
    assert estimate.status == "insufficient_evidence"
    assert estimate.validation_reason == "fewer_than_two_timestamps"
    assert estimate.effective_sampling_rate_hz is None
    two = estimate_scg_sampling_rate(np.array([0.0, 0.01]))
    assert two.status == "insufficient_evidence"
    assert two.n_usable_intervals < MIN_RATE_EVIDENCE_INTERVALS


def test_high_interval_variability_is_flagged_unstable():
    intervals = np.tile(np.array([0.002, 0.018]), 100)
    estimate = estimate_scg_sampling_rate(_strict_times(intervals))
    assert estimate.status == "unstable"
    assert estimate.stability_status == "high_dispersion"
    assert estimate.validation_reason == "high_interval_variability"
    assert estimate.robust_cv > 0.25
    assert estimate.effective_sampling_rate_hz == pytest.approx(100.0, rel=1e-9)


def test_sustained_sampling_rate_change_is_flagged():
    intervals = np.concatenate((np.full(800, 0.008), np.full(800, 0.010)))
    estimate = estimate_scg_sampling_rate(_strict_times(intervals))
    assert estimate.status == "unstable"
    assert estimate.stability_status == "rate_change"
    assert estimate.rate_change_detected is True
    assert estimate.validation_reason == "significant_sampling_rate_change"
    assert estimate.rate_change_ratio is not None
    assert estimate.rate_change_ratio > RATE_CHANGE_RELATIVE_THRESHOLD


def test_pause_boundaries_do_not_create_cross_interruption_rate_evidence():
    # Two uniform runs separated by a large gap; the gap must not dominate.
    intervals = np.concatenate((np.full(400, 0.008), np.array([1.0]), np.full(400, 0.008)))
    timestamps = _strict_times(intervals)
    estimate = estimate_scg_sampling_rate(timestamps)
    assert estimate.effective_sampling_rate_hz == pytest.approx(125.0, rel=1e-9)
    assert estimate.n_gap_intervals == 1
    assert estimate.discontinuity_detected is True
