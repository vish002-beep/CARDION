"""Timestamp measurements: rate, jitter, gaps, segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.qc.timestamps import (
    count_duplicate_timestamps,
    count_nonmonotonic,
    estimate_rate,
    find_gaps,
    interval_seconds,
    longest_segment,
    split_segments,
)

from .conftest import uniform_timestamps


def test_intervals_of_uniform_stream():
    n = 1000
    dt = interval_seconds(uniform_timestamps(n, 100.0))
    assert dt.size == n - 1
    assert np.allclose(dt, 0.01, atol=1e-9)


def test_intervals_require_two_samples():
    with pytest.raises(ValueError):
        interval_seconds(np.array([1]))


def test_estimate_rate_recovers_nominal_rate():
    for fs in (50.0, 100.0, 200.0):
        # 30 s of uniform sampling, so at least two 10 s windows exist.
        ts = uniform_timestamps(int(fs * 30) + 1, fs)
        rate = estimate_rate(ts, window_s=10.0)
        assert rate.fs_median_hz == pytest.approx(fs, rel=1e-6)
        assert rate.fs_slope_hz == pytest.approx(fs, rel=1e-3)
        assert rate.jitter_cv == pytest.approx(0.0, abs=1e-9)
        assert rate.n_windows == 3
        assert rate.fs_window_cv < 1e-3


def test_estimate_rate_detects_drift():
    n = 4000
    fs = 100.0
    index = np.arange(n, dtype=np.float64)
    # Interval grows linearly, so the end rate is noticeably lower.
    t = index * (1.0 / fs) * (1.0 + 0.05 * index / n)
    ts = (1_700_000_000_000_000_000 + np.round(t * 1e9)).astype(np.int64)
    rate = estimate_rate(ts, window_s=5.0)
    assert rate.fs_window_cv > 0.01
    assert rate.fs_slope_hz < rate.fs_median_hz


def test_estimate_rate_rejects_degenerate_input():
    with pytest.raises(ValueError):
        estimate_rate(np.array([1_700_000_000_000_000_000]))


def test_nonmonotonic_and_duplicate_counts():
    ts = np.array([0, 10, 20, 15, 15, 30], dtype=np.int64) + 1_700_000_000_000_000_000
    assert count_nonmonotonic(ts) == 1
    assert count_duplicate_timestamps(ts) == 1


def test_find_gaps_flags_injected_gap():
    fs = 100.0
    ts = uniform_timestamps(1000, fs).copy()
    ts[500:] += int(0.5 * 1e9)  # half a second missing
    report = find_gaps(ts, fs)
    assert report.count == 1
    assert report.max_s == pytest.approx(0.51, abs=1e-6)
    assert report.indices.tolist() == [499]


def test_find_gaps_tolerates_jitter_below_absolute_floor():
    fs = 200.0
    ts = uniform_timestamps(2000, fs).copy()
    # Ordinary delivery jitter: one interval doubles to 10 ms.
    ts[100:] += int(0.005 * 1e9)
    assert find_gaps(ts, fs, rel_factor=3.0, abs_floor_s=0.05).count == 0


def test_find_gaps_empty_when_regular():
    report = find_gaps(uniform_timestamps(500, 100.0), 100.0)
    assert report.count == 0
    assert report.max_s == 0.0


def test_find_gaps_rejects_nonpositive_rate():
    with pytest.raises(ValueError):
        find_gaps(uniform_timestamps(10, 100.0), 0.0)


def test_trailing_partial_window_does_not_fake_rate_instability():
    """Regression: 9999 samples at ~99.4 Hz spanning 100.6 s.

    The final 10 s window contains only 0.6 s of data. Dividing its small
    sample count by a full window length produced a bogus rate of 6 Hz and
    flagged an otherwise perfectly regular recording as rate-unstable.
    """
    n = 9999
    fs = 99.4
    step = int(round(1e9 / fs))
    ts = 1_700_000_000_000_000_000 + np.arange(n, dtype=np.int64) * step
    rate = estimate_rate(ts, window_s=10.0)
    assert rate.n_windows == 10
    assert rate.fs_window_cv < 1e-3
    assert rate.fs_median_hz == pytest.approx(fs, rel=1e-3)


def test_windowed_rate_of_short_recording_is_reported_not_guessed():
    # 6 s of data cannot fill a 10 s window; no window statistic is produced.
    ts = uniform_timestamps(600, 100.0)
    rate = estimate_rate(ts, window_s=10.0)
    assert rate.n_windows == 0
    assert rate.fs_window_cv == 0.0
    assert rate.fs_median_hz == pytest.approx(100.0, rel=1e-6)


def test_split_segments_at_gap_boundaries():
    segments = split_segments(10, np.array([2, 6]))
    assert segments == [(0, 3), (3, 7), (7, 10)]


def test_split_segments_without_gaps_is_one_segment():
    assert split_segments(5, np.empty(0, dtype=int)) == [(0, 5)]


def test_split_segments_handles_empty_and_out_of_range():
    assert split_segments(0, np.array([1])) == []
    assert split_segments(5, np.array([-5, 99])) == [(0, 5)]


def test_longest_segment_selection():
    n_segments, length, index = longest_segment(10, np.array([2]))
    assert n_segments == 2
    assert length == 7
    assert index == 1
