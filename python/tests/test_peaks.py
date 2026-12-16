"""Candidate peak detection.

These tests use a synthetic pulse train with a known period. They confirm the
detector finds *the pulses that were planted*. That is a software check, not
evidence of heartbeat detection: the synthetic signal was constructed to be
detectable, and no such guarantee exists for real recordings.
"""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.dsp.peaks import (
    detect,
    detect_peaks_adaptive,
    detect_peaks_template,
    envelope,
    interval_statistics,
)

from .conftest import synthetic_scg


def test_adaptive_finds_planted_rate():
    fs = 200.0
    xyz = synthetic_scg(fs_hz=fs, duration_s=60.0, rate_hz=1.2, noise=0.01, seed=4)
    x = xyz[:, 0]
    result = detect_peaks_adaptive(x, fs, refractory_s=0.3, k=1.0)
    assert result.n > 50
    assert result.candidate_rate_per_min == pytest.approx(72.0, rel=0.10)


def test_reported_name_is_candidate_rate_not_heart_rate():
    result = detect_peaks_adaptive(synthetic_scg(duration_s=30.0)[:, 0], 100.0)
    assert hasattr(result, "candidate_rate_per_min")
    assert not hasattr(result, "heart_rate")
    assert not hasattr(result, "bpm")


def test_refractory_period_caps_detections():
    fs = 100.0
    xyz = synthetic_scg(fs_hz=fs, duration_s=60.0, rate_hz=2.0, noise=0.01, seed=1)
    loose = detect_peaks_adaptive(xyz[:, 0], fs, refractory_s=0.05, k=0.5)
    tight = detect_peaks_adaptive(xyz[:, 0], fs, refractory_s=0.9, k=0.5)
    assert tight.n < loose.n


def test_higher_k_yields_fewer_candidates():
    fs = 100.0
    x = synthetic_scg(fs_hz=fs, duration_s=60.0, noise=0.05, seed=2)[:, 0]
    sensitive = detect_peaks_adaptive(x, fs, k=0.5)
    strict = detect_peaks_adaptive(x, fs, k=1.5)
    assert strict.n <= sensitive.n


def test_flat_signal_yields_no_candidates():
    result = detect_peaks_adaptive(np.zeros(2000), 100.0)
    assert result.n == 0
    assert "no_envelope_scale" in result.detector


def test_short_signal_is_skipped_with_a_reason():
    result = detect_peaks_adaptive(np.arange(5.0), 100.0)
    assert result.n == 0
    assert "too_short" in result.detector


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        detect_peaks_adaptive(np.zeros(100), 0.0)
    with pytest.raises(ValueError):
        detect_peaks_adaptive(np.zeros(100), 100.0, k=0.0)
    with pytest.raises(ValueError):
        detect(np.zeros(100), 100.0, detector="unknown")


def test_indices_and_times_are_consistent():
    fs = 100.0
    x = synthetic_scg(fs_hz=fs, duration_s=30.0, seed=3)[:, 0]
    result = detect_peaks_adaptive(x, fs)
    assert np.allclose(result.times_s, result.indices / fs)
    assert np.all(np.diff(result.indices) > 0)


def test_intervals_match_time_differences():
    fs = 100.0
    x = synthetic_scg(fs_hz=fs, duration_s=30.0, seed=3)[:, 0]
    result = detect_peaks_adaptive(x, fs)
    assert np.allclose(result.intervals_s, np.diff(result.times_s))


def test_template_detector_requires_seed_peaks():
    result = detect_peaks_template(np.zeros(4000), 100.0)
    assert result.n == 0
    assert "insufficient" in result.detector or "no_candidates" in result.detector


def test_template_detector_runs_on_a_pulse_train():
    fs = 200.0
    x = synthetic_scg(fs_hz=fs, duration_s=60.0, rate_hz=1.1, noise=0.01, seed=6)[:, 0]
    result = detect_peaks_template(x, fs, refractory_s=0.3, k=1.0)
    assert result.n > 30
    assert result.detector == "template"


def test_envelope_is_smoothed_and_non_negative():
    fs = 100.0
    x = synthetic_scg(fs_hz=fs, duration_s=10.0)[:, 0]
    env = envelope(x, fs, smoothing_s=0.1)
    assert env.size == x.size
    assert np.all(env >= 0.0)
    assert float(np.std(np.diff(env))) < float(np.std(np.diff(np.abs(x))))


def test_interval_statistics_of_empty_array():
    stats = interval_statistics(np.empty(0))
    assert stats["n_intervals"] == 0
    assert np.isnan(stats["interval_median_s"])


def test_interval_statistics_of_known_series():
    stats = interval_statistics(np.array([0.8, 0.8, 0.8, 0.8]))
    assert stats["n_intervals"] == 4
    assert stats["interval_median_s"] == pytest.approx(0.8)
    assert stats["interval_cv"] == pytest.approx(0.0)
