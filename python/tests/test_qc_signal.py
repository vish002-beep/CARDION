"""Amplitude-domain measurements."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.qc.signal import (
    axis_stats,
    clip_fraction,
    duplicate_runs,
    gravity_estimate,
    signal_stats,
)

from .conftest import synthetic_scg


def test_axis_stats_on_constant_axis():
    stats = axis_stats(np.full(100, 3.0))
    assert stats.std == pytest.approx(0.0)
    assert stats.n_unique == 1
    assert stats.quant_step == 0.0


def test_axis_stats_rejects_empty():
    with pytest.raises(ValueError):
        axis_stats(np.empty(0))


def test_quantisation_step_matches_grid():
    values = np.round(np.linspace(-1, 1, 2001), 2)
    stats = axis_stats(values)
    assert stats.quant_step == pytest.approx(0.01, abs=1e-12)


def test_duplicate_runs_detects_every_other_sample_repeated():
    base = np.arange(100, dtype=np.float64)
    xyz = np.column_stack((base, base, base))
    doubled = np.repeat(xyz, 2, axis=0)
    fraction, longest = duplicate_runs(doubled)
    # 200 samples, 199 consecutive pairs, 100 of them identical.
    assert fraction == pytest.approx(100 / 199, abs=1e-12)
    assert longest == 1


def test_duplicate_runs_clean_signal_is_zero():
    xyz = synthetic_scg(duration_s=5.0, noise=0.05)
    fraction, longest = duplicate_runs(xyz)
    assert fraction == 0.0
    assert longest == 0


def test_duplicate_runs_handles_single_sample():
    assert duplicate_runs(np.zeros((1, 3))) == (0.0, 0)


def test_clip_fraction_detects_rail():
    values = np.linspace(-1, 1, 1000)
    xyz = np.column_stack((values, values, values))
    xyz[:100, 0] = 1.0  # 10% pinned at the extreme
    fraction, count = clip_fraction(xyz)
    # 100 pinned samples plus the single natural maximum from linspace.
    assert count == 101
    assert fraction == pytest.approx(101 / 1000, abs=1e-12)


def test_clip_fraction_clean_signal_is_small():
    xyz = synthetic_scg(duration_s=10.0, noise=0.05)
    fraction, count = clip_fraction(xyz)
    # Exactly one sample per axis necessarily sits at the extreme, so the
    # measurement is never zero; the flag layer requires >= 3 such samples.
    assert count <= 2
    assert fraction < 0.005


def test_signal_stats_reports_flatline_axis():
    n = 500
    rng = np.random.default_rng(1)
    xyz = np.column_stack((np.zeros(n), rng.normal(0, 1, n), rng.normal(0, 1, n)))
    stats = signal_stats(xyz)
    assert stats.flatline_axis_count == 1
    assert stats.std_x == 0.0


def test_signal_stats_rejects_wrong_shape():
    with pytest.raises(ValueError):
        signal_stats(np.zeros((10, 2)))


def test_signal_stats_rejects_empty():
    with pytest.raises(ValueError):
        signal_stats(np.zeros((0, 3)))


def test_gravity_estimate_recovers_offset():
    xyz = synthetic_scg(duration_s=10.0)
    shifted = xyz + np.array([0.0, 0.0, 9.81])
    magnitude, direction = gravity_estimate(shifted)
    assert magnitude == pytest.approx(9.81, abs=0.05)
    assert direction[2] == pytest.approx(1.0, abs=0.02)


def test_gravity_estimate_rejects_empty():
    with pytest.raises(ValueError):
        gravity_estimate(np.empty((0, 3)))
