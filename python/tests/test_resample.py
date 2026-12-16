"""Resampling policy: never upsample, always anti-alias."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.dsp.resample import (
    ResamplingError,
    anti_alias_cutoff,
    effective_rate,
    resample_poly_safe,
)


def test_upsampling_is_refused():
    with pytest.raises(ResamplingError, match="Upsampling|upsampling"):
        resample_poly_safe(np.zeros(100), 100.0, 200.0)


def test_equal_rate_returns_copy():
    x = np.arange(50.0)
    out = resample_poly_safe(x, 100.0, 100.0)
    assert np.array_equal(out, x)
    assert out is not x


def test_downsampling_preserves_a_low_frequency_tone():
    fs_in = 200.0
    fs_out = 50.0
    n = 4000
    t = np.arange(n) / fs_in
    x = np.sin(2 * np.pi * 3.0 * t)

    y = resample_poly_safe(x, fs_in, fs_out)
    t_out = np.arange(y.size) / fs_out
    reference = np.sin(2 * np.pi * 3.0 * t_out)
    interior = slice(20, -20)
    assert np.corrcoef(y[interior], reference[interior])[0, 1] > 0.99


def test_downsampling_removes_content_above_new_nyquist():
    fs_in = 400.0
    fs_out = 50.0
    n = 8000
    t = np.arange(n) / fs_in
    x = np.sin(2 * np.pi * 60.0 * t)  # above the new 25 Hz Nyquist
    y = resample_poly_safe(x, fs_in, fs_out)
    assert float(np.std(y)) < 0.2


def test_empty_input_is_refused():
    with pytest.raises(ResamplingError):
        resample_poly_safe(np.empty(0), 100.0, 50.0)


def test_invalid_rates_are_refused():
    x = np.zeros(100)
    with pytest.raises(ResamplingError):
        resample_poly_safe(x, 0.0, 50.0)
    with pytest.raises(ResamplingError):
        resample_poly_safe(x, 100.0, 0.0)
    with pytest.raises(ResamplingError):
        resample_poly_safe(x, float("nan"), 50.0)


def test_effective_rate_reports_rational_approximation():
    rate = effective_rate(99.95, 50.0)
    assert rate == pytest.approx(50.0, rel=1e-3)


def test_anti_alias_cutoff_below_nyquist():
    assert anti_alias_cutoff(50.0) == pytest.approx(22.5)
    with pytest.raises(ResamplingError):
        anti_alias_cutoff(50.0, fraction=0.6)
