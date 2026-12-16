"""Wavelet denoising (optional dependency)."""

from __future__ import annotations

import numpy as np
import pytest

pywt = pytest.importorskip("pywt")

from cardion_research.dsp.wavelet import max_level, wavelet_denoise  # noqa: E402


def test_max_level_is_positive_for_a_long_signal():
    assert max_level(10000, "db4") > 3


def test_denoising_reduces_high_frequency_noise():
    fs = 200.0
    n = 8000
    t = np.arange(n) / fs
    clean = np.sin(2 * np.pi * 5.0 * t)
    rng = np.random.default_rng(11)
    noisy = clean + rng.normal(0.0, 0.3, n)

    result = wavelet_denoise(noisy, wavelet="db4", level=4, mode="soft")
    assert result.applied
    assert result.level_used <= 4
    error_before = float(np.std(noisy - clean))
    error_after = float(np.std(result.signal - clean))
    assert error_after < error_before


def test_output_length_matches_input():
    x = np.random.default_rng(5).normal(size=1234)
    result = wavelet_denoise(x, level=3)
    assert result.signal.size == x.size


def test_level_is_capped_to_available():
    x = np.random.default_rng(5).normal(size=200)
    result = wavelet_denoise(x, level=20)
    assert result.level_requested == 20
    assert result.level_used < 20


def test_short_signal_is_returned_unchanged():
    x = np.linspace(0, 1, 5)
    result = wavelet_denoise(x)
    assert not result.applied
    assert np.array_equal(result.signal, x)


def test_constant_signal_is_not_denoised():
    x = np.full(500, 2.5)
    result = wavelet_denoise(x)
    assert not result.applied
    # The detail coefficients hold only floating-point residue, so the noise
    # estimate is negligible rather than exactly zero.
    assert result.sigma < 1e-9
    assert np.allclose(result.signal, x)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        wavelet_denoise(np.zeros(500), mode="garrote")


def test_unknown_threshold_rule_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        wavelet_denoise(np.zeros(500), threshold="sure")


def test_threshold_value_matches_universal_rule():
    rng = np.random.default_rng(2)
    x = rng.normal(size=4096)
    result = wavelet_denoise(x, level=3)
    expected = result.sigma * np.sqrt(2.0 * np.log(x.size))
    assert result.threshold_value == pytest.approx(expected, rel=1e-9)
