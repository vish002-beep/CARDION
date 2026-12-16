"""Filter design, application, and the Kotlin-portable biquad recurrence."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as scipy_signal

from cardion_research.dsp.filters import (
    Biquad,
    BiquadCascade,
    FilterDesignError,
    apply_sos,
    design_bandpass_sos,
    design_highpass_sos,
    design_lowpass_sos,
    frequency_response,
    measure_passband_gain,
    measure_stopband_gain,
    sos_to_biquads,
    validate_band,
)


def test_validate_band_rejects_above_nyquist():
    with pytest.raises(FilterDesignError, match="Nyquist"):
        validate_band(100.0, 0.5, 50.0)


def test_validate_band_rejects_inverted_edges():
    with pytest.raises(FilterDesignError, match="must exceed"):
        validate_band(100.0, 30.0, 20.0)


def test_validate_band_rejects_zero_low_cutoff():
    with pytest.raises(FilterDesignError, match="low cutoff"):
        validate_band(100.0, 0.0, 20.0)


def test_validate_band_rejects_bad_rate_and_order():
    with pytest.raises(FilterDesignError):
        validate_band(0.0, 0.5, 10.0)
    with pytest.raises(FilterDesignError):
        validate_band(100.0, 0.5, 10.0, order=0)


def test_design_is_stable():
    sos = design_bandpass_sos(100.0, 0.5, 30.0, order=4)
    assert sos.shape[1] == 6
    _, poles, _ = scipy_signal.sos2zpk(sos)
    assert np.all(np.abs(poles) < 1.0)


def test_passband_gain_is_near_one_at_centre():
    fs = 100.0
    sos = design_bandpass_sos(fs, 0.5, 30.0, order=4)
    assert measure_passband_gain(sos, fs, 5.0) == pytest.approx(1.0, abs=0.05)


def test_stopband_is_attenuated():
    fs = 100.0
    sos = design_bandpass_sos(fs, 0.5, 30.0, order=4)
    assert measure_stopband_gain(sos, fs, 0.05) < 0.05
    assert measure_stopband_gain(sos, fs, 45.0) < 0.05


def test_frequency_response_shape():
    fs = 100.0
    sos = design_bandpass_sos(fs, 1.0, 30.0, order=2)
    frequencies = np.array([1.0, 10.0, 40.0])
    response = frequency_response(sos, fs, frequencies)
    assert response.shape == (3,)
    assert np.abs(response[1]) > np.abs(response[2])


def test_zero_phase_preserves_peak_location():
    fs = 200.0
    n = 4000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 5.0 * t)
    sos = design_bandpass_sos(fs, 1.0, 20.0, order=2)
    filtered, mode = apply_sos(x, sos, zero_phase=True)
    assert mode == "zero_phase"
    interior = slice(500, -500)
    assert np.argmax(filtered[interior]) == np.argmax(x[interior])


def test_causal_filter_introduces_lag():
    fs = 200.0
    n = 4000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 5.0 * t)
    sos = design_bandpass_sos(fs, 1.0, 20.0, order=2)
    filtered, mode = apply_sos(x, sos, zero_phase=False)
    assert mode == "causal"
    interior = slice(500, -500)
    lag = int(np.argmax(filtered[interior])) - int(np.argmax(x[interior]))
    assert lag > 0


def test_short_signal_falls_back_to_causal():
    sos = design_bandpass_sos(100.0, 0.5, 30.0, order=4)
    filtered, mode = apply_sos(np.arange(10.0), sos, zero_phase=True)
    assert mode == "causal_fallback_short_signal"
    assert filtered.size == 10


def test_apply_sos_rejects_bad_sos_shape():
    with pytest.raises(ValueError):
        apply_sos(np.zeros(100), np.zeros((3, 5)))


def test_biquad_matches_transposed_direct_form_ii():
    b = np.array([0.2, 0.1, 0.05])
    a = np.array([1.0, -0.5, 0.2])
    values = np.array([1.0, 0.5, -0.3, 0.0, 0.9, -0.9])
    expected = scipy_signal.lfilter(b, a, values)

    biquad = Biquad.from_row(b, a)
    actual = np.array([biquad.process(v) for v in values])
    assert np.allclose(actual, expected, atol=1e-12)


def test_cascade_matches_sosfilt():
    fs = 100.0
    sos = design_bandpass_sos(fs, 1.0, 30.0, order=4)
    rng = np.random.default_rng(7)
    values = rng.normal(size=500)

    expected = scipy_signal.sosfilt(sos, values)
    cascade = BiquadCascade(sos)
    actual = cascade.process_block(values)
    assert np.allclose(actual, expected, atol=1e-10)


def test_cascade_state_carries_across_blocks():
    fs = 100.0
    sos = design_bandpass_sos(fs, 1.0, 30.0, order=2)
    rng = np.random.default_rng(3)
    values = rng.normal(size=400)

    cascade = BiquadCascade(sos)
    blocks = np.concatenate([cascade.process_block(values[:200]), cascade.process_block(values[200:])])
    expected = scipy_signal.sosfilt(sos, values)
    assert np.allclose(blocks, expected, atol=1e-10)


def test_sos_to_biquads_count_and_gain():
    sos = design_bandpass_sos(100.0, 1.0, 30.0, order=4)
    pairs = sos_to_biquads(sos)
    assert len(pairs) == sos.shape[0]
    for b, a in pairs:
        assert a[0] == 1.0


def test_sos_to_biquads_rejects_bad_shape():
    with pytest.raises(ValueError):
        sos_to_biquads(np.zeros((2, 4)))


def test_highpass_and_lowpass_design():
    assert design_highpass_sos(100.0, 0.5).shape[1] == 6
    assert design_lowpass_sos(100.0, 30.0).shape[1] == 6
    with pytest.raises(FilterDesignError):
        design_highpass_sos(100.0, 60.0)
    with pytest.raises(FilterDesignError):
        design_lowpass_sos(100.0, 0.0)
