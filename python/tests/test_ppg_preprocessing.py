"""PPG preprocessing and optical artifact handling tests (synthetic only)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.engine_contracts import ProcessingMode, UnavailableReason
from cardion_research.ppg.config import PPGConfig, load_ppg_config
from cardion_research.ppg.inputs import PPGInput, PPGInterruption, PPGMetadata
from cardion_research.ppg.preprocessing import (
    PPGPreprocessResult,
    PPGPreprocessedSegment,
    PPGSkippedSegment,
    preprocess_ppg,
)


def _metadata(nominal_fs: float = 50.0) -> PPGMetadata:
    return PPGMetadata(
        signal_units="counts",
        nominal_sampling_rate_hz=nominal_fs,
        channel="green",
        sensor_name="synthetic",
        platform="test",
    )


def _uniform(n: int, fs: float = 50.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _ppg_wave(
    n: int,
    *,
    fs: float = 50.0,
    bpm: float = 72.0,
    t0: float = 0.0,
    seed: int = 1,
    noise: float = 0.005,
    baseline: float = 1.0,
    phase_s: float = 0.5,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n, dtype=np.float64) / fs
    drift = baseline + 0.04 * np.sin(2.0 * np.pi * 0.03 * t) + 0.01 * t
    pulses = np.zeros(n, dtype=np.float64)
    period = 60.0 / float(bpm)
    start = phase_s
    count = int((float(t[-1]) - start) / period) + 2
    for index in range(max(count, 0)):
        peak_time = start + index * period
        pulses += np.exp(-0.5 * ((t - peak_time) / 0.09) ** 2)
        pulses += 0.30 * np.exp(-0.5 * ((t - (peak_time + 0.28)) / 0.07) ** 2)
    return drift + 0.15 * pulses + rng.normal(0.0, noise, size=n)


def _make_input(
    signal: np.ndarray,
    timestamps: np.ndarray | None = None,
    *,
    nominal_fs: float = 50.0,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[PPGInterruption, ...] = (),
) -> PPGInput:
    if timestamps is None:
        timestamps = _uniform(signal.size, nominal_fs)
    return PPGInput(
        timestamps_s=timestamps,
        signal=signal,
        metadata=_metadata(nominal_fs),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


@pytest.fixture
def ppg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"


@pytest.fixture
def ppg_config(ppg_config_path: Path) -> PPGConfig:
    return load_ppg_config(ppg_config_path)


def test_clean_synthetic_ppg_produces_one_read_only_filtered_segment(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    data = _make_input(signal, timestamps)
    original_signal = data.signal.copy()
    original_timestamps = data.timestamps_s.copy()

    result = preprocess_ppg(data, ppg_config)

    assert isinstance(result, PPGPreprocessResult)
    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.config_digest == ppg_config.digest()
    assert result.failure_reason is None
    assert result.failure_detail is None
    assert result.skipped_segments == ()
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert isinstance(segment, PPGPreprocessedSegment)
    assert segment.segment_index == 0
    assert segment.start_sample == 0
    assert segment.stop_sample == n
    assert segment.filter_mode == "causal"
    assert segment.duration_s == pytest.approx((n - 1) / 50.0)
    np.testing.assert_array_equal(segment.timestamps_s, timestamps)
    assert segment.signal.shape == (n,)
    assert np.all(np.isfinite(segment.signal))
    # Causal optical anchoring and band-pass remove the DC offset.
    assert abs(float(np.mean(segment.signal))) < 0.05

    # Segment arrays and measurements are read-only; inputs were not mutated.
    with pytest.raises(ValueError):
        segment.signal[0] = 1.0
    with pytest.raises(ValueError):
        segment.timestamps_s[0] = 0.0
    with pytest.raises(TypeError):
        segment.measurements["n_samples"] = 0  # type: ignore[index]
    np.testing.assert_array_equal(data.signal, original_signal)
    np.testing.assert_array_equal(data.timestamps_s, original_timestamps)

    measurements = dict(segment.measurements)
    assert measurements["n_samples"] == n
    assert measurements["median_sampling_rate_hz"] == pytest.approx(50.0)
    assert measurements["max_interval_deviation_ratio"] == pytest.approx(0.0)
    assert measurements["baseline_anchor"] == "first_sample_of_run"
    assert measurements["artifact_fraction_in_base"] == pytest.approx(0.0)
    assert measurements["clipped_count"] == 0

    diag = dict(result.diagnostics)
    assert diag["config_digest"] == ppg_config.digest()
    assert diag["processing_mode"] == "causal_live"
    assert diag["nominal_sampling_rate_hz"] == 50.0
    assert diag["signal_units"] == "counts"
    assert diag["channel"] == "green"
    assert diag["n_input_samples"] == n
    assert diag["n_valid_input_samples"] == n
    assert diag["n_missing_samples"] == 0
    assert diag["missing_fraction"] == 0.0
    assert diag["missing_fraction_exceeded"] is False
    assert diag["contiguous_missing_span_exceeded"] is False
    assert diag["n_interruption_samples"] == 0
    assert diag["n_gap_boundaries"] == 0
    assert diag["n_irregular_interval_boundaries"] == 0
    assert diag["n_interruption_boundaries"] == 0
    assert diag["n_base_segments"] == 1
    assert diag["n_processed_segments"] == 1
    assert diag["n_skipped_segments"] == 0
    assert diag["n_processed_samples"] == n
    assert diag["processed_duration_sum_s"] == pytest.approx((n - 1) / 50.0)
    assert diag["skipped_reason_counts"] == {}


def test_offline_zero_phase_is_distinct_and_short_signal_falls_back(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    data = _make_input(signal, timestamps)
    offline_config = load_ppg_config(
        Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml",
        processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE,
    )
    causal = preprocess_ppg(data, ppg_config)
    offline = preprocess_ppg(data, offline_config)

    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal.config_digest != offline.config_digest
    assert causal.segments[0].filter_mode == "causal"
    assert offline.segments[0].filter_mode == "zero_phase"
    assert not np.array_equal(causal.segments[0].signal, offline.segments[0].signal)

    # A very short accepted segment in offline mode reports the causal fallback
    # instead of hiding it.
    short_config = replace(
        offline_config,
        timing=replace(offline_config.timing, min_segment_duration_s=0.01),
    )
    short_signal = 1.0 + np.array([0.0, 0.1, -0.1, 0.2, -0.2])
    short_result = preprocess_ppg(
        _make_input(short_signal, _uniform(5), nominal_fs=50.0), short_config
    )
    assert short_result.failure_reason is None
    assert len(short_result.segments) == 1
    assert short_result.segments[0].filter_mode == "causal_fallback_short_signal"


def test_filtered_output_is_insensitive_to_constant_optical_dc_offset(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n, baseline=1.0)
    shifted = _ppg_wave(n, baseline=1001.0)
    first = preprocess_ppg(_make_input(signal, timestamps), ppg_config)
    second = preprocess_ppg(_make_input(shifted, timestamps), ppg_config)
    assert first.failure_reason is None and second.failure_reason is None
    np.testing.assert_allclose(
        first.segments[0].signal, second.segments[0].signal, rtol=1e-9, atol=1e-9
    )


def test_recorded_timestamps_and_within_tolerance_jitter_are_preserved(
    ppg_config: PPGConfig,
):
    n = 800
    dt = np.full(n - 1, 0.02, dtype=np.float64)
    dt[1::2] = 0.023  # deviation ratio 0.15 < 0.25; remains one segment.
    timestamps = 100.0 + np.concatenate(([0.0], np.cumsum(dt)))
    signal = _ppg_wave(n)
    data = _make_input(signal, timestamps)
    result = preprocess_ppg(data, ppg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 1
    segment = result.segments[0]
    # The jittered timestamps are preserved exactly and duration is recorded span.
    np.testing.assert_array_equal(segment.timestamps_s, timestamps)
    assert segment.timestamps_s[0] == pytest.approx(100.0)
    assert segment.duration_s == pytest.approx(timestamps[-1] - timestamps[0])
    assert segment.duration_s != pytest.approx((n - 1) / 50.0)
    effective_dt = result.diagnostics["effective_sampling_interval_s"]
    assert effective_dt == pytest.approx(0.0215)
    assert segment.measurements["max_interval_deviation_ratio"] == pytest.approx(
        abs(0.023 - effective_dt) / effective_dt
    )
    assert result.diagnostics["n_gap_boundaries"] == 0
    assert result.diagnostics["n_irregular_interval_boundaries"] == 0


def test_timestamp_gap_splits_into_independent_segments(ppg_config: PPGConfig):
    fs = 50.0
    n_segment = 700
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    timestamps = np.concatenate((t1, t2))
    signal = np.concatenate(
        (_ppg_wave(n_segment, t0=0.0, seed=2), _ppg_wave(n_segment, t0=20.0, seed=3))
    )
    result = preprocess_ppg(_make_input(signal, timestamps), ppg_config)

    assert result.failure_reason is None
    assert len(result.segments) == 2
    assert result.skipped_segments == ()
    assert result.diagnostics["n_gap_boundaries"] == 1
    assert result.diagnostics["n_base_segments"] == 2
    assert result.diagnostics["n_processed_segments"] == 2
    first, second = result.segments
    assert (first.start_sample, first.stop_sample) == (0, n_segment)
    assert (second.start_sample, second.stop_sample) == (n_segment, 2 * n_segment)
    assert first.filter_mode == second.filter_mode == "causal"
    np.testing.assert_array_equal(first.timestamps_s, t1)
    np.testing.assert_array_equal(second.timestamps_s, t2)
    assert first.duration_s == pytest.approx(t1[-1] - t1[0])
    assert second.duration_s == pytest.approx(t2[-1] - t2[0])
    assert second.timestamps_s[0] == pytest.approx(20.0)
    # Each filtered segment has its own run length and measurements.
    assert first.signal.shape == second.signal.shape == (n_segment,)
    assert first.measurements["n_samples"] == n_segment
    assert result.diagnostics["processed_duration_sum_s"] == pytest.approx(
        first.duration_s + second.duration_s
    )


def test_irregular_sampling_boundaries_prevent_long_segments(ppg_config: PPGConfig):
    count = 400
    dt = np.tile(np.array([0.002, 0.018]), (count - 1) // 2 + 1)[: count - 1]
    irregular_t = np.concatenate(([0.0], np.cumsum(dt)))
    signal = _ppg_wave(count)
    result = preprocess_ppg(_make_input(signal, irregular_t), ppg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.IRREGULAR_SAMPLING
    assert "min_segment_duration_s" in (result.failure_detail or "")
    # Relative to the timestamp-derived effective interval (0.010 s midhinge of
    # alternating 0.002 s and 0.018 s), every interval deviates by 80 % (> 25 %).
    effective_dt = result.diagnostics["effective_sampling_interval_s"]
    assert effective_dt == pytest.approx(0.010)
    expected_boundaries = int(
        np.count_nonzero(np.abs(np.diff(irregular_t) - effective_dt) > 0.25 * effective_dt)
    )
    assert result.diagnostics["n_irregular_interval_boundaries"] == expected_boundaries
    assert result.diagnostics["n_processed_segments"] == 0
    assert result.diagnostics["n_skipped_segments"] == result.diagnostics[
        "n_base_segments"
    ]
    assert result.diagnostics["skipped_reason_counts"] == {
        "too_short": result.diagnostics["n_base_segments"]
    }
    assert all(item.reason == "too_short" for item in result.skipped_segments)


def test_missing_samples_are_excluded_never_filled_and_limits_recorded(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n = 1000
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n)
    missing = np.zeros(n, dtype=bool)
    missing[400:450] = True  # 50 samples = 5 % of slots; 0.98 s contiguous span.
    signal_with_nan = signal.copy()
    signal_with_nan[missing] = np.nan
    data = _make_input(signal_with_nan, timestamps, missing_mask=missing)
    result = preprocess_ppg(data, ppg_config)

    assert result.failure_reason is None
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert (segment.start_sample, segment.stop_sample) == (450, 1000)
    assert segment.signal.size == 550
    assert np.all(np.isfinite(segment.signal))
    # The valid values are the recorded values (no fill/interpolation).
    assert np.array_equal(data.signal[:400], signal[:400], equal_nan=True)
    assert np.all(np.isnan(data.signal[missing]))

    diag = result.diagnostics
    assert diag["n_missing_samples"] == 50
    assert diag["missing_fraction"] == pytest.approx(0.05)
    assert diag["missing_fraction_exceeded"] is False
    assert diag["max_missing_run_samples"] == 50
    assert diag["max_missing_run_span_s"] == pytest.approx((449 - 400) / fs)
    assert diag["contiguous_missing_span_exceeded"] is True
    # The preceding 7.98 s span is shorter than 10 s and recorded as skipped.
    assert len(result.skipped_segments) == 1
    skipped = result.skipped_segments[0]
    assert isinstance(skipped, PPGSkippedSegment)
    assert (skipped.start_sample, skipped.stop_sample) == (0, 400)
    assert skipped.reason == "too_short"
    assert skipped.duration_s == pytest.approx(399 / fs)
    assert diag["skipped_reason_counts"] == {"too_short": 1}


def test_interruption_excludes_samples_and_splits_segments(ppg_config: PPGConfig):
    fs = 50.0
    n = 1000
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n)
    interruption = PPGInterruption(4.0, 6.0, "simulated_pause")
    result = preprocess_ppg(
        _make_input(signal, timestamps, interruptions=(interruption,)), ppg_config
    )
    assert result.failure_reason is None
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert (segment.start_sample, segment.stop_sample) == (301, 1000)
    assert result.diagnostics["n_interruption_samples"] == 101
    assert result.diagnostics["n_interruption_boundaries"] == 0
    assert result.skipped_segments[0].reason == "too_short"
    assert result.skipped_segments[0].duration_s == pytest.approx((200 - 1) / fs)


def test_interruption_strictly_between_samples_creates_boundary(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n = 1000
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n)
    # Falls between samples t=4.0 and t=4.02; no sample lies inside the interval.
    interruption = PPGInterruption(4.005, 4.010, "between_samples")
    result = preprocess_ppg(
        _make_input(signal, timestamps, interruptions=(interruption,)), ppg_config
    )
    assert result.failure_reason is None
    assert result.diagnostics["n_interruption_samples"] == 0
    assert result.diagnostics["n_interruption_boundaries"] == 1
    assert len(result.segments) == 1
    assert result.segments[0].start_sample == 201
    assert result.skipped_segments[0].reason == "too_short"


def test_optical_artifact_burst_splits_runs_without_bridging(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n = 3000  # 60 s
    timestamps = _uniform(n, fs)
    t = timestamps
    signal = _ppg_wave(n, noise=0.003)
    burst = (t >= 15.0) & (t <= 17.0)
    signal[burst] += 2.5 * np.sin(2.0 * np.pi * 1.7 * t[burst]) + 1.5 * np.cos(
        2.0 * np.pi * 3.1 * t[burst]
    )
    result = preprocess_ppg(_make_input(signal, timestamps), ppg_config)
    assert result.failure_reason is None
    assert len(result.segments) >= 2
    assert result.diagnostics["n_artifact_rejected_samples"] > 0
    assert result.diagnostics["artifact_rejected_fraction"] > 0.0
    for segment in result.segments:
        assert segment.measurements["artifact_fraction_in_base"] > 0.0
        assert not (15.2 <= segment.timestamps_s[0] <= 16.8)
        assert not (15.2 <= segment.timestamps_s[-1] <= 16.8)
        # No retained segment spans the artifact burst continuously.
        assert not (
            segment.timestamps_s[0] < 15.5 and segment.timestamps_s[-1] > 16.5
        )
    # Both runs are independent, and no input samples were modified.
    assert result.skipped_segments == () or all(
        item.reason in {"too_short_after_artifact_rejection", "too_short"}
        for item in result.skipped_segments
    )


def test_all_artifact_is_rejected_as_motion_artifact(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    aggressive = replace(
        ppg_config, artifact=replace(ppg_config.artifact, factor=0.01)
    )
    result = preprocess_ppg(_make_input(signal, timestamps), aggressive)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.MOTION_ARTIFACT
    assert "artifact-free segment" in (result.failure_detail or "")
    assert result.diagnostics["artifact_rejected_fraction"] > 0.0
    assert result.diagnostics["skipped_reason_counts"].get(
        "too_short_after_artifact_rejection", 0
    ) >= 1


def test_flatline_and_saturation_are_rejected_with_reasons(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    flat = preprocess_ppg(
        _make_input(np.ones(n, dtype=np.float64), timestamps), ppg_config
    )
    assert flat.segments == ()
    assert flat.failure_reason is UnavailableReason.FLATLINE
    assert flat.diagnostics["skipped_reason_counts"] == {"flatline": 1}
    skipped = flat.skipped_segments[0]
    assert skipped.reason == "flatline"
    assert skipped.diagnostics["signal_std"] == pytest.approx(0.0)
    assert skipped.diagnostics["flatline_threshold"] == pytest.approx(
        ppg_config.quality.flatline_std
    )

    signal = _ppg_wave(n)
    saturated = signal.copy()
    saturated[:80] = 4.0
    saturated[-80:] = -4.0
    result = preprocess_ppg(_make_input(saturated, timestamps), ppg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.SATURATION
    assert result.diagnostics["skipped_reason_counts"] == {"saturation": 1}
    skipped = result.skipped_segments[0]
    assert skipped.reason == "saturation"
    assert skipped.diagnostics["clipped_count"] == 160
    assert skipped.diagnostics["clipped_fraction"] == pytest.approx(0.16)
    assert skipped.diagnostics["max_clipped_run_samples"] == 80


def test_ordinary_clean_pulse_peaks_are_not_treated_as_rail_clipping(
    ppg_config: PPGConfig,
):
    n = 1000
    result = preprocess_ppg(
        _make_input(_ppg_wave(n), _uniform(n)), ppg_config
    )
    assert result.failure_reason is None
    measurements = result.segments[0].measurements
    assert measurements["clipped_count"] == 0
    assert measurements["clipped_fraction"] == 0.0


def test_empty_single_sample_and_all_missing_inputs_are_handled_explicitly(
    ppg_config: PPGConfig,
):
    empty = PPGInput(
        timestamps_s=np.empty(0, dtype=np.float64),
        signal=np.empty(0, dtype=np.float64),
        metadata=_metadata(),
    )
    result = preprocess_ppg(empty, ppg_config)
    assert isinstance(result, PPGPreprocessResult)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.INSUFFICIENT_DATA
    assert result.failure_detail == "input contains no samples"
    assert result.diagnostics["n_input_samples"] == 0
    assert result.diagnostics["n_valid_input_samples"] == 0

    single = preprocess_ppg(
        _make_input(np.array([1.0]), np.array([5.0])), ppg_config
    )
    assert single.segments == ()
    assert single.failure_reason is UnavailableReason.INSUFFICIENT_DATA
    assert single.diagnostics["skipped_reason_counts"] == {"too_short": 1}
    assert single.skipped_segments[0].duration_s == 0.0

    n = 500
    mask = np.ones(n, dtype=bool)
    all_missing = preprocess_ppg(
        _make_input(np.full(n, np.nan), _uniform(n), missing_mask=mask), ppg_config
    )
    assert all_missing.segments == ()
    assert all_missing.failure_reason is UnavailableReason.MISSING_SAMPLES
    assert "marked missing" in (all_missing.failure_detail or "")
    assert all_missing.diagnostics["n_missing_samples"] == n
    assert all_missing.skipped_segments == ()


def test_all_interrupted_input_is_gap_or_interruption(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    result = preprocess_ppg(
        _make_input(
            _ppg_wave(n),
            timestamps,
            interruptions=(PPGInterruption(-1.0, 25.0, "paused"),),
        ),
        ppg_config,
    )
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.GAP_OR_INTERRUPTION
    assert result.diagnostics["n_interruption_samples"] == n
    assert result.diagnostics["n_valid_input_samples"] == 0


def test_min_segment_duration_boundary_accepts_exact_and_rejects_below(
    ppg_config: PPGConfig,
):
    config = replace(
        ppg_config,
        timing=replace(ppg_config.timing, min_segment_duration_s=5.0),
    )
    timestamps = _uniform(251)
    envelope = 0.1 * (
        np.sin(2.0 * np.pi * 1.2 * timestamps)
        + 0.5 * np.sin(2.0 * np.pi * 2.5 * timestamps)
    )
    signal = 1.0 + envelope
    accepted = preprocess_ppg(
        _make_input(signal, timestamps), config
    )
    assert accepted.failure_reason is None
    assert len(accepted.segments) == 1
    assert accepted.segments[0].duration_s == pytest.approx(5.0)

    rejected = preprocess_ppg(
        _make_input(signal[:250], timestamps[:250]), config
    )
    assert rejected.segments == ()
    assert rejected.failure_reason is UnavailableReason.INSUFFICIENT_DATA
    assert rejected.skipped_segments[0].reason == "too_short"


def test_unusable_filter_band_for_nominal_rate_returns_unsupported_config(
    ppg_config: PPGConfig,
):
    n = 1000
    # Nominal 5 Hz puts Nyquist below the PPG 4 Hz band edge, so filter design fails.
    timestamps = _uniform(n, 5.0)
    result = preprocess_ppg(
        _make_input(_ppg_wave(n, fs=5.0), timestamps, nominal_fs=5.0), ppg_config
    )
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.UNSUPPORTED_CONFIGURATION
    assert (result.failure_detail or "").startswith("filter_design:")
    assert result.diagnostics["n_processed_segments"] == 0


def test_preprocess_rejects_wrong_argument_types(ppg_config: PPGConfig):
    data = _make_input(_ppg_wave(1000), _uniform(1000))
    with pytest.raises(TypeError, match="PPGInput"):
        preprocess_ppg(object(), ppg_config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PPGConfig"):
        preprocess_ppg(data, object())  # type: ignore[arg-type]


def test_preprocess_result_invariants_are_enforced():
    with pytest.raises(ValueError, match="processing_mode"):
        PPGPreprocessResult(
            processing_mode="causal_live",  # type: ignore[arg-type]
            config_digest="abc",
            segments=(),
            skipped_segments=(),
            diagnostics={},
            failure_reason=UnavailableReason.INSUFFICIENT_DATA,
            failure_detail="none",
        )
    with pytest.raises(ValueError, match="failure_reason is required"):
        PPGPreprocessResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="abc",
            segments=(),
            skipped_segments=(),
            diagnostics={},
        )
    with pytest.raises(ValueError, match="failure_detail"):
        PPGPreprocessResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="abc",
            segments=(),
            skipped_segments=(),
            diagnostics={},
            failure_reason=UnavailableReason.INSUFFICIENT_DATA,
            failure_detail="",
        )


def test_preprocessed_segment_and_skipped_segment_validate_arrays():
    timestamps = np.array([0.0, 0.02, 0.04])
    signal = np.array([1.0, 1.1, 0.9])
    segment = PPGPreprocessedSegment(
        segment_index=0,
        start_sample=0,
        stop_sample=3,
        timestamps_s=timestamps,
        signal=signal,
        duration_s=0.04,
        filter_mode="causal",
        measurements={"n_samples": 3},
    )
    assert segment.signal.flags.writeable is False
    with pytest.raises(ValueError, match="strictly increasing"):
        PPGPreprocessedSegment(
            segment_index=0,
            start_sample=0,
            stop_sample=3,
            timestamps_s=np.array([0.0, 0.0, 0.04]),
            signal=signal,
            duration_s=0.04,
            filter_mode="causal",
        )
    with pytest.raises(ValueError, match="same length"):
        PPGPreprocessedSegment(
            segment_index=0,
            start_sample=0,
            stop_sample=3,
            timestamps_s=timestamps,
            signal=signal[:2],
            duration_s=0.04,
            filter_mode="causal",
        )
    with pytest.raises(ValueError, match="finite"):
        PPGPreprocessedSegment(
            segment_index=0,
            start_sample=0,
            stop_sample=3,
            timestamps_s=timestamps,
            signal=np.array([1.0, np.nan, 0.9]),
            duration_s=0.04,
            filter_mode="causal",
        )
    skipped = PPGSkippedSegment(
        start_sample=0, stop_sample=0, reason="too_short", duration_s=0.0
    )
    assert skipped.reason == "too_short"
    with pytest.raises(ValueError, match="reason"):
        PPGSkippedSegment(
            start_sample=0, stop_sample=1, reason="", duration_s=0.0
        )
