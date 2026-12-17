"""SCG preprocessing and artifact-handling tests using synthetic inputs only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.dsp.filters import apply_sos, design_bandpass_sos
from cardion_research.engine_contracts import ProcessingMode, UnavailableReason
from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.inputs import SCGInput, SCGMetadata, SensorInterruption
from cardion_research.scg.preprocessing import (
    SKIPPED_FLATLINE,
    SKIPPED_MOTION,
    SKIPPED_SATURATION,
    SKIPPED_TOO_SHORT,
    SKIPPED_TOO_SHORT_AFTER_ARTIFACT,
    SCGPreprocessResult,
    SCGPreprocessedSegment,
    preprocess_scg,
)


def _metadata(nominal_fs: float = 100.0) -> SCGMetadata:
    return SCGMetadata(
        acceleration_units="m/s^2",
        nominal_sampling_rate_hz=nominal_fs,
        sensor_name="synthetic",
        platform="test",
    )


def _axes(
    n: int,
    fs: float = 100.0,
    seed: int = 0,
    amplitude: float = 1.0,
    noise: float = 0.02,
    t0: float = 0.0,
) -> np.ndarray:
    """Deterministic multi-tone synthetic axes with an approximately steady RMS."""
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n, dtype=np.float64) / fs
    base = amplitude * (
        0.25 * np.sin(2.0 * np.pi * 1.2 * t)
        + 0.15 * np.sin(2.0 * np.pi * 5.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 13.0 * t)
    )
    x = base + rng.normal(0.0, noise, n)
    y = 0.7 * base + rng.normal(0.0, noise, n)
    z = 0.4 * base + rng.normal(0.0, noise, n)
    return np.column_stack((x, y, z))


def _uniform(n: int, fs: float = 100.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _input(
    xyz: np.ndarray,
    timestamps: np.ndarray | None = None,
    *,
    nominal_fs: float = 100.0,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[SensorInterruption, ...] = (),
) -> SCGInput:
    n = xyz.shape[0]
    if timestamps is None:
        timestamps = _uniform(n, nominal_fs)
    return SCGInput(
        timestamps_s=timestamps,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        metadata=_metadata(nominal_fs),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


@pytest.fixture
def scg_config() -> SCGConfig:
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    return load_scg_config(path)


def _assert_no_segments(result: SCGPreprocessResult, reason: UnavailableReason):
    assert result.segments == ()
    assert result.failure_reason is reason
    assert result.failure_detail
    assert result.diagnostics["n_processed_segments"] == 0


# ---------------------------------------------------------------------------
# Valid processing and processing-mode separation
# ---------------------------------------------------------------------------


def test_valid_causal_segment_preserves_timestamps_and_is_read_only(scg_config: SCGConfig):
    n = 1500
    timestamps = _uniform(n)
    xyz = _axes(n)
    data = _input(xyz, timestamps)
    before_t = data.timestamps_s.copy()
    before_x = data.x.copy()

    result = preprocess_scg(data, scg_config)

    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.failure_reason is None
    assert result.failure_detail is None
    assert result.config_digest == scg_config.digest()
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert segment.segment_index == 0
    assert (segment.start_sample, segment.stop_sample) == (0, n)
    assert segment.duration_s == pytest.approx((n - 1) / 100.0)
    np.testing.assert_array_equal(segment.timestamps_s, timestamps)
    assert segment.filter_mode == "causal"
    assert segment.measurements["filter_mode"] == "causal"
    np.testing.assert_allclose(segment.x, apply_sos(xyz[:, 0] - xyz[0, 0], design_bandpass_sos(100.0, 0.5, 30.0, 4), zero_phase=False)[0])
    np.testing.assert_allclose(segment.magnitude, np.sqrt(segment.x**2 + segment.y**2 + segment.z**2))
    assert np.all(np.isfinite(segment.x)) and np.all(np.isfinite(segment.magnitude))
    for array in (segment.timestamps_s, segment.x, segment.y, segment.z, segment.magnitude):
        with pytest.raises(ValueError):
            array[0] = 0.0
    assert result.diagnostics["n_input_samples"] == n
    assert result.diagnostics["n_processed_samples"] == n
    assert result.diagnostics["n_gap_boundaries"] == 0
    assert result.diagnostics["n_irregular_interval_boundaries"] == 0
    assert result.diagnostics["n_skipped_segments"] == 0

    # Input remains unchanged.
    np.testing.assert_array_equal(data.timestamps_s, before_t)
    np.testing.assert_array_equal(data.x, before_x)


def test_offline_zero_phase_mode_is_explicit_and_differs(scg_config: SCGConfig):
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    offline_config = load_scg_config(path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE)
    data = _input(_axes(1500), _uniform(1500))
    causal = preprocess_scg(data, scg_config)
    offline = preprocess_scg(data, offline_config)

    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal.config_digest != offline.config_digest
    assert causal.segments[0].filter_mode == "causal"
    assert offline.segments[0].filter_mode == "zero_phase"
    assert offline.diagnostics["processing_mode"] == "offline_zero_phase"
    assert offline.segments[0].start_sample == causal.segments[0].start_sample
    assert offline.segments[0].stop_sample == causal.segments[0].stop_sample
    np.testing.assert_array_equal(
        offline.segments[0].timestamps_s, causal.segments[0].timestamps_s
    )
    assert not np.allclose(offline.segments[0].x, causal.segments[0].x)


def test_offline_short_signal_fallback_is_reported(scg_config: SCGConfig):
    short_config = replace(
        replace(scg_config, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE),
        timing=replace(scg_config.timing, min_segment_duration_s=0.03),
    )
    data = _input(_axes(5), _uniform(5))
    result = preprocess_scg(data, short_config)
    assert result.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert len(result.segments) == 1
    assert result.segments[0].filter_mode == "causal_fallback_short_signal"
    assert result.segments[0].measurements["filter_mode"] == "causal_fallback_short_signal"


def test_preprocessing_is_deterministic_and_does_not_mutate_input(scg_config: SCGConfig):
    data = _input(_axes(1200), _uniform(1200))
    snapshots = {
        "timestamps_s": data.timestamps_s.copy(),
        "x": data.x.copy(),
        "y": data.y.copy(),
        "z": data.z.copy(),
    }
    first = preprocess_scg(data, scg_config)
    second = preprocess_scg(data, scg_config)
    assert first.config_digest == second.config_digest
    assert len(first.segments) == len(second.segments) == 1
    np.testing.assert_array_equal(first.segments[0].x, second.segments[0].x)
    np.testing.assert_array_equal(first.segments[0].magnitude, second.segments[0].magnitude)
    assert dict(first.diagnostics) == dict(second.diagnostics)
    for name, expected in snapshots.items():
        np.testing.assert_array_equal(getattr(data, name), expected)


# ---------------------------------------------------------------------------
# Empty, short, and duration boundaries
# ---------------------------------------------------------------------------


def test_empty_input_returns_unavailable_insufficient_data(scg_config: SCGConfig):
    data = SCGInput(
        timestamps_s=np.empty(0),
        x=np.empty(0),
        y=np.empty(0),
        z=np.empty(0),
        metadata=_metadata(),
    )
    result = preprocess_scg(data, scg_config)
    _assert_no_segments(result, UnavailableReason.INSUFFICIENT_DATA)
    assert result.skipped_segments == ()
    assert result.diagnostics["n_input_samples"] == 0
    assert result.diagnostics["n_base_segments"] == 0


def test_single_sample_boundary_is_unavailable(scg_config: SCGConfig):
    data = _input(_axes(1), np.array([5.0]))
    result = preprocess_scg(data, scg_config)
    _assert_no_segments(result, UnavailableReason.INSUFFICIENT_DATA)
    assert len(result.skipped_segments) == 1
    assert result.skipped_segments[0].reason == SKIPPED_TOO_SHORT
    assert result.skipped_segments[0].duration_s == 0.0


def test_min_segment_duration_boundary_exactly_accepted_and_just_below_rejected(
    scg_config: SCGConfig,
):
    config = replace(
        scg_config,
        timing=replace(scg_config.timing, min_segment_duration_s=1.0),
    )
    accepted = preprocess_scg(_input(_axes(101), _uniform(101)), config)
    assert accepted.failure_reason is None
    assert len(accepted.segments) == 1
    assert accepted.segments[0].duration_s == pytest.approx(1.0)

    rejected = preprocess_scg(_input(_axes(100), _uniform(100)), config)
    _assert_no_segments(rejected, UnavailableReason.INSUFFICIENT_DATA)
    assert rejected.skipped_segments[0].reason == SKIPPED_TOO_SHORT
    assert rejected.skipped_segments[0].duration_s == pytest.approx(0.99)


# ---------------------------------------------------------------------------
# Irregular timestamps
# ---------------------------------------------------------------------------


def test_irregular_within_tolerance_is_processed_with_measurement(scg_config: SCGConfig):
    n = 1501
    dt = np.tile(np.array([0.009, 0.011]), 750)
    timestamps = np.concatenate(([0.0], np.cumsum(dt)))
    assert timestamps.size == n
    data = _input(_axes(n), timestamps)
    result = preprocess_scg(data, scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 1
    segment = result.segments[0]
    np.testing.assert_array_equal(segment.timestamps_s, timestamps)
    assert result.diagnostics["n_irregular_interval_boundaries"] == 0
    assert result.diagnostics["n_gap_boundaries"] == 0
    assert segment.measurements["max_interval_deviation_ratio"] == pytest.approx(0.1)
    assert segment.measurements["median_sampling_rate_hz"] == pytest.approx(100.0)


def test_irregular_interval_splits_segment_without_crossing(scg_config: SCGConfig):
    t1 = _uniform(2000)
    t2 = 20.01 + _uniform(2000)
    timestamps = np.concatenate((t1, t2))
    xyz = _axes(4000)
    result = preprocess_scg(_input(xyz, timestamps), scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 2
    assert result.diagnostics["n_irregular_interval_boundaries"] == 1
    assert result.diagnostics["n_gap_boundaries"] == 0
    first, second = result.segments
    assert (first.start_sample, first.stop_sample) == (0, 2000)
    assert (second.start_sample, second.stop_sample) == (2000, 4000)
    np.testing.assert_array_equal(first.timestamps_s, t1)
    np.testing.assert_array_equal(second.timestamps_s, t2)
    assert first.timestamps_s[-1] == pytest.approx(19.99)
    assert second.timestamps_s[0] == pytest.approx(20.01)


def test_severe_irregular_sampling_returns_unavailable_irregular(scg_config: SCGConfig):
    n = 200
    dt = np.tile(np.array([0.002, 0.018]), (n - 1) // 2 + 1)[: n - 1]
    timestamps = np.concatenate(([0.0], np.cumsum(dt)))
    result = preprocess_scg(_input(_axes(n), timestamps), scg_config)
    _assert_no_segments(result, UnavailableReason.IRREGULAR_SAMPLING)
    assert result.diagnostics["n_irregular_interval_boundaries"] == n - 1
    assert result.diagnostics["n_gap_boundaries"] == 0
    assert result.diagnostics["skipped_reason_counts"] == {SKIPPED_TOO_SHORT: n}


# ---------------------------------------------------------------------------
# Gaps, missing samples, and explicit interruptions
# ---------------------------------------------------------------------------


def test_gap_splits_into_independent_segments_and_reports_boundaries(scg_config: SCGConfig):
    t1 = _uniform(1500)
    t2 = 17.0 + _uniform(1500)
    timestamps = np.concatenate((t1, t2))
    xyz = _axes(3000)
    data = _input(xyz, timestamps)
    result = preprocess_scg(data, scg_config)

    assert result.failure_reason is None
    assert len(result.segments) == 2
    assert result.diagnostics["n_gap_boundaries"] == 1
    first, second = result.segments
    assert (first.start_sample, first.stop_sample) == (0, 1500)
    assert (second.start_sample, second.stop_sample) == (1500, 3000)
    np.testing.assert_array_equal(first.timestamps_s, t1)
    np.testing.assert_array_equal(second.timestamps_s, t2)
    assert first.duration_s == pytest.approx(14.99)
    assert second.duration_s == pytest.approx(14.99)
    assert first.timestamps_s[-1] < 17.0 <= second.timestamps_s[0]

    sos = design_bandpass_sos(100.0, 0.5, 30.0, 4)
    np.testing.assert_allclose(first.x, apply_sos(xyz[:1500, 0] - xyz[0, 0], sos, zero_phase=False)[0])
    np.testing.assert_allclose(second.x, apply_sos(xyz[1500:, 0] - xyz[1500, 0], sos, zero_phase=False)[0])


def test_gap_with_short_residual_segments_is_unavailable_gap(scg_config: SCGConfig):
    timestamps = np.concatenate((_uniform(500), 10.0 + _uniform(500)))
    result = preprocess_scg(_input(_axes(1000), timestamps), scg_config)
    _assert_no_segments(result, UnavailableReason.GAP_OR_INTERRUPTION)
    assert result.diagnostics["n_gap_boundaries"] == 1
    assert result.diagnostics["skipped_reason_counts"] == {SKIPPED_TOO_SHORT: 2}


def test_missing_samples_are_excluded_not_interpolated(scg_config: SCGConfig):
    n = 3000
    timestamps = _uniform(n)
    xyz = _axes(n)
    missing = np.zeros(n, dtype=bool)
    missing[1498:1503] = True
    xyz[missing, :] = np.nan
    data = _input(xyz, timestamps, missing_mask=missing)
    before = data.timestamps_s.copy()

    result = preprocess_scg(data, scg_config)

    assert result.failure_reason is None
    assert len(result.segments) == 2
    first, second = result.segments
    assert (first.start_sample, first.stop_sample) == (0, 1498)
    assert (second.start_sample, second.stop_sample) == (1503, n)
    np.testing.assert_array_equal(first.timestamps_s, timestamps[:1498])
    np.testing.assert_array_equal(second.timestamps_s, timestamps[1503:])
    assert np.all(np.isfinite(first.x)) and np.all(np.isfinite(second.x))
    assert np.all(np.isfinite(first.magnitude)) and np.all(np.isfinite(second.magnitude))
    assert result.diagnostics["n_missing_samples"] == 5
    assert result.diagnostics["missing_fraction"] == pytest.approx(5 / n)
    assert result.diagnostics["max_missing_run_samples"] == 5
    assert result.diagnostics["max_missing_run_span_s"] == pytest.approx(0.04)
    assert result.diagnostics["missing_fraction_exceeded"] is False
    assert result.diagnostics["contiguous_missing_span_exceeded"] is False
    assert result.diagnostics["n_processed_samples"] == n - 5
    np.testing.assert_array_equal(data.timestamps_s, before)


def test_missing_limits_are_evaluated_as_diagnostics_without_interpolation(
    scg_config: SCGConfig,
):
    n = 3000
    timestamps = _uniform(n)
    xyz = _axes(n)
    missing = np.zeros(n, dtype=bool)
    missing[1200:1600] = True
    xyz[missing, :] = np.nan
    result = preprocess_scg(
        _input(xyz, timestamps, missing_mask=missing), scg_config
    )
    assert result.failure_reason is None
    assert result.diagnostics["missing_fraction_exceeded"] is True
    assert result.diagnostics["contiguous_missing_span_exceeded"] is True
    assert result.diagnostics["max_missing_run_samples"] == 400
    assert result.diagnostics["n_processed_samples"] == n - 400
    assert len(result.segments) == 2
    assert all(
        np.all(np.isfinite(seg.x)) and np.all(np.isfinite(seg.magnitude))
        for seg in result.segments
    )


def test_all_missing_input_unavailable_missing_samples(scg_config: SCGConfig):
    n = 300
    xyz = np.full((n, 3), np.nan)
    missing = np.ones(n, dtype=bool)
    result = preprocess_scg(
        _input(xyz, _uniform(n), missing_mask=missing), scg_config
    )
    _assert_no_segments(result, UnavailableReason.MISSING_SAMPLES)
    assert result.diagnostics["missing_fraction"] == 1.0
    assert result.diagnostics["n_valid_input_samples"] == 0


def test_interruption_excludes_inclusive_interval_and_splits(scg_config: SCGConfig):
    n = 3000
    timestamps = _uniform(n)
    xyz = _axes(n)
    result = preprocess_scg(
        _input(xyz, timestamps, interruptions=(SensorInterruption(14.0, 16.0, "paused"),)),
        scg_config,
    )
    assert result.failure_reason is None
    assert len(result.segments) == 2
    first, second = result.segments
    assert (first.start_sample, first.stop_sample) == (0, 1400)
    assert (second.start_sample, second.stop_sample) == (1601, n)
    assert not np.any(
        (first.timestamps_s >= 14.0) & (first.timestamps_s <= 16.0)
    )
    assert not np.any(
        (second.timestamps_s >= 14.0) & (second.timestamps_s <= 16.0)
    )
    assert result.diagnostics["n_interruption_samples"] == 201
    # The interrupted interval excludes samples directly, so there is no
    # additional between-valid-samples interruption boundary to count.
    assert result.diagnostics["n_interruption_boundaries"] == 0
    assert result.diagnostics["n_processed_samples"] == n - 201


def test_interruption_leaving_only_short_residuals_is_unavailable_gap(
    scg_config: SCGConfig,
):
    n = 1000
    result = preprocess_scg(
        _input(
            _axes(n),
            _uniform(n),
            interruptions=(SensorInterruption(4.0, 6.0, "paused"),),
        ),
        scg_config,
    )
    _assert_no_segments(result, UnavailableReason.GAP_OR_INTERRUPTION)
    assert result.diagnostics["n_interruption_samples"] == 201
    assert result.diagnostics["skipped_reason_counts"] == {SKIPPED_TOO_SHORT: 2}


def test_interruption_between_samples_still_splits(scg_config: SCGConfig):
    n = 3000
    timestamps = _uniform(n)
    result = preprocess_scg(
        _input(
            _axes(n),
            timestamps,
            interruptions=(SensorInterruption(14.0004, 14.0006, "brief"),),
        ),
        scg_config,
    )
    assert result.failure_reason is None
    assert len(result.segments) == 2
    first, second = result.segments
    assert first.timestamps_s[-1] == pytest.approx(14.0)
    assert second.timestamps_s[0] == pytest.approx(14.01)
    assert result.diagnostics["n_interruption_samples"] == 0
    assert result.diagnostics["n_interruption_boundaries"] == 1


def test_all_samples_in_interruption_unavailable_gap(scg_config: SCGConfig):
    n = 1500
    result = preprocess_scg(
        _input(
            _axes(n),
            _uniform(n),
            interruptions=(SensorInterruption(-1.0, 20.0, "paused"),),
        ),
        scg_config,
    )
    _assert_no_segments(result, UnavailableReason.GAP_OR_INTERRUPTION)
    assert result.diagnostics["interruption_fraction"] == 1.0
    assert result.diagnostics["n_valid_input_samples"] == 0


# ---------------------------------------------------------------------------
# Flatline, saturation, motion, and noisy signal handling
# ---------------------------------------------------------------------------


def test_flatline_segment_rejected_and_unavailable_flatline(scg_config: SCGConfig):
    n = 1500
    xyz = np.column_stack(
        (np.zeros(n), np.zeros(n), np.full(n, 9.81))
    )
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    _assert_no_segments(result, UnavailableReason.FLATLINE)
    assert len(result.skipped_segments) == 1
    skipped = result.skipped_segments[0]
    assert skipped.reason == SKIPPED_FLATLINE
    assert skipped.duration_s == pytest.approx(14.99)
    assert result.diagnostics["skipped_reason_counts"] == {SKIPPED_FLATLINE: 1}


def test_partial_flatline_axis_is_retained_with_diagnostic(scg_config: SCGConfig):
    n = 1500
    xyz = _axes(n)
    xyz[:, 1] = 0.0
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 1
    assert tuple(result.segments[0].measurements["flatline_axes"]) == ("y",)


def test_saturation_segment_rejected_and_unavailable_saturation(scg_config: SCGConfig):
    n = 1500
    t = np.arange(n, dtype=np.float64) / 100.0
    x = np.clip(5.0 * np.sin(2.0 * np.pi * 1.2 * t), -1.0, 1.0)
    y = 0.2 * np.sin(2.0 * np.pi * 1.1 * t)
    z = 0.1 * np.sin(2.0 * np.pi * 2.3 * t)
    xyz = np.column_stack((x, y, z))
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    _assert_no_segments(result, UnavailableReason.SATURATION)
    assert len(result.skipped_segments) == 1
    skipped = result.skipped_segments[0]
    assert skipped.reason == SKIPPED_SATURATION
    assert skipped.diagnostics["clipped_count"] >= 3
    assert result.diagnostics["skipped_reason_counts"] == {SKIPPED_SATURATION: 1}


def test_motion_region_is_split_out_and_reported(scg_config: SCGConfig):
    n = 3000
    fs = 100.0
    t = np.arange(n, dtype=np.float64) / fs
    xyz = _axes(n, amplitude=0.15)
    burst = (t >= 5.0) & (t <= 7.0)
    xyz[burst, :] += 5.0 * np.column_stack(
        (
            np.sin(2.0 * np.pi * 3.0 * t[burst]),
            np.cos(2.0 * np.pi * 3.0 * t[burst]),
            np.sin(2.0 * np.pi * 2.0 * t[burst]),
        )
    )
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    assert result.failure_reason is None
    assert len(result.segments) >= 1
    assert result.diagnostics["n_motion_rejected_samples"] > 0
    assert result.diagnostics["motion_rejected_fraction"] > 0.0
    assert result.diagnostics["n_processed_samples"] < n
    assert result.segments[-1].start_sample > 0
    assert any(
        item.reason == SKIPPED_TOO_SHORT_AFTER_ARTIFACT
        for item in result.skipped_segments
    )
    assert all(np.all(np.isfinite(seg.magnitude)) for seg in result.segments)


def test_all_motion_fragmented_below_min_duration_unavailable_motion(
    scg_config: SCGConfig,
):
    n = 1200
    t = np.arange(n, dtype=np.float64) / 100.0
    xyz = _axes(n, amplitude=0.15)
    burst = (t >= 5.0) & (t <= 7.0)
    xyz[burst, :] += 5.0 * np.column_stack(
        (
            np.sin(2.0 * np.pi * 3.0 * t[burst]),
            np.cos(2.0 * np.pi * 3.0 * t[burst]),
            np.sin(2.0 * np.pi * 2.0 * t[burst]),
        )
    )
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    _assert_no_segments(result, UnavailableReason.MOTION_ARTIFACT)
    assert result.diagnostics["n_motion_rejected_samples"] > 0
    assert any(
        item.reason == SKIPPED_TOO_SHORT_AFTER_ARTIFACT
        for item in result.skipped_segments
    )


def test_noisy_segment_is_preserved_for_quality_stage(scg_config: SCGConfig):
    rng = np.random.default_rng(42)
    n = 1500
    xyz = rng.normal(0.0, 0.25, size=(n, 3))
    result = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 1
    assert result.diagnostics["n_skipped_segments"] == 0
    assert np.all(np.isfinite(result.segments[0].magnitude))


# ---------------------------------------------------------------------------
# Unsupported configuration / sampling rate
# ---------------------------------------------------------------------------


def test_invalid_band_for_sampling_rate_returns_unsupported_configuration(
    scg_config: SCGConfig,
):
    n = 100
    data = _input(
        _axes(n, fs=5.0),
        _uniform(n, fs=5.0),
        nominal_fs=5.0,
    )
    result = preprocess_scg(data, scg_config)
    _assert_no_segments(result, UnavailableReason.UNSUPPORTED_CONFIGURATION)
    assert result.failure_detail is not None
    assert result.failure_detail.startswith("filter_design:")
    assert result.diagnostics["n_input_samples"] == n


def test_result_contract_invariants_reject_inconsistent_states(
    scg_config: SCGConfig,
):
    result = preprocess_scg(_input(_axes(1200), _uniform(1200)), scg_config)
    segment = result.segments[0]
    with pytest.raises(ValueError):
        SCGPreprocessResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            segments=(segment,),
            skipped_segments=(),
            diagnostics={},
            failure_reason=None,
            failure_detail="should not be set with segments",
        )
    with pytest.raises(ValueError):
        SCGPreprocessResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            segments=(),
            skipped_segments=(),
            diagnostics={},
            failure_reason=None,
            failure_detail="missing reason",
        )
    with pytest.raises(ValueError):
        SCGPreprocessedSegment(
            segment_index=0,
            start_sample=0,
            stop_sample=2,
            timestamps_s=np.array([0.0, 0.01]),
            x=np.array([0.0]),
            y=np.array([0.0, 0.0]),
            z=np.array([0.0, 0.0]),
            magnitude=np.array([0.0, 1.0]),
            duration_s=0.01,
            filter_mode="causal",
        )


def test_gravity_bearing_motion_burst_is_detected_and_split_out(scg_config: SCGConfig):
    fs = 100.0
    n = 3000  # 30 s
    timestamps = _uniform(n, fs=fs)
    rng = np.random.default_rng(7)
    xyz = np.column_stack(
        (
            np.full(n, 1.2) + 0.02 * np.sin(2.0 * np.pi * 1.2 * timestamps) + 0.005 * rng.standard_normal(n),
            np.full(n, 0.8) + 0.02 * np.cos(2.0 * np.pi * 1.2 * timestamps) + 0.005 * rng.standard_normal(n),
            np.full(n, 9.7) + 0.08 * np.sin(2.0 * np.pi * 1.2 * timestamps) + 0.005 * rng.standard_normal(n),
        )
    )
    # 2 s handling burst at t = 14..16 s (~4.5 m/s^2) on top of ~9.8 m/s^2 gravity.
    burst = slice(1400, 1600)
    xyz[burst, 0] += 3.5 * np.sin(2.0 * np.pi * 3.0 * timestamps[burst])
    xyz[burst, 2] += 3.0 * np.cos(2.0 * np.pi * 3.0 * timestamps[burst])

    result = preprocess_scg(_input(xyz, timestamps, nominal_fs=50.0), scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 2
    assert result.diagnostics["n_motion_rejected_samples"] >= 150
    for segment in result.segments:
        # First-sample anchoring prevents ~9.7 m/s^2 gravity step impulse at sample 0.
        assert abs(float(segment.z[0])) < 0.05
        assert float(np.max(np.abs(segment.z[:25]))) < 0.5


def test_causal_first_sample_anchoring_eliminates_gravity_step_transient(
    scg_config: SCGConfig,
):
    n = 1500
    timestamps = _uniform(n, fs=100.0)
    baseline = np.column_stack(
        (
            0.05 * np.sin(2.0 * np.pi * 1.234 * timestamps) + 0.005 * np.sin(2.0 * np.pi * 0.37 * timestamps),
            0.03 * np.cos(2.0 * np.pi * 1.13 * timestamps),
            0.04 * np.sin(2.0 * np.pi * 0.91 * timestamps),
        )
    )
    with_gravity = baseline + np.array([1.2, -0.9, 9.7])
    clean_res = preprocess_scg(_input(baseline, timestamps), scg_config)
    grav_res = preprocess_scg(_input(with_gravity, timestamps), scg_config)
    assert clean_res.failure_reason is None
    assert grav_res.failure_reason is None
    np.testing.assert_allclose(grav_res.segments[0].x, clean_res.segments[0].x, atol=1e-12)
    np.testing.assert_allclose(grav_res.segments[0].y, clean_res.segments[0].y, atol=1e-12)
    np.testing.assert_allclose(grav_res.segments[0].z, clean_res.segments[0].z, atol=1e-12)
