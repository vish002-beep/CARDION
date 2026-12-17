"""Integration tests for the SCG effective sampling-rate contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardion_research.dsp.filters import apply_sos, design_bandpass_sos
from cardion_research.engine_contracts import (
    EstimateStatus,
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.engine import SCGEngine
from cardion_research.scg.inputs import (
    SCGInput,
    SCGInputError,
    SCGMetadata,
    SensorInterruption,
)
from cardion_research.scg.preprocessing import preprocess_scg
from cardion_research.scg.quality import assess_scg_quality
from cardion_research.scg.estimation import estimate_scg


HW_FS = 124.65270337182785


def _axes(n: int, fs: float = 100.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    base = (
        0.25 * np.sin(2.0 * np.pi * 1.2 * t)
        + 0.15 * np.sin(2.0 * np.pi * 5.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 13.0 * t)
    )
    return np.column_stack(
        (
            base + rng.normal(0.0, 0.02, n),
            0.7 * base + rng.normal(0.0, 0.02, n),
            0.4 * base + rng.normal(0.0, 0.02, n),
        )
    )


def _pulse_axes(n: int, fs: float, bpm: float = 72.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    x = 0.04 * (np.sin(2.0 * np.pi * 1.2 * t) + 0.5 * np.sin(2.0 * np.pi * 2.4 * t))
    for pulse_time in np.arange(0.5, t[-1] - 0.2, 60.0 / bpm):
        x += 0.5 * np.exp(-0.5 * ((t - pulse_time) / 0.045) ** 2)
    xyz = np.column_stack((x, 0.5 * x, 0.2 * x))
    return xyz + rng.normal(0.0, 0.002, size=xyz.shape)


def _input(
    xyz: np.ndarray,
    timestamps: np.ndarray,
    *,
    nominal_fs: float = 50.0,
    effective_fs: float | None = None,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[SensorInterruption, ...] = (),
) -> SCGInput:
    return SCGInput(
        timestamps_s=timestamps,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        metadata=SCGMetadata(
            acceleration_units="m/s^2",
            nominal_sampling_rate_hz=nominal_fs,
            sensor_name="synthetic",
            platform="test",
            effective_sampling_rate_hz=effective_fs,
        ),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


@pytest.fixture
def scg_config() -> SCGConfig:
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    return load_scg_config(path)


def test_stable_hardware_rate_125hz_passes_with_declared_nominal_50hz(scg_config: SCGConfig):
    n = 2000
    timestamps = np.arange(n, dtype=np.float64) / HW_FS
    xyz = _axes(n, fs=HW_FS, seed=3)
    data = _input(xyz, timestamps, nominal_fs=50.0)
    before = timestamps.copy()

    result = preprocess_scg(data, scg_config)

    assert result.failure_reason is None
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert (segment.start_sample, segment.stop_sample) == (0, n)
    np.testing.assert_array_equal(segment.timestamps_s, before)
    np.testing.assert_array_equal(data.timestamps_s, before)
    assert segment.duration_s == pytest.approx((n - 1) / HW_FS)
    assert result.diagnostics["nominal_sampling_rate_hz"] == 50.0
    assert result.diagnostics["effective_sampling_rate_hz"] == pytest.approx(HW_FS, rel=1e-9)
    assert result.diagnostics["sampling_rate_validation_status"] == "valid"
    assert result.diagnostics["sampling_rate_stability_status"] == "stable"
    assert result.diagnostics["n_irregular_interval_boundaries"] == 0
    assert result.diagnostics["n_gap_boundaries"] == 0
    sos = design_bandpass_sos(HW_FS, 0.5, 30.0, 4)
    np.testing.assert_allclose(segment.x, apply_sos(xyz[:, 0] - xyz[0, 0], sos, zero_phase=False)[0], atol=1e-9)


def test_stable_50hz_with_default_30hz_cutoff_is_still_unsupported(scg_config: SCGConfig):
    n = 1500
    timestamps = np.arange(n, dtype=np.float64) / 50.0
    result = preprocess_scg(_input(_axes(n, fs=50.0), timestamps), scg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.UNSUPPORTED_CONFIGURATION
    assert result.failure_detail is not None
    assert result.failure_detail.startswith("filter_design:")
    assert result.diagnostics["effective_sampling_rate_hz"] == pytest.approx(50.0, rel=1e-9)
    assert result.diagnostics["sampling_rate_validation_status"] == "valid"


def test_metadata_effective_rate_mismatch_is_rejected(scg_config: SCGConfig):
    n = 1500
    timestamps = np.arange(n, dtype=np.float64) / HW_FS
    mismatch = _input(
        _axes(n, fs=HW_FS),
        timestamps,
        nominal_fs=50.0,
        effective_fs=60.0,
    )
    result = preprocess_scg(mismatch, scg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.INVALID_INPUT
    assert result.failure_detail is not None
    assert "effective_sampling_rate_mismatch" in result.failure_detail

    matching = _input(
        _axes(n, fs=HW_FS),
        timestamps,
        nominal_fs=50.0,
        effective_fs=HW_FS,
    )
    accepted = preprocess_scg(matching, scg_config)
    assert accepted.failure_reason is None
    assert len(accepted.segments) == 1


def test_metadata_effective_rate_rejects_invalid_values():
    for value in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(SCGInputError) as info:
            _metadata = SCGMetadata(
                acceleration_units="m/s^2",
                nominal_sampling_rate_hz=50.0,
                effective_sampling_rate_hz=value,  # type: ignore[arg-type]
            )
        assert info.value.code == "invalid_metadata"


def test_sustained_rate_change_is_rejected_explicitly_and_does_not_process(scg_config: SCGConfig):
    intervals = np.concatenate((np.full(800, 0.008), np.full(800, 0.010)))
    timestamps = np.concatenate(([0.0], np.cumsum(intervals))) * 20.0 + 1.0
    # Scale to a realistic timestamp origin without changing intervals.
    xyz = _axes(intervals.size + 1, fs=100.0)
    data = _input(xyz, timestamps)
    result = preprocess_scg(data, scg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.IRREGULAR_SAMPLING
    assert result.failure_detail is not None
    assert "significant sampling-rate change" in result.failure_detail
    assert result.diagnostics["sampling_rate_validation_status"] == "unstable"
    assert result.diagnostics["sampling_rate_stability_status"] == "rate_change"
    assert result.diagnostics["sampling_rate_estimator"]["rate_change_detected"] is True


def test_high_dispersion_is_explicit_and_segmentation_still_rejects_intervals(scg_config: SCGConfig):
    n = 200
    dt = np.tile(np.array([0.002, 0.018]), (n - 1) // 2 + 1)[: n - 1]
    timestamps = np.concatenate(([0.0], np.cumsum(dt)))
    result = preprocess_scg(_input(_axes(n, fs=100.0), timestamps, nominal_fs=100.0), scg_config)
    assert result.segments == ()
    assert result.failure_reason is UnavailableReason.IRREGULAR_SAMPLING
    assert result.diagnostics["sampling_rate_validation_status"] == "unstable"
    assert result.diagnostics["sampling_rate_stability_status"] == "high_dispersion"
    assert result.diagnostics["n_irregular_interval_boundaries"] == n - 1


def test_gap_splits_segments_at_effective_rate_without_interpolation(scg_config: SCGConfig):
    n1 = 1500
    n2 = 1500
    t1 = np.arange(n1, dtype=np.float64) / HW_FS
    t2 = 15.0 + np.arange(n2, dtype=np.float64) / HW_FS
    timestamps = np.concatenate((t1, t2))
    xyz = np.vstack((_axes(n1, fs=HW_FS, seed=4), _axes(n2, fs=HW_FS, seed=5)))
    data = _input(xyz, timestamps, nominal_fs=50.0)
    result = preprocess_scg(data, scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 2
    first, second = result.segments
    np.testing.assert_array_equal(first.timestamps_s, t1)
    np.testing.assert_array_equal(second.timestamps_s, t2)
    assert result.diagnostics["n_gap_boundaries"] == 1
    assert result.diagnostics["n_irregular_interval_boundaries"] == 0
    # No fabricated sample exists at the gap.
    assert not np.any((timestamps > t1[-1]) & (timestamps < t2[0]))


def test_pause_interruption_splits_at_effective_rate_without_crossing(scg_config: SCGConfig):
    n = 4000
    timestamps = np.arange(n, dtype=np.float64) / HW_FS
    interruption = SensorInterruption(12.0, 14.0, "pause")
    data = _input(
        _axes(n, fs=HW_FS, seed=6),
        timestamps,
        nominal_fs=50.0,
        interruptions=(interruption,),
    )
    result = preprocess_scg(data, scg_config)
    assert result.failure_reason is None
    assert len(result.segments) == 2
    first, second = result.segments
    assert first.timestamps_s[-1] < 12.0
    assert second.timestamps_s[0] > 14.0
    assert result.diagnostics["n_interruption_samples"] > 0
    np.testing.assert_array_equal(result.segments[0].timestamps_s, timestamps[: len(first.timestamps_s)])


def test_high_rate_engine_reaches_quality_and_estimation_and_matches_effective_rate(scg_config: SCGConfig):
    n = 1500
    timestamps = np.arange(n, dtype=np.float64) / HW_FS
    xyz = _pulse_axes(n, HW_FS, seed=7)
    data = _input(xyz, timestamps, nominal_fs=50.0)
    result = SCGEngine(scg_config).process(data)

    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.reason_code is None
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    assert result.quality_category is QualityCategory.GOOD
    diagnostics = result.diagnostics
    assert diagnostics["preprocessing"]["failure_reason"] is None
    assert len(diagnostics["preprocessing"]["segments"]) == 1
    prep = diagnostics["preprocessing"]["diagnostics"]
    assert prep["nominal_sampling_rate_hz"] == 50.0
    assert prep["effective_sampling_rate_hz"] == pytest.approx(HW_FS, rel=1e-9)
    assert prep["n_irregular_interval_boundaries"] == 0
    assert diagnostics["quality"]["effective_sampling_rate_hz"] == pytest.approx(HW_FS, rel=1e-9)
    assert diagnostics["estimation"]["effective_sampling_rate_hz"] == pytest.approx(HW_FS, rel=1e-9)
    assert diagnostics["input"]["effective_sampling_rate_hz"] is None


def test_engine_rejects_50hz_with_30hz_filter_as_unsupported(scg_config: SCGConfig):
    n = 1200
    timestamps = np.arange(n, dtype=np.float64) / 50.0
    data = _input(_axes(n, fs=50.0), timestamps, nominal_fs=50.0)
    result = SCGEngine(scg_config).process(data)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.UNSUPPORTED_CONFIGURATION
    assert result.quality_category is QualityCategory.UNRATED
    prep = result.diagnostics["preprocessing"]
    assert prep["failure_reason"] == "unsupported_configuration"
    assert prep["failure_detail"].startswith("filter_design:")


def test_quality_and_estimation_require_effective_rate_when_segments_exist(scg_config: SCGConfig):
    n = 1200
    timestamps = np.arange(n, dtype=np.float64) / 100.0
    preprocessed = preprocess_scg(_input(_axes(n, fs=100.0), timestamps, nominal_fs=100.0), scg_config)
    bad_diag = dict(preprocessed.diagnostics)
    bad_diag["effective_sampling_rate_hz"] = None
    from dataclasses import replace

    bad = replace(preprocessed, diagnostics=bad_diag)
    with pytest.raises(ValueError, match="effective sampling rate"):
        assess_scg_quality(bad, scg_config)
    quality = assess_scg_quality(preprocessed, scg_config)
    with pytest.raises(ValueError, match="effective sampling rate"):
        estimate_scg(bad, quality, scg_config)
