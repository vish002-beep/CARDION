"""SCG quality-assessment tests using synthetic inputs only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.engine_contracts import (
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.inputs import SCGInput, SCGMetadata, SensorInterruption
from cardion_research.scg.preprocessing import preprocess_scg
from cardion_research.scg.quality import (
    SCGQualityResult,
    SCGSegmentQuality,
    assess_scg_quality,
)


def _metadata(nominal_fs: float = 100.0) -> SCGMetadata:
    return SCGMetadata(
        acceleration_units="m/s^2",
        nominal_sampling_rate_hz=nominal_fs,
        sensor_name="synthetic",
        platform="test",
    )


def _tone_axes(n: int, fs: float = 100.0, seed: int = 0) -> np.ndarray:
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


def _uniform(n: int, fs: float = 100.0) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / fs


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


def test_clean_synthetic_signal_scores_usable_with_explicit_diagnostics(
    scg_config: SCGConfig,
):
    data = _input(_tone_axes(1500), _uniform(1500))
    preprocessed = preprocess_scg(data, scg_config)
    quality = assess_scg_quality(preprocessed, scg_config)

    assert quality.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert quality.config_digest == scg_config.digest()
    assert quality.reason_code is None
    assert quality.quality_score is not None
    assert 0.0 <= quality.quality_score <= 1.0
    assert quality.quality_category in {
        QualityCategory.GOOD,
        QualityCategory.FAIR,
        QualityCategory.POOR,
    }
    assert quality.usable_segment_indices == (0,)
    assert len(quality.segment_qualities) == 1
    segment_quality = quality.segment_qualities[0]
    assert segment_quality.segment_index == 0
    assert segment_quality.rejection_reason is None
    assert segment_quality.metrics["noise_flatness_available"] is True
    assert quality.analyzed_duration_s == pytest.approx(preprocessed.segments[0].duration_s)
    assert quality.analyzed_sample_count == preprocessed.segments[0].stop_sample
    assert quality.diagnostics["global_missing_rejection"] is False
    assert quality.diagnostics["global_motion_rejection"] is False
    assert quality.diagnostics["quality_thresholds"]["min_quality_score"] == 0.35
    assert len(quality.diagnostics["segment_quality"]) == 1


def test_noisy_signal_is_unusable_with_noise_reason(scg_config: SCGConfig):
    rng = np.random.default_rng(123)
    n = 2000
    xyz = rng.normal(0.0, 0.25, size=(n, 3))
    preprocessed = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    quality = assess_scg_quality(preprocessed, scg_config)

    assert quality.usable_segment_indices == ()
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.quality_score is not None
    assert quality.quality_score < scg_config.quality.min_quality_score
    assert quality.reason_code is UnavailableReason.NOISE
    assert quality.segment_qualities[0].rejection_reason is UnavailableReason.NOISE
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0


@pytest.mark.parametrize(
    "xyz_builder,expected_reason",
    [
        (lambda n: np.empty((0, 3)), UnavailableReason.INSUFFICIENT_DATA),
        (
            lambda n: np.column_stack(
                (np.zeros(n), np.zeros(n), np.zeros(n))
            ),
            UnavailableReason.FLATLINE,
        ),
        (
            lambda n: np.zeros((n, 3)),
            UnavailableReason.FLATLINE,
        ),
    ],
)
def test_no_preprocessed_segments_produce_unrated_unavailable_quality(
    scg_config: SCGConfig,
    xyz_builder,
    expected_reason: UnavailableReason,
):
    n = 1500
    xyz = xyz_builder(n)
    if xyz.shape[0] == 0:
        data = SCGInput(
            timestamps_s=np.empty(0),
            x=np.empty(0),
            y=np.empty(0),
            z=np.empty(0),
            metadata=_metadata(),
        )
    else:
        data = _input(xyz, _uniform(n))
    preprocessed = preprocess_scg(data, scg_config)
    assert preprocessed.segments == ()
    quality = assess_scg_quality(preprocessed, scg_config)
    assert quality.quality_category is QualityCategory.UNRATED
    assert quality.quality_score is None
    assert quality.segment_qualities == ()
    assert quality.usable_segment_indices == ()
    assert quality.reason_code is expected_reason
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0
    assert quality.diagnostics["preprocess_failure_reason"] == expected_reason.value


def test_global_missing_limit_rejects_all_segments(scg_config: SCGConfig):
    n = 3000
    xyz = _tone_axes(n)
    missing = np.zeros(n, dtype=bool)
    missing[1200:1600] = True
    xyz[missing, :] = np.nan
    preprocessed = preprocess_scg(
        _input(xyz, _uniform(n), missing_mask=missing), scg_config
    )
    assert len(preprocessed.segments) == 2
    quality = assess_scg_quality(preprocessed, scg_config)

    assert quality.diagnostics["global_missing_rejection"] is True
    assert quality.reason_code is UnavailableReason.MISSING_SAMPLES
    assert quality.usable_segment_indices == ()
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.quality_score is not None
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0


def test_global_motion_limit_rejects_all_segments(scg_config: SCGConfig):
    n = 4000
    fs = 100.0
    t = np.arange(n, dtype=np.float64) / fs
    xyz = 0.15 * _tone_axes(n, seed=4)
    burst = (t >= 10.0) & (t <= 22.0)
    xyz[burst, :] += 5.0 * np.column_stack(
        (
            np.sin(2.0 * np.pi * 3.0 * t[burst]),
            np.cos(2.0 * np.pi * 3.0 * t[burst]),
            np.sin(2.0 * np.pi * 2.0 * t[burst]),
        )
    )
    preprocessed = preprocess_scg(_input(xyz, _uniform(n)), scg_config)
    assert preprocessed.segments
    assert preprocessed.diagnostics["motion_rejected_fraction"] > (
        scg_config.quality.max_motion_fraction
    )
    quality = assess_scg_quality(preprocessed, scg_config)
    assert quality.diagnostics["global_motion_rejection"] is True
    assert quality.reason_code is UnavailableReason.MOTION_ARTIFACT
    assert quality.usable_segment_indices == ()
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.analyzed_duration_s == 0.0


def test_partial_flatline_axis_lowers_score_but_remains_reported(
    scg_config: SCGConfig,
):
    clean_xyz = _tone_axes(1500)
    flat_xyz = clean_xyz.copy()
    flat_xyz[:, 1] = 0.0
    clean_quality = assess_scg_quality(
        preprocess_scg(_input(clean_xyz, _uniform(1500)), scg_config),
        scg_config,
    )
    flat_quality = assess_scg_quality(
        preprocess_scg(_input(flat_xyz, _uniform(1500)), scg_config),
        scg_config,
    )
    assert flat_quality.segment_qualities[0].metrics["flatline_axes"] == ["y"]
    assert flat_quality.segment_qualities[0].metrics["flatline_penalty"] > 0.0
    assert flat_quality.quality_score is not None
    assert flat_quality.quality_score < clean_quality.quality_score
    assert flat_quality.usable_segment_indices == (0,)


def test_offline_zero_phase_quality_is_explicit_and_mode_mismatch_rejected(
    scg_config: SCGConfig,
):
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    offline = load_scg_config(path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE)
    data = _input(_tone_axes(1500), _uniform(1500))
    causal_pre = preprocess_scg(data, scg_config)
    offline_pre = preprocess_scg(data, offline)
    offline_quality = assess_scg_quality(offline_pre, offline)
    assert offline_quality.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert offline_quality.config_digest == offline.digest()
    assert offline_quality.diagnostics["processing_mode"] == "offline_zero_phase"
    with pytest.raises(ValueError, match="processing modes differ"):
        assess_scg_quality(causal_pre, offline)


def test_quality_result_and_segment_invariants_reject_inconsistent_states():
    seg = SCGSegmentQuality(
        segment_index=0,
        quality_score=0.8,
        quality_category=QualityCategory.GOOD,
        rejection_reason=None,
        metrics={"noise_flatness": 0.2},
    )
    with pytest.raises(ValueError, match="rejection_reason"):
        SCGSegmentQuality(
            segment_index=0,
            quality_score=0.1,
            quality_category=QualityCategory.UNUSABLE,
            rejection_reason=None,
        )
    with pytest.raises(ValueError, match="non-unusable"):
        SCGSegmentQuality(
            segment_index=0,
            quality_score=0.8,
            quality_category=QualityCategory.GOOD,
            rejection_reason=UnavailableReason.NOISE,
        )
    with pytest.raises(ValueError, match="quality must be unrated"):
        SCGQualityResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            quality_category=QualityCategory.GOOD,
            quality_score=None,
            usable_segment_indices=(),
            segment_qualities=(),
            reason_code=UnavailableReason.INSUFFICIENT_DATA,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
        )
    with pytest.raises(ValueError, match="reason_code must be None"):
        SCGQualityResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            quality_category=QualityCategory.GOOD,
            quality_score=0.8,
            usable_segment_indices=(0,),
            segment_qualities=(seg,),
            reason_code=UnavailableReason.NOISE,
            analyzed_duration_s=15.0,
            analyzed_sample_count=1500,
        )
    result = SCGQualityResult(
        processing_mode=ProcessingMode.CAUSAL_LIVE,
        config_digest="digest",
        quality_category=QualityCategory.GOOD,
        quality_score=0.8,
        usable_segment_indices=(0,),
        segment_qualities=(seg,),
        reason_code=None,
        analyzed_duration_s=15.0,
        analyzed_sample_count=1500,
    )
    assert result.segment_qualities == (seg,)
    with pytest.raises(TypeError):
        result.diagnostics["x"] = 1  # type: ignore[index]
