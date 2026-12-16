"""PPG heuristic quality assessment tests (synthetic only)."""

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
from cardion_research.ppg.config import PPGConfig, load_ppg_config
from cardion_research.ppg.inputs import PPGInput, PPGMetadata, PPGInterruption
from cardion_research.ppg.preprocessing import preprocess_ppg
from cardion_research.ppg.quality import (
    PPGQualityResult,
    PPGSegmentQuality,
    assess_ppg_quality,
)


def _metadata(nominal_fs: float = 50.0) -> PPGMetadata:
    return PPGMetadata(
        signal_units="counts",
        nominal_sampling_rate_hz=nominal_fs,
        channel="green",
    )


def _uniform(n: int, fs: float = 50.0) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / fs


def _ppg_wave(
    n: int,
    *,
    fs: float = 50.0,
    bpm: float = 72.0,
    t0: float = 0.0,
    seed: int = 1,
    noise: float = 0.005,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n, dtype=np.float64) / fs
    drift = 1.0 + 0.04 * np.sin(2.0 * np.pi * 0.03 * t) + 0.01 * t
    pulses = np.zeros(n, dtype=np.float64)
    period = 60.0 / float(bpm)
    start = 0.5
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


def test_clean_synthetic_ppg_signal_has_good_quality_and_indexed_metrics(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    preprocessed = preprocess_ppg(_make_input(signal, timestamps), ppg_config)
    before = preprocessed.segments[0].signal.copy()

    quality = assess_ppg_quality(preprocessed, ppg_config)

    assert isinstance(quality, PPGQualityResult)
    assert quality.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert quality.config_digest == ppg_config.digest()
    assert quality.quality_category is QualityCategory.GOOD
    assert quality.quality_score is not None
    assert quality.quality_score >= ppg_config.quality.good_min_score
    assert quality.usable_segment_indices == (0,)
    assert quality.reason_code is None
    assert quality.analyzed_duration_s == pytest.approx((n - 1) / 50.0)
    assert quality.analyzed_sample_count == n
    assert len(quality.segment_qualities) == 1
    segment_quality = quality.segment_qualities[0]
    assert isinstance(segment_quality, PPGSegmentQuality)
    assert segment_quality.segment_index == 0
    assert segment_quality.quality_category is QualityCategory.GOOD
    assert segment_quality.rejection_reason is None
    assert segment_quality.quality_score == pytest.approx(quality.quality_score)
    metrics = dict(segment_quality.metrics)
    for key in (
        "artifact_score",
        "noise_score",
        "noise_flatness",
        "noise_flatness_available",
        "clipped_fraction",
        "artifact_fraction_in_base",
        "max_interval_deviation_ratio",
        "clipping_penalty",
        "artifact_penalty",
        "irregularity_penalty",
        "duration_s",
        "n_samples",
    ):
        assert key in metrics
    assert metrics["n_samples"] == n
    assert metrics["artifact_score"] <= 1.0
    assert metrics["noise_score"] >= 0.0
    assert metrics["artifact_fraction_in_base"] == pytest.approx(0.0)

    diagnostics = dict(quality.diagnostics)
    assert diagnostics["stage"] == "quality"
    assert diagnostics["config_digest"] == ppg_config.digest()
    assert diagnostics["processing_mode"] == "causal_live"
    assert diagnostics["n_preprocessed_segments"] == 1
    assert diagnostics["n_skipped_preprocess_spans"] == 0
    assert diagnostics["preprocess_failure_reason"] is None
    assert diagnostics["global_missing_rejection"] is False
    assert diagnostics["global_artifact_rejection"] is False
    assert diagnostics["artifact_rejected_fraction"] == 0.0
    assert diagnostics["noise_flatness_available"] is True
    assert diagnostics["n_usable_segments"] == 1
    assert diagnostics["n_rejected_segments"] == 0
    assert diagnostics["usable_segment_indices"] == [0]
    assert diagnostics["rejected_segment_indices"] == []
    thresholds = diagnostics["quality_thresholds"]
    assert thresholds["min_quality_score"] == ppg_config.quality.min_quality_score
    assert thresholds["fair_min_score"] == ppg_config.quality.fair_min_score
    assert thresholds["good_min_score"] == ppg_config.quality.good_min_score
    assert thresholds["max_clipped_fraction"] == ppg_config.quality.max_clipped_fraction
    assert (
        thresholds["max_artifact_fraction"]
        == ppg_config.quality.max_artifact_fraction
    )
    assert (
        thresholds["noise_flatness_threshold"]
        == ppg_config.quality.noise_flatness_threshold
    )
    assert (
        thresholds["noise_flatness_ceiling"]
        == ppg_config.quality.noise_flatness_ceiling
    )
    assert diagnostics["segment_quality"][0]["segment_index"] == 0
    assert diagnostics["preprocess_diagnostics"]["n_processed_segments"] == 1

    # Preprocessed signal was not modified and diagnostics are read-only.
    np.testing.assert_array_equal(preprocessed.segments[0].signal, before)
    with pytest.raises(TypeError):
        quality.diagnostics["stage"] = "changed"  # type: ignore[index]
    with pytest.raises(TypeError):
        segment_quality.metrics["n_samples"] = 0  # type: ignore[index]


def test_white_noise_is_unusable_with_noise_reason(ppg_config: PPGConfig):
    n = 1000
    noise = np.random.default_rng(123).normal(0.0, 0.2, size=n)
    preprocessed = preprocess_ppg(_make_input(noise, _uniform(n)), ppg_config)
    assert preprocessed.failure_reason is None
    quality = assess_ppg_quality(preprocessed, ppg_config)
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.quality_score is not None
    assert quality.quality_score <= 0.35
    assert quality.usable_segment_indices == ()
    assert quality.reason_code is UnavailableReason.NOISE
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0
    assert quality.segment_qualities[0].rejection_reason is UnavailableReason.NOISE
    assert quality.diagnostics["n_usable_segments"] == 0
    assert quality.diagnostics["n_rejected_segments"] == 1
    assert quality.diagnostics["no_usable_reason"] == "noise"


@pytest.mark.parametrize(
    "case,expected_reason,expected_detail",
    [
        ("empty", UnavailableReason.INSUFFICIENT_DATA, "input contains no samples"),
        ("short", UnavailableReason.INSUFFICIENT_DATA, "min_segment_duration_s"),
        ("flatline", UnavailableReason.FLATLINE, "flatline"),
    ],
)
def test_no_preprocessed_segment_is_unrated_with_copied_failure_reason(
    ppg_config: PPGConfig, case: str, expected_reason: UnavailableReason, expected_detail: str
):
    if case == "empty":
        data = PPGInput(
            timestamps_s=np.empty(0, dtype=np.float64),
            signal=np.empty(0, dtype=np.float64),
            metadata=_metadata(),
        )
    elif case == "short":
        data = _make_input(_ppg_wave(250), _uniform(250))
    else:
        data = _make_input(np.ones(1000), _uniform(1000))
    preprocessed = preprocess_ppg(data, ppg_config)
    assert preprocessed.failure_reason is expected_reason
    quality = assess_ppg_quality(preprocessed, ppg_config)
    assert quality.quality_category is QualityCategory.UNRATED
    assert quality.quality_score is None
    assert quality.usable_segment_indices == ()
    assert quality.segment_qualities == ()
    assert quality.reason_code is expected_reason
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0
    assert quality.diagnostics["no_segment_reason"] == expected_reason.value
    assert quality.diagnostics["preprocess_failure_reason"] == expected_reason.value
    assert expected_detail in (quality.diagnostics["preprocess_failure_detail"] or "")


def test_global_missing_gate_marks_unusable_and_withholds_segments(
    ppg_config: PPGConfig,
):
    n = 1500
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    missing = np.zeros(n, dtype=bool)
    missing[300:500] = True  # 13.3 % of slots and a ~4 s contiguous burst.
    signal[missing] = np.nan
    preprocessed = preprocess_ppg(
        _make_input(signal, timestamps, missing_mask=missing), ppg_config
    )
    assert preprocessed.failure_reason is None
    assert len(preprocessed.segments) == 1

    quality = assess_ppg_quality(preprocessed, ppg_config)
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.quality_score is not None
    assert 0.0 <= quality.quality_score <= 1.0
    assert quality.usable_segment_indices == ()
    assert quality.reason_code is UnavailableReason.MISSING_SAMPLES
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0
    assert quality.diagnostics["global_missing_rejection"] is True
    assert quality.diagnostics["global_artifact_rejection"] is False
    assert quality.diagnostics["n_usable_segments"] == 0
    assert quality.diagnostics["n_rejected_segments"] == 1
    # The per-segment score itself can still look good while being withheld.
    assert len(quality.segment_qualities) == 1
    assert quality.diagnostics["rejected_segment_indices"] == [0]
    assert quality.diagnostics["no_usable_reason"] == "missing_samples"


def test_global_artifact_gate_withholds_all_segments(ppg_config: PPGConfig):
    fs = 50.0
    n = 3000  # 60 s
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n, noise=0.003)
    for start, stop in ((5.0, 12.0), (25.0, 32.0), (45.0, 52.0)):
        burst = (timestamps >= start) & (timestamps <= stop)
        signal[burst] += 6.0 * np.sin(2.0 * np.pi * 1.7 * timestamps[burst]) + 3.0 * np.cos(
            2.0 * np.pi * 3.1 * timestamps[burst]
        )
    preprocessed = preprocess_ppg(_make_input(signal, timestamps), ppg_config)
    assert preprocessed.failure_reason is None
    assert len(preprocessed.segments) >= 1
    fraction = preprocessed.diagnostics["artifact_rejected_fraction"]
    assert fraction > ppg_config.quality.max_artifact_fraction

    quality = assess_ppg_quality(preprocessed, ppg_config)
    assert quality.quality_category is QualityCategory.UNUSABLE
    assert quality.quality_score is not None
    assert quality.usable_segment_indices == ()
    assert quality.reason_code is UnavailableReason.MOTION_ARTIFACT
    assert quality.analyzed_duration_s == 0.0
    assert quality.analyzed_sample_count == 0
    assert quality.diagnostics["global_artifact_rejection"] is True
    assert quality.diagnostics["global_missing_rejection"] is False
    assert quality.diagnostics["artifact_rejected_fraction"] == pytest.approx(fraction)
    assert quality.diagnostics["no_usable_reason"] == "motion_artifact"


def test_partial_artifact_lowers_score_without_global_rejection(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n = 3000
    timestamps = _uniform(n, fs)
    clean_pre = preprocess_ppg(_make_input(_ppg_wave(n, noise=0.003), timestamps), ppg_config)
    clean_quality = assess_ppg_quality(clean_pre, ppg_config)

    signal = _ppg_wave(n, seed=10, noise=0.003)
    burst = (timestamps >= 15.0) & (timestamps <= 15.8)
    signal[burst] += 1.8 * np.sin(2.0 * np.pi * 1.7 * timestamps[burst])
    preprocessed = preprocess_ppg(_make_input(signal, timestamps), ppg_config)
    assert preprocessed.failure_reason is None
    assert preprocessed.diagnostics["artifact_rejected_fraction"] > 0.0
    assert preprocessed.diagnostics["artifact_rejected_fraction"] <= ppg_config.quality.max_artifact_fraction
    quality = assess_ppg_quality(preprocessed, ppg_config)
    assert quality.reason_code is None
    assert quality.quality_score is not None
    assert clean_quality.quality_score is not None
    assert quality.quality_score < clean_quality.quality_score
    penalties = [
        item.metrics["artifact_penalty"] for item in quality.segment_qualities
    ]
    assert max(penalties) > 0.0
    assert any(
        item.metrics["artifact_fraction_in_base"] > 0.0
        for item in quality.segment_qualities
    )


def test_processing_mode_is_separated_and_mismatches_are_rejected(
    ppg_config_path: Path,
):
    ppg_config = load_ppg_config(ppg_config_path)
    offline_config = load_ppg_config(
        ppg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    n = 1000
    data = _make_input(_ppg_wave(n), _uniform(n))
    causal_pre = preprocess_ppg(data, ppg_config)
    offline_pre = preprocess_ppg(data, offline_config)

    causal_quality = assess_ppg_quality(causal_pre, ppg_config)
    offline_quality = assess_ppg_quality(offline_pre, offline_config)
    assert causal_quality.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline_quality.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal_quality.config_digest == ppg_config.digest()
    assert offline_quality.config_digest == offline_config.digest()
    assert causal_quality.config_digest != offline_quality.config_digest
    assert causal_quality.diagnostics["processing_mode"] == "causal_live"
    assert offline_quality.diagnostics["processing_mode"] == "offline_zero_phase"
    assert offline_pre.segments[0].filter_mode == "zero_phase"

    with pytest.raises(ValueError, match="processing modes differ"):
        assess_ppg_quality(causal_pre, offline_config)
    with pytest.raises(ValueError, match="processing modes differ"):
        assess_ppg_quality(offline_pre, ppg_config)


def test_quality_rejects_wrong_types_and_invalid_preprocessing_diagnostics(
    ppg_config: PPGConfig,
):
    data = _make_input(_ppg_wave(1000), _uniform(1000))
    preprocessed = preprocess_ppg(data, ppg_config)
    with pytest.raises(TypeError, match="PPGPreprocessResult"):
        assess_ppg_quality(object(), ppg_config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PPGConfig"):
        assess_ppg_quality(preprocessed, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nominal sampling rate"):
        assess_ppg_quality(
            replace(preprocessed, diagnostics={"unexpected": True}), ppg_config
        )


def test_quality_result_and_segment_quality_invariants():
    with pytest.raises(ValueError, match="quality_score"):
        PPGSegmentQuality(
            segment_index=0,
            quality_score=1.2,
            quality_category=QualityCategory.GOOD,
            rejection_reason=None,
        )
    with pytest.raises(ValueError, match="cannot be unrated"):
        PPGSegmentQuality(
            segment_index=0,
            quality_score=0.8,
            quality_category=QualityCategory.UNRATED,
            rejection_reason=None,
        )
    with pytest.raises(ValueError, match="rejection_reason"):
        PPGSegmentQuality(
            segment_index=0,
            quality_score=0.2,
            quality_category=QualityCategory.UNUSABLE,
            rejection_reason=None,
        )
    with pytest.raises(ValueError, match="must not have a rejection_reason"):
        PPGSegmentQuality(
            segment_index=0,
            quality_score=0.8,
            quality_category=QualityCategory.GOOD,
            rejection_reason=UnavailableReason.NOISE,
        )
    segment = PPGSegmentQuality(
        segment_index=0,
        quality_score=0.8,
        quality_category=QualityCategory.GOOD,
        rejection_reason=None,
        metrics={"a": 1},
    )
    with pytest.raises(TypeError):
        segment.metrics["a"] = 2  # type: ignore[index]
    with pytest.raises(ValueError, match="unrated"):
        PPGQualityResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="abc",
            quality_category=QualityCategory.GOOD,
            quality_score=0.0,
            usable_segment_indices=(),
            segment_qualities=(),
            reason_code=UnavailableReason.INSUFFICIENT_DATA,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
        )
    with pytest.raises(ValueError, match="usable_segment_indices"):
        PPGQualityResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="abc",
            quality_category=QualityCategory.GOOD,
            quality_score=0.8,
            usable_segment_indices=(1, 0),
            segment_qualities=(segment,),
            reason_code=None,
            analyzed_duration_s=1.0,
            analyzed_sample_count=1,
        )
