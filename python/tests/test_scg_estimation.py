"""SCG experimental estimation tests using synthetic inputs only.

These tests verify software behaviour, timestamp/gap safety, and explicit
unavailable states. They do not establish heartbeat-detection accuracy or any
clinical measurement.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.engine_contracts import (
    EstimateStatus,
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.estimation import (
    SCGEstimationResult,
    estimate_scg,
)
from cardion_research.scg.inputs import SCGInput, SCGMetadata
from cardion_research.scg.preprocessing import preprocess_scg
from cardion_research.scg.quality import assess_scg_quality


def _metadata(nominal_fs: float = 100.0) -> SCGMetadata:
    return SCGMetadata(
        acceleration_units="m/s^2",
        nominal_sampling_rate_hz=nominal_fs,
        sensor_name="synthetic",
        platform="test",
    )


def _uniform(n: int, fs: float = 100.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _pulse_segment(
    n: int,
    pulse_times_s: np.ndarray,
    *,
    fs: float = 100.0,
    seed: int = 1,
    t0: float = 0.0,
) -> np.ndarray:
    """Synthetic three-axis pulse train with a low amplitude background."""
    rng = np.random.default_rng(seed)
    t_local = np.arange(n, dtype=np.float64) / fs
    t_abs = t0 + t_local
    background = 0.04 * (
        np.sin(2.0 * np.pi * 1.2 * t_abs)
        + 0.5 * np.sin(2.0 * np.pi * 2.4 * t_abs)
    )
    x = background.copy()
    for pulse_time in pulse_times_s:
        pulse = np.exp(-0.5 * ((t_abs - pulse_time) / 0.045) ** 2)
        x += 0.5 * pulse
    xyz = np.column_stack((x, 0.5 * x, 0.2 * x))
    xyz += rng.normal(0.0, 0.002, size=xyz.shape)
    return xyz


def _regular_pulses(start_s: float, end_s: float, bpm: float = 72.0) -> np.ndarray:
    period = 60.0 / bpm
    return np.arange(start_s, end_s, period, dtype=np.float64)


def _input(xyz: np.ndarray, timestamps: np.ndarray, nominal_fs: float = 100.0) -> SCGInput:
    return SCGInput(
        timestamps_s=timestamps,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        metadata=_metadata(nominal_fs),
    )


@pytest.fixture
def scg_config() -> SCGConfig:
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    return load_scg_config(path)


def _prepare(data: SCGInput, config: SCGConfig):
    preprocessed = preprocess_scg(data, config)
    quality = assess_scg_quality(preprocessed, config)
    return preprocessed, quality


def test_clean_regular_pulse_train_gives_explicit_experimental_estimate(
    scg_config: SCGConfig,
):
    n = 2000
    fs = 100.0
    timestamps = _uniform(n, fs)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    xyz = _pulse_segment(n, pulses, fs=fs, seed=1)
    preprocessed, quality = _prepare(_input(xyz, timestamps), scg_config)
    result = estimate_scg(preprocessed, quality, scg_config)

    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.experimental_only is True
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.reason_code is None
    assert result.heart_rate_bpm is not None
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert result.quality_category is QualityCategory.GOOD
    assert result.quality_score is not None
    assert result.quality_score >= scg_config.quality.good_min_score
    assert result.measurement_timestamp_s is not None
    assert result.analyzed_duration_s == pytest.approx(preprocessed.segments[0].duration_s)
    assert result.analyzed_sample_count == n
    diagnostics = result.diagnostics
    assert diagnostics["stage"] == "estimation"
    assert diagnostics["n_usable_segments"] == 1
    assert diagnostics["n_segments_detected"] == 1
    assert diagnostics["n_cross_gap_intervals"] == 0
    assert diagnostics["n_candidates_total"] >= 4
    assert diagnostics["n_intervals_total"] == diagnostics["n_candidates_total"] - 1
    assert diagnostics["n_intervals_too_short"] == 0
    assert diagnostics["n_intervals_too_long"] == 0
    assert diagnostics["interval_cv"] <= scg_config.estimation.max_interval_cv
    assert diagnostics["stale_evaluated"] is False
    assert diagnostics["stale"] is False
    segment_info = diagnostics["segment_candidates"][0]
    assert segment_info["detection_signal"] == "principal_component"
    assert segment_info["segment_index"] == 0
    assert 0.0 <= segment_info["explained_variance_ratio"] <= 1.0
    assert result.measurement_timestamp_s == max(segment_info["candidate_times_s"])


def test_offline_zero_phase_estimation_is_explicit_and_distinct(
    scg_config: SCGConfig,
):
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    offline = load_scg_config(path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE)
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    data = _input(_pulse_segment(n, pulses), timestamps)
    pre_causal, q_causal = _prepare(data, scg_config)
    pre_offline, q_offline = _prepare(data, offline)
    causal = estimate_scg(pre_causal, q_causal, scg_config)
    offline_result = estimate_scg(pre_offline, q_offline, offline)

    assert offline_result.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert offline_result.config_digest == offline.digest()
    assert causal.config_digest == scg_config.digest()
    assert offline_result.diagnostics["processing_mode"] == "offline_zero_phase"
    assert offline_result.experimental_only is True
    assert offline_result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert offline_result.reason_code is None
    assert offline_result.heart_rate_bpm is not None
    assert offline_result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)


def test_intervals_never_cross_a_timestamp_gap(scg_config: SCGConfig):
    fs = 100.0
    n_segment = 1400
    period = 60.0 / 72.0
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    pulses1 = 0.5 + np.arange(0, t1[-1] - 0.2, period)
    pulses2 = 20.5 + np.arange(0, t2[-1] - t2[0] - 0.2, period)
    xyz1 = _pulse_segment(n_segment, pulses1, fs=fs, seed=2, t0=0.0)
    xyz2 = _pulse_segment(n_segment, pulses2, fs=fs, seed=3, t0=20.0)
    timestamps = np.concatenate((t1, t2))
    xyz = np.vstack((xyz1, xyz2))
    preprocessed, quality = _prepare(_input(xyz, timestamps), scg_config)

    assert len(preprocessed.segments) == 2
    assert quality.usable_segment_indices == (0, 1)
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    diagnostics = result.diagnostics
    assert diagnostics["n_usable_segments"] == 2
    assert diagnostics["n_segments_detected"] == 2
    assert diagnostics["n_cross_gap_intervals"] == 0
    # Two candidate-bearing segments produce (n1 - 1) + (n2 - 1) intervals.
    assert diagnostics["n_intervals_total"] == diagnostics["n_candidates_total"] - 2
    assert all(
        segment["n_candidates"] >= 2 for segment in diagnostics["segment_candidates"]
    )


def test_insufficient_interval_count_is_explicitly_unavailable(
    scg_config: SCGConfig,
):
    config = replace(
        scg_config,
        estimation=replace(scg_config.estimation, min_interval_count=100),
    )
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses), timestamps), config
    )
    result = estimate_scg(preprocessed, quality, config)

    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert result.diagnostics["n_intervals_total"] < 100
    assert "insufficient candidate intervals" in result.diagnostics["unavailable_detail"]


def test_inconsistent_false_or_missed_candidate_pattern_is_unavailable(
    scg_config: SCGConfig,
):
    n = 2200
    fs = 100.0
    timestamps = _uniform(n, fs)
    pulse_list = [0.5]
    while pulse_list[-1] < timestamps[-1] - 1.0:
        pulse_list.append(pulse_list[-1] + 0.55)  # short / false-candidate-like
        pulse_list.append(pulse_list[-1] + 1.25)  # long / missed-candidate-like
    pulses = np.asarray(pulse_list, dtype=np.float64)
    pulses = pulses[pulses <= timestamps[-1] - 0.2]
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses, seed=5), timestamps), scg_config
    )
    result = estimate_scg(preprocessed, quality, scg_config)

    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert result.quality_category is QualityCategory.GOOD
    assert result.diagnostics["interval_cv"] > scg_config.estimation.max_interval_cv
    assert "interval CV" in result.diagnostics["unavailable_detail"]


def test_candidate_intervals_outside_configured_bpm_bounds_are_unavailable(
    scg_config: SCGConfig,
):
    config = replace(
        scg_config,
        estimation=replace(scg_config.estimation, min_bpm=150.0, max_bpm=200.0),
    )
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses), timestamps), config
    )
    result = estimate_scg(preprocessed, quality, config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert result.diagnostics["n_intervals_too_long"] > 0
    assert "outside configured BPM bounds" in result.diagnostics["unavailable_detail"]


def test_stale_estimate_is_explicitly_unavailable_when_now_s_supplied(
    scg_config: SCGConfig,
):
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses), timestamps), scg_config
    )
    fresh = estimate_scg(preprocessed, quality, scg_config)
    assert fresh.measurement_timestamp_s is not None
    assert fresh.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE

    not_stale = estimate_scg(
        preprocessed,
        quality,
        scg_config,
        now_s=fresh.measurement_timestamp_s + scg_config.estimation.stale_after_s - 0.1,
    )
    assert not_stale.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert not_stale.diagnostics["stale_evaluated"] is True
    assert not_stale.diagnostics["stale"] is False
    assert not_stale.diagnostics["stale_age_s"] < scg_config.estimation.stale_after_s

    stale = estimate_scg(
        preprocessed,
        quality,
        scg_config,
        now_s=fresh.measurement_timestamp_s + scg_config.estimation.stale_after_s + 0.1,
    )
    assert stale.estimate_status is EstimateStatus.UNAVAILABLE
    assert stale.heart_rate_bpm is None
    assert stale.reason_code is UnavailableReason.ESTIMATE_STALE
    assert stale.measurement_timestamp_s == fresh.measurement_timestamp_s
    assert stale.diagnostics["stale_evaluated"] is True
    assert stale.diagnostics["stale"] is True
    assert stale.diagnostics["stale_age_s"] > scg_config.estimation.stale_after_s
    assert "stale_after_s" in stale.diagnostics["unavailable_detail"]


def test_quality_rejection_reason_is_preserved_without_estimate(scg_config: SCGConfig):
    rng = np.random.default_rng(7)
    n = 2000
    timestamps = _uniform(n)
    xyz = rng.normal(0.0, 0.25, size=(n, 3))
    preprocessed, quality = _prepare(_input(xyz, timestamps), scg_config)
    assert quality.reason_code is UnavailableReason.NOISE
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NOISE
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.quality_score == quality.quality_score
    assert result.analyzed_duration_s == 0.0
    assert result.analyzed_sample_count == 0
    assert result.diagnostics["n_usable_segments"] == 0
    assert result.diagnostics["unavailable_detail"] == "no quality-usable segments"


def test_global_missing_rejection_propagates_missing_reason(scg_config: SCGConfig):
    n = 3000
    timestamps = _uniform(n)
    xyz = _pulse_segment(n, _regular_pulses(0.5, timestamps[-1] - 0.2), seed=8)
    missing = np.zeros(n, dtype=bool)
    missing[1200:1600] = True
    xyz[missing, :] = np.nan
    data = SCGInput(
        timestamps_s=timestamps,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        metadata=_metadata(),
        missing_mask=missing,
    )
    preprocessed, quality = _prepare(data, scg_config)
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.MISSING_SAMPLES
    assert result.heart_rate_bpm is None


def test_input_validation_and_mode_mismatch_rejected(scg_config: SCGConfig):
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2)
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses), timestamps), scg_config
    )
    with pytest.raises(ValueError, match="now_s"):
        estimate_scg(preprocessed, quality, scg_config, now_s=float("nan"))
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    offline = load_scg_config(path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE)
    with pytest.raises(ValueError, match="processing modes differ"):
        estimate_scg(preprocessed, quality, offline)
    with pytest.raises(TypeError):
        estimate_scg(preprocessed, quality, object())  # type: ignore[arg-type]


def test_estimation_result_contract_invariants():
    with pytest.raises(ValueError, match="experimental_only"):
        SCGEstimationResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            estimate_status=EstimateStatus.UNAVAILABLE,
            heart_rate_bpm=None,
            quality_category=QualityCategory.UNRATED,
            quality_score=None,
            measurement_timestamp_s=None,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
            reason_code=UnavailableReason.INSUFFICIENT_DATA,
            experimental_only=False,
        )
    with pytest.raises(ValueError, match="heart_rate_bpm must be None"):
        SCGEstimationResult(
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            config_digest="digest",
            estimate_status=EstimateStatus.UNAVAILABLE,
            heart_rate_bpm=70.0,
            quality_category=QualityCategory.UNRATED,
            quality_score=None,
            measurement_timestamp_s=None,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
            reason_code=UnavailableReason.INSUFFICIENT_DATA,
        )
    valid = SCGEstimationResult(
        processing_mode=ProcessingMode.CAUSAL_LIVE,
        config_digest="digest",
        estimate_status=EstimateStatus.EXPERIMENTAL_ESTIMATE,
        heart_rate_bpm=72.0,
        quality_category=QualityCategory.GOOD,
        quality_score=0.9,
        measurement_timestamp_s=1.0,
        analyzed_duration_s=10.0,
        analyzed_sample_count=1000,
        reason_code=None,
    )
    with pytest.raises(TypeError):
        valid.diagnostics["x"] = 1  # type: ignore[index]


def test_windowed_normalization_recovers_resting_beats_after_localized_transient(
    scg_config: SCGConfig,
):
    fs = 100.0
    n = 2600  # 26 s
    timestamps = _uniform(n, fs)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    xyz = _pulse_segment(n, pulses, fs=fs, seed=11)
    # 2.5 s localized loud transient (~5x normal beat) spanning >5% of segment so global p95 jumps.
    transient = (timestamps >= 2.0) & (timestamps <= 4.5)
    xyz[transient, :] += 1.8 * np.sin(2.0 * np.pi * 2.5 * timestamps[transient, None])
    preprocessed, quality = _prepare(_input(xyz, timestamps), scg_config)
    assert quality.usable_segment_indices
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=3.0)


def test_isolated_outlier_subwindow_recovers_clean_scg_estimate(scg_config: SCGConfig):
    fs = 100.0
    n = 2600  # 26 s
    timestamps = _uniform(n, fs)
    period = 60.0 / 75.0
    clean_pulses = np.arange(5.0, timestamps[-1] - 0.2, period)
    # Early irregular/false & missed beats before t=5 s; clean >= 20 s afterwards.
    early = np.array([0.8, 1.15, 2.75, 3.12])
    pulses = np.concatenate((early, clean_pulses))
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, pulses, fs=fs, seed=14), timestamps), scg_config
    )
    assert quality.quality_category in {QualityCategory.GOOD, QualityCategory.FAIR}
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(75.0, abs=3.0)
    assert result.diagnostics["consistent_subwindow_used"] is True
    assert result.diagnostics["consistent_subwindow_duration_s"] >= 10.0


def test_good_quality_non_periodic_scg_remains_unavailable(scg_config: SCGConfig):
    fs = 100.0
    n = 2200
    timestamps = _uniform(n, fs)
    # Aperiodic pulse train with good SNR/low spectral flatness across entire recording.
    rng = np.random.default_rng(21)
    pulses = [0.6]
    while pulses[-1] < timestamps[-1] - 1.5:
        pulses.append(pulses[-1] + float(rng.uniform(0.45, 1.35)))
    preprocessed, quality = _prepare(
        _input(_pulse_segment(n, np.asarray(pulses), fs=fs, seed=21), timestamps),
        scg_config,
    )
    assert quality.quality_category in {QualityCategory.GOOD, QualityCategory.FAIR}
    result = estimate_scg(preprocessed, quality, scg_config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
