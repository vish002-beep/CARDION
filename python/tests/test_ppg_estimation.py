"""PPG experimental estimation tests using synthetic optical waveforms only."""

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
from cardion_research.ppg.config import PPGConfig, load_ppg_config
from cardion_research.ppg.estimation import PPGEstimationResult, estimate_ppg
from cardion_research.ppg.inputs import PPGInput, PPGInterruption, PPGMetadata
from cardion_research.ppg.preprocessing import preprocess_ppg
from cardion_research.ppg.quality import assess_ppg_quality


def _metadata(nominal_fs: float = 50.0) -> PPGMetadata:
    return PPGMetadata(
        signal_units="counts",
        nominal_sampling_rate_hz=nominal_fs,
        channel="green",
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
    invert: bool = False,
    phase_s: float = 0.5,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n, dtype=np.float64) / fs
    drift = 1.0 + 0.04 * np.sin(2.0 * np.pi * 0.03 * t) + 0.01 * t
    pulses = np.zeros(n, dtype=np.float64)
    period = 60.0 / float(bpm)
    count = int((float(t[-1]) - phase_s) / period) + 2
    for index in range(max(count, 0)):
        peak_time = phase_s + index * period
        pulses += np.exp(-0.5 * ((t - peak_time) / 0.09) ** 2)
        pulses += 0.30 * np.exp(-0.5 * ((t - (peak_time + 0.28)) / 0.07) ** 2)
    signal = drift + 0.15 * pulses + rng.normal(0.0, noise, size=n)
    if invert:
        signal = 2.0 - signal
    return signal


def _pulse_signal(
    n: int,
    fs: float,
    pulse_times: list[float],
    *,
    seed: int = 7,
    noise: float = 0.001,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    signal = 1.0 + rng.normal(0.0, noise, size=n)
    for pulse_time in pulse_times:
        signal += 0.35 * np.exp(-0.5 * ((t - pulse_time) / 0.09) ** 2)
    return signal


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


def _assess(
    signal: np.ndarray,
    timestamps: np.ndarray | None = None,
    *,
    config: PPGConfig,
    nominal_fs: float = 50.0,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[PPGInterruption, ...] = (),
):
    preprocessed = preprocess_ppg(
        _make_input(
            signal,
            timestamps,
            nominal_fs=nominal_fs,
            missing_mask=missing_mask,
            interruptions=interruptions,
        ),
        config,
    )
    quality = assess_ppg_quality(preprocessed, config)
    return preprocessed, quality


@pytest.fixture
def ppg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"


@pytest.fixture
def ppg_config(ppg_config_path: Path) -> PPGConfig:
    return load_ppg_config(ppg_config_path)


def test_regular_synthetic_pulse_gives_experimental_estimate_with_diagnostics(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    data = _make_input(_ppg_wave(n), timestamps)
    original_signal = data.signal.copy()
    preprocessed, quality = _assess(_ppg_wave(n), timestamps, config=ppg_config)
    before_pre = preprocessed.segments[0].signal.copy()

    result = estimate_ppg(preprocessed, quality, ppg_config)

    assert isinstance(result, PPGEstimationResult)
    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.config_digest == ppg_config.digest()
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.experimental_only is True
    assert result.heart_rate_bpm is not None
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert result.reason_code is None
    assert result.quality_category is quality.quality_category
    assert result.quality_score == quality.quality_score
    assert result.measurement_timestamp_s is not None
    assert 0.0 <= result.measurement_timestamp_s <= timestamps[-1]
    assert result.measurement_timestamp_s in preprocessed.segments[0].timestamps_s
    assert result.analyzed_duration_s == pytest.approx((n - 1) / 50.0)
    assert result.analyzed_sample_count == n

    diag = dict(result.diagnostics)
    assert diag["stage"] == "estimation"
    assert diag["config_digest"] == ppg_config.digest()
    assert diag["processing_mode"] == "causal_live"
    assert diag["quality_reason_code"] is None
    assert diag["usable_segment_indices"] == [0]
    assert diag["n_usable_segments"] == 1
    assert diag["min_bpm"] == ppg_config.estimation.min_bpm
    assert diag["max_bpm"] == ppg_config.estimation.max_bpm
    assert diag["min_interval_s"] == pytest.approx(60.0 / ppg_config.estimation.max_bpm)
    assert diag["max_interval_s"] == pytest.approx(60.0 / ppg_config.estimation.min_bpm)
    assert diag["min_interval_count"] == ppg_config.estimation.min_interval_count
    assert diag["max_interval_cv"] == ppg_config.estimation.max_interval_cv
    assert diag["polarity_setting"] == "auto"
    assert diag["min_prominence_ratio"] == ppg_config.estimation.min_prominence_ratio
    assert diag["min_height_ratio"] == ppg_config.estimation.min_height_ratio
    assert diag["n_segments_detected"] == 1
    assert diag["n_candidates_total"] >= 20
    assert diag["n_intervals_total"] == diag["n_candidates_total"] - 1
    assert diag["n_intervals_too_short"] == 0
    assert diag["n_intervals_too_long"] == 0
    assert diag["n_cross_gap_intervals"] == 0
    assert diag["interval_cv"] is not None
    assert 0.0 <= diag["interval_cv"] <= ppg_config.estimation.max_interval_cv
    assert diag["interval_mean_s"] is not None
    assert diag["interval_median_s"] is not None
    assert diag["candidate_heart_rate_bpm"] == pytest.approx(result.heart_rate_bpm)
    assert diag["stale_evaluated"] is False
    assert diag["now_s"] is None
    assert diag["stale_after_s"] == ppg_config.estimation.stale_after_s
    assert diag["stale_age_s"] is None
    assert diag["stale"] is False
    assert len(diag["segment_candidates"]) == 1
    segment_diag = diag["segment_candidates"][0]
    assert segment_diag["segment_index"] == 0
    assert segment_diag["detector"] == "filtered_waveform_peaks"
    assert segment_diag["polarity_setting"] == "auto"
    assert segment_diag["polarity_sign"] in (-1, 1)
    assert segment_diag["n_candidates"] == diag["n_candidates_total"]
    assert segment_diag["n_intervals"] == diag["n_intervals_total"]
    assert len(segment_diag["candidate_times_s"]) == segment_diag["n_candidates"]
    candidate_times = np.asarray(segment_diag["candidate_times_s"])
    assert candidate_times[-1] == pytest.approx(result.measurement_timestamp_s)
    assert np.all(np.diff(candidate_times) > 0)
    # Intervals use recorded timestamps and never cross a gap/interruption.
    assert np.all(np.diff(candidate_times) >= 60.0 / ppg_config.estimation.max_bpm - 1e-9)

    # Neither input nor preprocessed arrays were mutated; diagnostics read-only.
    np.testing.assert_array_equal(data.signal, original_signal)
    np.testing.assert_array_equal(preprocessed.segments[0].signal, before_pre)
    with pytest.raises(TypeError):
        result.diagnostics["stage"] = "changed"  # type: ignore[index]


def test_inverted_optical_waveform_is_handled_by_polarity_policy(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    pre_normal, quality_normal = _assess(_ppg_wave(n), timestamps, config=ppg_config)
    normal = estimate_ppg(pre_normal, quality_normal, ppg_config)
    pre_inverted, quality_inverted = _assess(
        _ppg_wave(n, invert=True), timestamps, config=ppg_config
    )
    inverted = estimate_ppg(pre_inverted, quality_inverted, ppg_config)
    assert normal.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert inverted.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert inverted.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    normal_sign = normal.diagnostics["segment_candidates"][0]["polarity_sign"]
    inverted_sign = inverted.diagnostics["segment_candidates"][0]["polarity_sign"]
    assert normal_sign in (-1, 1)
    assert inverted_sign in (-1, 1)

    # Forced polarity policies are recorded per segment.
    positive_cfg = replace(
        ppg_config, estimation=replace(ppg_config.estimation, polarity="positive")
    )
    pre_pos, q_pos = _assess(_ppg_wave(n), timestamps, config=positive_cfg)
    pos_result = estimate_ppg(pre_pos, q_pos, positive_cfg)
    assert pos_result.diagnostics["polarity_setting"] == "positive"
    assert all(
        item["polarity_sign"] == 1
        for item in pos_result.diagnostics["segment_candidates"]
    )
    assert pos_result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert pos_result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)

    negative_cfg = replace(
        ppg_config, estimation=replace(ppg_config.estimation, polarity="negative")
    )
    pre_neg, q_neg = _assess(_ppg_wave(n), timestamps, config=negative_cfg)
    neg_result = estimate_ppg(pre_neg, q_neg, negative_cfg)
    assert neg_result.diagnostics["polarity_setting"] == "negative"
    assert all(
        item["polarity_sign"] == -1
        for item in neg_result.diagnostics["segment_candidates"]
    )
    if neg_result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE:
        assert neg_result.heart_rate_bpm > 0
        assert neg_result.reason_code is None
    else:
        assert neg_result.heart_rate_bpm is None
        assert neg_result.reason_code is not None


def test_offline_zero_phase_estimation_is_distinct(ppg_config_path: Path):
    causal_config = load_ppg_config(ppg_config_path)
    offline_config = load_ppg_config(
        ppg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    n = 1000
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    causal_pre, causal_q = _assess(signal, timestamps, config=causal_config)
    offline_pre, offline_q = _assess(signal, timestamps, config=offline_config)
    causal = estimate_ppg(causal_pre, causal_q, causal_config)
    offline = estimate_ppg(offline_pre, offline_q, offline_config)

    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal.config_digest != offline.config_digest
    assert causal.diagnostics["processing_mode"] == "causal_live"
    assert offline.diagnostics["processing_mode"] == "offline_zero_phase"
    assert offline_pre.segments[0].filter_mode == "zero_phase"
    assert offline.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert offline.heart_rate_bpm == pytest.approx(72.0, abs=5.0)


def test_timestamp_gap_segments_never_form_cross_gap_intervals(
    ppg_config: PPGConfig,
):
    n_segment = 700
    fs = 50.0
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    timestamps = np.concatenate((t1, t2))
    signal = np.concatenate(
        (_ppg_wave(n_segment, t0=0.0, seed=2), _ppg_wave(n_segment, t0=20.0, seed=3))
    )
    preprocessed, quality = _assess(signal, timestamps, config=ppg_config)
    assert len(preprocessed.segments) == 2
    assert quality.usable_segment_indices == (0, 1)
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert result.analyzed_sample_count == 2 * n_segment
    assert result.analyzed_duration_s == pytest.approx(
        (t1[-1] - t1[0]) + (t2[-1] - t2[0])
    )
    diag = result.diagnostics
    assert diag["n_cross_gap_intervals"] == 0
    assert diag["n_intervals_total"] == diag["n_candidates_total"] - 2
    assert len(diag["segment_candidates"]) == 2
    first, second = diag["segment_candidates"]
    assert first["segment_index"] == 0
    assert second["segment_index"] == 1
    assert first["candidate_times_s"][-1] < 20.0
    assert second["candidate_times_s"][0] >= 20.0
    assert result.measurement_timestamp_s == pytest.approx(
        second["candidate_times_s"][-1]
    )
    for segment_diag in (first, second):
        times = np.asarray(segment_diag["candidate_times_s"])
        intervals = np.diff(times)
        assert np.all(intervals >= 60.0 / ppg_config.estimation.max_bpm - 1e-9)
        assert np.all(intervals <= 60.0 / ppg_config.estimation.min_bpm + 1e-9)


def test_explicit_interruption_keeps_segments_independent(ppg_config: PPGConfig):
    n = 1500
    fs = 50.0
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n)
    interruption = PPGInterruption(12.0, 14.0, "simulated_pause")
    preprocessed, quality = _assess(
        signal,
        timestamps,
        config=ppg_config,
        interruptions=(interruption,),
    )
    assert len(preprocessed.segments) == 2
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.diagnostics["n_cross_gap_intervals"] == 0
    assert result.diagnostics["n_intervals_total"] == (
        result.diagnostics["n_candidates_total"] - 2
    )
    # No candidate timestamp lies inside the interrupted interval.
    for segment_diag in result.diagnostics["segment_candidates"]:
        for value in segment_diag["candidate_times_s"]:
            assert not (12.0 <= value <= 14.0)


def test_staleness_is_evaluated_only_when_now_s_supplied(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    preprocessed, quality = _assess(_ppg_wave(n), timestamps, config=ppg_config)
    fresh = estimate_ppg(preprocessed, quality, ppg_config)
    assert fresh.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert fresh.measurement_timestamp_s is not None
    timestamp = fresh.measurement_timestamp_s

    fresh_eval = estimate_ppg(
        preprocessed,
        quality,
        ppg_config,
        now_s=timestamp + ppg_config.estimation.stale_after_s - 0.01,
    )
    assert fresh_eval.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert fresh_eval.diagnostics["stale_evaluated"] is True
    assert fresh_eval.diagnostics["stale"] is False
    assert fresh_eval.diagnostics["now_s"] == pytest.approx(
        timestamp + ppg_config.estimation.stale_after_s - 0.01
    )
    assert fresh_eval.diagnostics["stale_age_s"] == pytest.approx(
        ppg_config.estimation.stale_after_s - 0.01
    )

    stale = estimate_ppg(
        preprocessed,
        quality,
        ppg_config,
        now_s=timestamp + ppg_config.estimation.stale_after_s + 1.0,
    )
    assert stale.estimate_status is EstimateStatus.UNAVAILABLE
    assert stale.heart_rate_bpm is None
    assert stale.reason_code is UnavailableReason.ESTIMATE_STALE
    assert stale.measurement_timestamp_s == pytest.approx(timestamp)
    assert stale.quality_category is fresh.quality_category
    assert stale.quality_score == fresh.quality_score
    assert stale.analyzed_duration_s == pytest.approx(fresh.analyzed_duration_s)
    assert stale.analyzed_sample_count == fresh.analyzed_sample_count
    assert stale.diagnostics["stale_evaluated"] is True
    assert stale.diagnostics["stale"] is True
    assert stale.diagnostics["stale_age_s"] == pytest.approx(
        ppg_config.estimation.stale_after_s + 1.0
    )
    assert "stale_after_s" in stale.diagnostics["unavailable_detail"]


def test_insufficient_candidate_intervals_returns_unavailable(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    preprocessed, quality = _assess(_ppg_wave(n), timestamps, config=ppg_config)
    demanding = replace(
        ppg_config,
        estimation=replace(ppg_config.estimation, min_interval_count=1000),
    )
    result = estimate_ppg(preprocessed, quality, demanding)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert result.diagnostics["n_intervals_total"] < 1000
    assert "insufficient candidate intervals" in result.diagnostics["unavailable_detail"]
    assert result.measurement_timestamp_s is not None
    assert result.analyzed_duration_s > 0
    assert result.analyzed_sample_count == n


def test_inconsistent_spacing_returns_no_consistent_estimate(ppg_config: PPGConfig):
    fs = 50.0
    n = 600  # 12 s
    pulse_times: list[float] = []
    current = 1.0
    for index in range(16):
        pulse_times.append(current)
        current += 0.4 if index % 2 == 0 else 0.9
    signal = _pulse_signal(n, fs, pulse_times)
    preprocessed, quality = _assess(
        signal, _uniform(n, fs), config=ppg_config
    )
    assert preprocessed.failure_reason is None
    assert quality.usable_segment_indices
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert result.diagnostics["n_intervals_too_short"] == 0
    assert result.diagnostics["n_intervals_too_long"] == 0
    assert result.diagnostics["interval_cv"] is not None
    assert result.diagnostics["interval_cv"] > ppg_config.estimation.max_interval_cv
    assert "CV" in result.diagnostics["unavailable_detail"] or (
        "interval" in result.diagnostics["unavailable_detail"]
    )


@pytest.mark.parametrize("case", ["slow_too_long", "fast_too_short"])
def test_candidate_intervals_outside_bpm_bounds_are_unavailable(
    ppg_config: PPGConfig, case: str
):
    if case == "slow_too_long":
        n = 1000
        fs = 50.0
        bpm = 42.0
        config = replace(
            ppg_config,
            estimation=replace(ppg_config.estimation, min_bpm=50.0),
        )
    else:
        # 31 Hz is chosen so the integer refractory distance derived from
        # max_bpm=200 (round(0.3 * 31) = 9 samples) rounds *down* to 0.290 s,
        # making some genuine 200 bpm candidate intervals fall below the
        # configured 0.3 s minimum. Recorded timestamps, not assumed uniform
        # sampling, decide the interval values.
        n = 620
        fs = 31.0
        bpm = 200.0
        config = ppg_config
    timestamps = _uniform(n, fs)
    preprocessed, quality = _assess(
        _ppg_wave(n, fs=fs, bpm=bpm), timestamps, config=ppg_config, nominal_fs=fs
    )
    result = estimate_ppg(preprocessed, quality, config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
    assert (
        result.diagnostics["n_intervals_too_short"]
        + result.diagnostics["n_intervals_too_long"]
        > 0
    )
    assert "BPM bounds" in result.diagnostics["unavailable_detail"] or (
        "false/missed" in result.diagnostics["unavailable_detail"]
    )


def test_upstream_quality_reasons_are_propagated_without_fabricating_rate(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    noisy_pre = preprocess_ppg(
        _make_input(np.random.default_rng(123).normal(0.0, 0.2, size=n), timestamps),
        ppg_config,
    )
    noisy_q = assess_ppg_quality(noisy_pre, ppg_config)
    assert noisy_q.usable_segment_indices == ()
    noisy_est = estimate_ppg(noisy_pre, noisy_q, ppg_config)
    assert noisy_est.estimate_status is EstimateStatus.UNAVAILABLE
    assert noisy_est.heart_rate_bpm is None
    assert noisy_est.reason_code is UnavailableReason.NOISE
    assert noisy_est.measurement_timestamp_s is None
    assert noisy_est.quality_category is QualityCategory.UNUSABLE
    assert noisy_est.quality_score == noisy_q.quality_score
    assert noisy_est.analyzed_duration_s == 0.0
    assert noisy_est.analyzed_sample_count == 0
    assert noisy_est.diagnostics["unavailable_detail"] == "no quality-usable segments"
    assert noisy_est.diagnostics["quality_reason_code"] == "noise"

    # No preprocessed segments -> unrated quality and upstream reason copied.
    empty = PPGInput(
        timestamps_s=np.empty(0, dtype=np.float64),
        signal=np.empty(0, dtype=np.float64),
        metadata=_metadata(),
    )
    empty_pre = preprocess_ppg(empty, ppg_config)
    empty_q = assess_ppg_quality(empty_pre, ppg_config)
    assert empty_q.quality_category is QualityCategory.UNRATED
    empty_est = estimate_ppg(empty_pre, empty_q, ppg_config)
    assert empty_est.estimate_status is EstimateStatus.UNAVAILABLE
    assert empty_est.heart_rate_bpm is None
    assert empty_est.reason_code is UnavailableReason.INSUFFICIENT_DATA
    assert empty_est.quality_category is QualityCategory.UNRATED
    assert empty_est.quality_score is None
    assert empty_est.analyzed_duration_s == 0.0
    assert empty_est.analyzed_sample_count == 0

    # Global missing gate reason is propagated with its unusable quality score.
    n2 = 1500
    timestamps2 = _uniform(n2)
    signal2 = _ppg_wave(n2)
    missing = np.zeros(n2, dtype=bool)
    missing[300:500] = True
    signal2[missing] = np.nan
    missing_pre = preprocess_ppg(
        _make_input(signal2, timestamps2, missing_mask=missing), ppg_config
    )
    missing_q = assess_ppg_quality(missing_pre, ppg_config)
    missing_est = estimate_ppg(missing_pre, missing_q, ppg_config)
    assert missing_est.estimate_status is EstimateStatus.UNAVAILABLE
    assert missing_est.heart_rate_bpm is None
    assert missing_est.reason_code is UnavailableReason.MISSING_SAMPLES
    assert missing_est.quality_category is QualityCategory.UNUSABLE
    assert missing_est.quality_score is not None
    assert missing_est.measurement_timestamp_s is None
    assert missing_est.analyzed_duration_s == 0.0
    assert missing_est.analyzed_sample_count == 0


def test_estimation_rejects_wrong_types_modes_and_invalid_arguments(
    ppg_config_path: Path,
):
    ppg_config = load_ppg_config(ppg_config_path)
    offline_config = load_ppg_config(
        ppg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    n = 1000
    timestamps = _uniform(n)
    preprocessed, quality = _assess(_ppg_wave(n), timestamps, config=ppg_config)

    with pytest.raises(TypeError, match="PPGPreprocessResult"):
        estimate_ppg(object(), quality, ppg_config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PPGQualityResult"):
        estimate_ppg(preprocessed, object(), ppg_config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PPGConfig"):
        estimate_ppg(preprocessed, quality, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="processing modes differ"):
        estimate_ppg(preprocessed, quality, offline_config)
    with pytest.raises(ValueError, match="now_s"):
        estimate_ppg(preprocessed, quality, ppg_config, now_s=float("nan"))
    with pytest.raises(ValueError, match="now_s"):
        estimate_ppg(preprocessed, quality, ppg_config, now_s=True)
    with pytest.raises(ValueError, match="nominal sampling rate"):
        estimate_ppg(
            replace(preprocessed, diagnostics={"unexpected": True}),
            quality,
            ppg_config,
        )


def test_estimation_result_invariants_are_enforced():
    base = {
        "processing_mode": ProcessingMode.CAUSAL_LIVE,
        "config_digest": "abc",
        "estimate_status": EstimateStatus.EXPERIMENTAL_ESTIMATE,
        "heart_rate_bpm": 72.0,
        "quality_category": QualityCategory.GOOD,
        "quality_score": 0.9,
        "measurement_timestamp_s": 12.0,
        "analyzed_duration_s": 20.0,
        "analyzed_sample_count": 1000,
        "reason_code": None,
    }
    result = PPGEstimationResult(**base)
    assert result.experimental_only is True
    with pytest.raises(TypeError):
        result.diagnostics["x"] = 1  # type: ignore[index]
    with pytest.raises(ValueError, match="experimental_only"):
        PPGEstimationResult(**{**base, "experimental_only": False})
    with pytest.raises(ValueError, match="heart_rate_bpm"):
        PPGEstimationResult(**{**base, "heart_rate_bpm": None})
    with pytest.raises(ValueError, match="measurement_timestamp_s"):
        PPGEstimationResult(**{**base, "measurement_timestamp_s": None})
    with pytest.raises(ValueError, match="reason_code must be None"):
        PPGEstimationResult(**{**base, "reason_code": UnavailableReason.NOISE})
    with pytest.raises(ValueError, match="rated quality"):
        PPGEstimationResult(
            **{
                **base,
                "quality_category": QualityCategory.UNRATED,
                "quality_score": None,
            }
        )
    unavailable = PPGEstimationResult(
        **{
            **base,
            "estimate_status": EstimateStatus.UNAVAILABLE,
            "heart_rate_bpm": None,
            "reason_code": UnavailableReason.NOISE,
            "quality_category": QualityCategory.UNRATED,
            "quality_score": None,
            "measurement_timestamp_s": None,
            "analyzed_duration_s": 0.0,
            "analyzed_sample_count": 0,
        }
    )
    assert unavailable.heart_rate_bpm is None
    assert unavailable.reason_code is UnavailableReason.NOISE
    with pytest.raises(ValueError, match="heart_rate_bpm must be None"):
        PPGEstimationResult(
            **{
                **base,
                "estimate_status": EstimateStatus.UNAVAILABLE,
                "reason_code": UnavailableReason.NOISE,
            }
        )
    with pytest.raises(ValueError, match="reason_code"):
        PPGEstimationResult(
            **{
                **base,
                "estimate_status": EstimateStatus.UNAVAILABLE,
                "heart_rate_bpm": None,
            }
        )


def test_windowed_normalization_recovers_resting_ppg_after_early_large_swing(
    ppg_config: PPGConfig,
):
    fs = 30.0
    n = 750  # 25 s
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n, fs=fs, bpm=72.0, noise=0.001, seed=19)
    # 2.5 s larger early placement wave inside 0.8..3.3 s (~4x normal optical pulse swing).
    early = (timestamps >= 0.8) & (timestamps <= 3.3)
    signal[early] += 0.55 * np.sin(2.0 * np.pi * 1.1 * timestamps[early])
    preprocessed, quality = _assess(signal, timestamps, config=ppg_config, nominal_fs=30.0)
    assert quality.usable_segment_indices
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=3.0)


def test_isolated_outlier_subwindow_recovers_clean_ppg_estimate(ppg_config: PPGConfig):
    fs = 50.0
    n = 1300  # 26 s
    timestamps = _uniform(n, fs)
    clean = list(np.arange(5.0, timestamps[-1] - 0.3, 60.0 / 75.0))
    early = [0.6, 0.96, 2.5, 2.86]  # extra close candidates + long gap early on
    pulses = early + clean
    signal = _pulse_signal(n, fs, pulses, seed=23, noise=0.001)
    preprocessed, quality = _assess(signal, timestamps, config=ppg_config, nominal_fs=50.0)
    assert quality.quality_category in {QualityCategory.GOOD, QualityCategory.FAIR}
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(75.0, abs=3.0)
    assert result.diagnostics["consistent_subwindow_used"] is True
    assert result.diagnostics["consistent_subwindow_duration_s"] >= 10.0


def test_good_quality_non_periodic_ppg_remains_unavailable(ppg_config: PPGConfig):
    fs = 50.0
    n = 1100  # 22 s
    timestamps = _uniform(n, fs)
    rng = np.random.default_rng(31)
    pulses = [0.8]
    while pulses[-1] < timestamps[-1] - 1.5:
        pulses.append(pulses[-1] + float(rng.uniform(0.45, 1.35)))
    signal = _pulse_signal(n, fs, pulses, seed=31, noise=0.001)
    preprocessed, quality = _assess(signal, timestamps, config=ppg_config, nominal_fs=50.0)
    assert quality.quality_category in {QualityCategory.GOOD, QualityCategory.FAIR}
    result = estimate_ppg(preprocessed, quality, ppg_config)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.NO_CONSISTENT_ESTIMATE
