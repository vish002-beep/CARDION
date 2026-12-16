"""PPG public engine facade tests using synthetic optical inputs only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.engine_contracts import (
    RESULT_SCHEMA_VERSION,
    EngineResult,
    EstimateStatus,
    Modality,
    ProcessingMode,
    QualityCategory,
    UnavailableReason,
)
from cardion_research.ppg.config import PPGConfig, load_ppg_config
from cardion_research.ppg.engine import PPGEngine
from cardion_research.ppg.inputs import PPGInput, PPGInterruption, PPGMetadata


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


def _input(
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


def _empty_input() -> PPGInput:
    return PPGInput(
        timestamps_s=np.empty(0, dtype=np.float64),
        signal=np.empty(0, dtype=np.float64),
        metadata=_metadata(),
    )


@pytest.fixture
def ppg_config() -> PPGConfig:
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"
    return load_ppg_config(path)


@pytest.fixture
def ppg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"


def test_clean_synthetic_input_produces_contract_result_with_stage_diagnostics(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    data = _input(_ppg_wave(n), timestamps)
    before_signal = data.signal.copy()
    before_timestamps = data.timestamps_s.copy()
    engine = PPGEngine(ppg_config)
    assert engine.config is ppg_config

    result = engine.process(data)

    assert isinstance(result, EngineResult)
    assert result.modality is Modality.PPG
    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.experimental_only is True
    assert result.heart_rate_bpm is not None
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert result.reason_code is None
    assert result.quality_category is QualityCategory.GOOD
    assert result.quality_score is not None
    assert result.quality_score >= ppg_config.quality.good_min_score
    assert result.measurement_timestamp_s is not None
    assert result.analyzed_duration_s == pytest.approx((n - 1) / 50.0)
    assert result.analyzed_sample_count == n
    assert result.schema_version == RESULT_SCHEMA_VERSION

    diagnostics = result.diagnostics
    assert diagnostics["stage"] == "engine"
    assert diagnostics["modality"] == "ppg"
    assert diagnostics["config_digest"] == ppg_config.digest()
    assert diagnostics["processing_mode"] == "causal_live"
    assert diagnostics["experimental_only"] is True
    assert diagnostics["stages_completed"] == [
        "input_validation",
        "preprocessing",
        "quality_assessment",
        "estimation",
        "result_contract",
    ]
    assert diagnostics["input"]["n_samples"] == n
    assert diagnostics["input"]["signal_units"] == "counts"
    assert diagnostics["input"]["channel"] == "green"
    assert diagnostics["input"]["n_interruptions"] == 0
    assert diagnostics["preprocessing"]["failure_reason"] is None
    assert len(diagnostics["preprocessing"]["segments"]) == 1
    assert diagnostics["preprocessing"]["skipped_segments"] == []
    assert diagnostics["quality"]["stage"] == "quality"
    assert diagnostics["estimation"]["stage"] == "estimation"
    assert diagnostics["estimation"]["n_cross_gap_intervals"] == 0

    payload = result.to_dict()
    assert list(payload) == [
        "schema_version",
        "modality",
        "processing_mode",
        "experimental_only",
        "estimate_status",
        "heart_rate_bpm",
        "quality_category",
        "quality_score",
        "measurement_timestamp_s",
        "analyzed_duration_s",
        "analyzed_sample_count",
        "reason_code",
        "diagnostics",
    ]
    assert json.loads(json.dumps(payload)) == payload
    assert payload["modality"] == "ppg"
    assert payload["diagnostics"]["config_digest"] == ppg_config.digest()

    np.testing.assert_array_equal(data.signal, before_signal)
    np.testing.assert_array_equal(data.timestamps_s, before_timestamps)


def test_inverted_synthetic_optical_waveform_is_estimated_via_polarity(
    ppg_config: PPGConfig,
):
    n = 1000
    timestamps = _uniform(n)
    normal = PPGEngine(ppg_config).process(_input(_ppg_wave(n), timestamps))
    inverted = PPGEngine(ppg_config).process(
        _input(_ppg_wave(n, invert=True), timestamps)
    )
    assert normal.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert inverted.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert inverted.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert (
        inverted.diagnostics["estimation"]["segment_candidates"][0]["polarity_setting"]
        == "auto"
    )


def test_offline_zero_phase_engine_result_is_distinct(ppg_config_path: Path):
    offline_config = load_ppg_config(
        ppg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    n = 1000
    timestamps = _uniform(n)
    data = _input(_ppg_wave(n), timestamps)
    causal = PPGEngine(load_ppg_config(ppg_config_path)).process(data)
    offline = PPGEngine(offline_config).process(data)

    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal.diagnostics["config_digest"] != offline.diagnostics["config_digest"]
    assert offline.diagnostics["config_digest"] == offline_config.digest()
    assert (
        offline.diagnostics["preprocessing"]["segments"][0]["filter_mode"]
        == "zero_phase"
    )
    assert offline.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert offline.heart_rate_bpm == pytest.approx(72.0, abs=5.0)


def test_stale_live_estimate_is_withheld_through_engine(ppg_config: PPGConfig):
    n = 1000
    timestamps = _uniform(n)
    data = _input(_ppg_wave(n), timestamps)
    engine = PPGEngine(ppg_config)
    fresh = engine.process(data)
    assert fresh.measurement_timestamp_s is not None
    stale = engine.process(
        data,
        now_s=fresh.measurement_timestamp_s + ppg_config.estimation.stale_after_s + 1.0,
    )
    assert stale.estimate_status is EstimateStatus.UNAVAILABLE
    assert stale.heart_rate_bpm is None
    assert stale.reason_code is UnavailableReason.ESTIMATE_STALE
    assert stale.measurement_timestamp_s == fresh.measurement_timestamp_s
    assert stale.quality_category is fresh.quality_category
    assert stale.quality_score == fresh.quality_score
    assert stale.diagnostics["estimation"]["stale"] is True
    assert stale.diagnostics["estimation"]["stale_evaluated"] is True
    assert json.loads(json.dumps(stale.to_dict())) == stale.to_dict()


def test_gap_and_interruption_are_processed_as_independent_segments(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n_segment = 700
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    timestamps = np.concatenate((t1, t2))
    signal = np.concatenate(
        (
            _ppg_wave(n_segment, fs=fs, t0=0.0, seed=2),
            _ppg_wave(n_segment, fs=fs, t0=20.0, seed=3),
        )
    )
    engine = PPGEngine(ppg_config)
    gapped = engine.process(_input(signal, timestamps))
    assert gapped.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert gapped.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    assert len(gapped.diagnostics["preprocessing"]["segments"]) == 2
    assert gapped.diagnostics["estimation"]["n_cross_gap_intervals"] == 0
    assert gapped.diagnostics["estimation"]["n_intervals_total"] == (
        gapped.diagnostics["estimation"]["n_candidates_total"] - 2
    )

    interrupted_timestamps = _uniform(1500, fs)
    interrupted_signal = _ppg_wave(1500, fs=fs, seed=9)
    interrupted = engine.process(
        _input(
            interrupted_signal,
            interrupted_timestamps,
            interruptions=(PPGInterruption(12.0, 14.0, "simulated_pause"),),
        )
    )
    assert interrupted.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert interrupted.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    assert interrupted.diagnostics["input"]["n_interruptions"] == 1
    assert (
        interrupted.diagnostics["preprocessing"]["diagnostics"][
            "n_interruption_samples"
        ]
        == 101
    )
    assert len(interrupted.diagnostics["preprocessing"]["segments"]) == 2


@pytest.mark.parametrize(
    "case_name,expected_reason,expected_quality",
    [
        ("empty", UnavailableReason.INSUFFICIENT_DATA, QualityCategory.UNRATED),
        ("single_sample", UnavailableReason.INSUFFICIENT_DATA, QualityCategory.UNRATED),
        ("short", UnavailableReason.INSUFFICIENT_DATA, QualityCategory.UNRATED),
        ("flatline", UnavailableReason.FLATLINE, QualityCategory.UNRATED),
        ("saturated", UnavailableReason.SATURATION, QualityCategory.UNRATED),
        ("noisy", UnavailableReason.NOISE, QualityCategory.UNUSABLE),
        ("all_missing", UnavailableReason.MISSING_SAMPLES, QualityCategory.UNRATED),
        ("short_gap", UnavailableReason.GAP_OR_INTERRUPTION, QualityCategory.UNRATED),
        ("irregular", UnavailableReason.IRREGULAR_SAMPLING, QualityCategory.UNRATED),
        (
            "all_interrupted",
            UnavailableReason.GAP_OR_INTERRUPTION,
            QualityCategory.UNRATED,
        ),
    ],
)
def test_unusable_conditions_return_explicit_unavailable_with_reason(
    ppg_config: PPGConfig,
    case_name: str,
    expected_reason: UnavailableReason,
    expected_quality: QualityCategory,
):
    fs = 50.0
    n = 1000
    timestamps = _uniform(n, fs)
    if case_name == "empty":
        data = _empty_input()
    elif case_name == "single_sample":
        data = _input(np.array([1.0]), np.array([5.0]))
    elif case_name == "short":
        data = _input(_ppg_wave(250, fs=fs), _uniform(250, fs))
    elif case_name == "flatline":
        data = _input(np.ones(n, dtype=np.float64), timestamps)
    elif case_name == "saturated":
        signal = _ppg_wave(n, fs=fs)
        signal[:80] = 4.0
        signal[-80:] = -4.0
        data = _input(signal, timestamps)
    elif case_name == "noisy":
        data = _input(
            np.random.default_rng(123).normal(0.0, 0.2, size=n), timestamps
        )
    elif case_name == "all_missing":
        data = _input(
            np.full(n, np.nan),
            timestamps,
            missing_mask=np.ones(n, dtype=bool),
        )
    elif case_name == "short_gap":
        data = _input(
            _ppg_wave(500, fs=fs, seed=11),
            np.concatenate((_uniform(250, fs), 10.0 + _uniform(250, fs))),
        )
    elif case_name == "irregular":
        count = 400
        dt = np.tile(np.array([0.002, 0.018]), (count - 1) // 2 + 1)[: count - 1]
        irregular_t = np.concatenate(([0.0], np.cumsum(dt)))
        data = _input(_ppg_wave(count, fs=fs), irregular_t)
    elif case_name == "all_interrupted":
        data = _input(
            _ppg_wave(n, fs=fs, seed=12),
            timestamps,
            interruptions=(PPGInterruption(-1.0, 25.0, "paused"),),
        )
    else:  # pragma: no cover - parametrization guard
        raise AssertionError(case_name)

    result = PPGEngine(ppg_config).process(data)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is expected_reason
    assert result.quality_category is expected_quality
    if expected_quality is QualityCategory.UNRATED:
        assert result.quality_score is None
    assert result.experimental_only is True
    assert json.loads(json.dumps(result.to_dict())) == result.to_dict()


def test_global_missing_limit_withholds_estimate_but_keeps_quality_score(
    ppg_config: PPGConfig,
):
    n = 1500
    timestamps = _uniform(n)
    signal = _ppg_wave(n)
    missing = np.zeros(n, dtype=bool)
    missing[300:500] = True
    signal[missing] = np.nan
    result = PPGEngine(ppg_config).process(
        _input(signal, timestamps, missing_mask=missing)
    )
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.MISSING_SAMPLES
    assert result.heart_rate_bpm is None
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.quality_score is not None
    assert result.diagnostics["quality"]["global_missing_rejection"] is True
    assert (
        result.diagnostics["preprocessing"]["diagnostics"][
            "missing_fraction_exceeded"
        ]
        is True
    )


def test_artifact_rejection_global_limit_returns_motion_artifact(
    ppg_config: PPGConfig,
):
    fs = 50.0
    n = 3000  # 60 s
    timestamps = _uniform(n, fs)
    signal = _ppg_wave(n, fs=fs, noise=0.003)
    for start, stop in ((5.0, 12.0), (25.0, 32.0), (45.0, 52.0)):
        burst = (timestamps >= start) & (timestamps <= stop)
        signal[burst] += 6.0 * np.sin(
            2.0 * np.pi * 1.7 * timestamps[burst]
        ) + 3.0 * np.cos(2.0 * np.pi * 3.1 * timestamps[burst])
    result = PPGEngine(ppg_config).process(_input(signal, timestamps))
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.MOTION_ARTIFACT
    assert result.heart_rate_bpm is None
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.quality_score is not None
    assert result.diagnostics["quality"]["global_artifact_rejection"] is True


def test_custom_min_duration_boundary_accepts_exact_and_rejects_below(
    ppg_config: PPGConfig,
):
    config = replace(
        ppg_config,
        timing=replace(ppg_config.timing, min_segment_duration_s=1.0),
    )
    # Exactly 1.0 s of elapsed recorded timestamps: 51 samples at 50 Hz.
    t = _uniform(51)
    steady = 1.0 + 0.25 * np.sin(2.0 * np.pi * 1.2 * t) + 0.15 * np.sin(
        2.0 * np.pi * 2.5 * t
    )
    accepted = PPGEngine(config).process(_input(steady, t))
    assert accepted.estimate_status is EstimateStatus.UNAVAILABLE
    # It is long enough for preprocessing, so unavailability is not caused by
    # the minimum-duration rejection at the preprocessing stage.
    assert accepted.diagnostics["preprocessing"]["failure_reason"] is None
    assert accepted.reason_code is not None

    rejected = PPGEngine(config).process(_input(steady[:50], t[:50]))
    assert rejected.reason_code is UnavailableReason.INSUFFICIENT_DATA
    assert (
        rejected.diagnostics["preprocessing"]["failure_reason"]
        == "insufficient_data"
    )


def test_invalid_engine_arguments_are_rejected(ppg_config: PPGConfig):
    with pytest.raises(TypeError, match="PPGConfig"):
        PPGEngine(object())  # type: ignore[arg-type]
    engine = PPGEngine(ppg_config)
    with pytest.raises(TypeError, match="PPGInput"):
        engine.process(object())  # type: ignore[arg-type]
    valid = _input(_ppg_wave(1000), _uniform(1000))
    with pytest.raises(ValueError, match="now_s"):
        engine.process(valid, now_s=float("nan"))
    with pytest.raises(ValueError, match="now_s"):
        engine.process(valid, now_s=True)


def test_defensive_processing_error_is_returned_as_unavailable_contract_result(
    ppg_config: PPGConfig, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated internal failure")

    monkeypatch.setattr("cardion_research.ppg.engine.preprocess_ppg", _boom)
    data = _input(_ppg_wave(200), _uniform(200))
    result = PPGEngine(ppg_config).process(data)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.PROCESSING_ERROR
    assert result.quality_category is QualityCategory.UNRATED
    assert result.quality_score is None
    assert result.diagnostics["stages_completed"] == ["input_validation"]
    assert result.diagnostics["error_type"] == "RuntimeError"
    assert result.diagnostics["error_message"] == "simulated internal failure"
    assert result.experimental_only is True
