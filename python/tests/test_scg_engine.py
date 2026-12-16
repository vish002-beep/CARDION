"""SCG public engine facade tests using synthetic inputs only."""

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
from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.engine import SCGEngine
from cardion_research.scg.inputs import SCGInput, SCGMetadata, SensorInterruption


def _metadata(nominal_fs: float = 100.0) -> SCGMetadata:
    return SCGMetadata(
        acceleration_units="m/s^2",
        nominal_sampling_rate_hz=nominal_fs,
        sensor_name="synthetic",
        platform="test",
    )


def _uniform(n: int, fs: float = 100.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _pulse_axes(
    n: int,
    pulses_s: np.ndarray,
    *,
    fs: float = 100.0,
    t0: float = 0.0,
    seed: int = 1,
    noise: float = 0.002,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_local = np.arange(n, dtype=np.float64) / fs
    t_abs = t0 + t_local
    background = 0.04 * (
        np.sin(2.0 * np.pi * 1.2 * t_abs)
        + 0.5 * np.sin(2.0 * np.pi * 2.4 * t_abs)
    )
    x = background.copy()
    for pulse_time in pulses_s:
        x += 0.5 * np.exp(-0.5 * ((t_abs - pulse_time) / 0.045) ** 2)
    xyz = np.column_stack((x, 0.5 * x, 0.2 * x))
    xyz += rng.normal(0.0, noise, size=xyz.shape)
    return xyz


def _regular_pulses(start_s: float, end_s: float, bpm: float = 72.0) -> np.ndarray:
    return np.arange(start_s, end_s, 60.0 / bpm, dtype=np.float64)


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


def _empty_input() -> SCGInput:
    return SCGInput(
        timestamps_s=np.empty(0),
        x=np.empty(0),
        y=np.empty(0),
        z=np.empty(0),
        metadata=_metadata(),
    )


@pytest.fixture
def scg_config() -> SCGConfig:
    path = Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    return load_scg_config(path)


@pytest.fixture
def scg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"


def test_clean_synthetic_input_produces_contract_result_with_stage_diagnostics(
    scg_config: SCGConfig,
):
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2, bpm=72.0)
    data = _input(_pulse_axes(n, pulses, seed=1), timestamps)
    before = {name: getattr(data, name).copy() for name in ("timestamps_s", "x", "y", "z")}
    engine = SCGEngine(scg_config)
    assert engine.config is scg_config

    result = engine.process(data)

    assert isinstance(result, EngineResult)
    assert result.modality is Modality.SCG
    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.experimental_only is True
    assert result.heart_rate_bpm is not None
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)
    assert result.reason_code is None
    assert result.quality_category is QualityCategory.GOOD
    assert result.quality_score is not None
    assert result.quality_score >= scg_config.quality.good_min_score
    assert result.measurement_timestamp_s is not None
    assert result.analyzed_duration_s == pytest.approx((n - 1) / 100.0)
    assert result.analyzed_sample_count == n
    assert result.schema_version == RESULT_SCHEMA_VERSION

    diagnostics = result.diagnostics
    assert diagnostics["stage"] == "engine"
    assert diagnostics["modality"] == "scg"
    assert diagnostics["config_digest"] == scg_config.digest()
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
    assert diagnostics["input"]["acceleration_units"] == "m/s^2"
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
    assert payload["modality"] == "scg"
    assert payload["diagnostics"]["config_digest"] == scg_config.digest()

    for name, expected in before.items():
        np.testing.assert_array_equal(getattr(data, name), expected)


def test_offline_zero_phase_engine_result_is_distinct(scg_config_path: Path):
    offline = load_scg_config(
        scg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2)
    data = _input(_pulse_axes(n, pulses), timestamps)
    causal_engine = SCGEngine(load_scg_config(scg_config_path))
    offline_engine = SCGEngine(offline)
    causal = causal_engine.process(data)
    result = offline_engine.process(data)

    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert result.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert causal.diagnostics["config_digest"] != result.diagnostics["config_digest"]
    assert result.diagnostics["config_digest"] == offline.digest()
    assert result.diagnostics["preprocessing"]["segments"][0]["filter_mode"] == "zero_phase"
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(72.0, abs=5.0)


def test_stale_live_estimate_is_withheld_through_engine(scg_config: SCGConfig):
    n = 2000
    timestamps = _uniform(n)
    pulses = _regular_pulses(0.5, timestamps[-1] - 0.2)
    data = _input(_pulse_axes(n, pulses), timestamps)
    engine = SCGEngine(scg_config)
    fresh = engine.process(data)
    assert fresh.measurement_timestamp_s is not None
    stale = engine.process(
        data,
        now_s=fresh.measurement_timestamp_s + scg_config.estimation.stale_after_s + 1.0,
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
    scg_config: SCGConfig,
):
    fs = 100.0
    n_segment = 1400
    period = 60.0 / 72.0
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    pulses1 = 0.5 + np.arange(0.0, t1[-1] - 0.2, period)
    pulses2 = 20.5 + np.arange(0.0, t2[-1] - t2[0] - 0.2, period)
    timestamps = np.concatenate((t1, t2))
    xyz = np.vstack(
        (
            _pulse_axes(n_segment, pulses1, fs=fs, t0=0.0, seed=2),
            _pulse_axes(n_segment, pulses2, fs=fs, t0=20.0, seed=3),
        )
    )
    engine = SCGEngine(scg_config)
    gapped = engine.process(_input(xyz, timestamps))
    assert gapped.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert gapped.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    assert len(gapped.diagnostics["preprocessing"]["segments"]) == 2
    assert gapped.diagnostics["estimation"]["n_cross_gap_intervals"] == 0
    assert gapped.diagnostics["estimation"]["n_intervals_total"] == (
        gapped.diagnostics["estimation"]["n_candidates_total"] - 2
    )

    interrupted_timestamps = _uniform(3000, fs)
    interrupted_xyz = _pulse_axes(
        3000,
        _regular_pulses(0.5, interrupted_timestamps[-1] - 0.2),
        fs=fs,
        seed=9,
    )
    interrupted = engine.process(
        _input(
            interrupted_xyz,
            interrupted_timestamps,
            interruptions=(SensorInterruption(14.0, 16.0, "simulated_pause"),),
        )
    )
    assert interrupted.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert interrupted.heart_rate_bpm == pytest.approx(72.0, abs=6.0)
    assert interrupted.diagnostics["input"]["n_interruptions"] == 1
    assert interrupted.diagnostics["preprocessing"]["diagnostics"]["n_interruption_samples"] == 201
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
        ("all_interrupted", UnavailableReason.GAP_OR_INTERRUPTION, QualityCategory.UNRATED),
    ],
)
def test_unusable_conditions_return_explicit_unavailable_with_reason(
    scg_config: SCGConfig,
    case_name: str,
    expected_reason: UnavailableReason,
    expected_quality: QualityCategory,
):
    fs = 100.0
    n = 2000
    timestamps = _uniform(n, fs)
    if case_name == "empty":
        data = _empty_input()
    elif case_name == "single_sample":
        data = _input(_pulse_axes(1, np.empty(0)), np.array([5.0]))
    elif case_name == "short":
        data = _input(
            _pulse_axes(500, _regular_pulses(0.5, 4.8), seed=10),
            _uniform(500, fs),
        )
    elif case_name == "flatline":
        data = _input(np.zeros((n, 3)), timestamps)
    elif case_name == "saturated":
        t = np.arange(n, dtype=np.float64) / fs
        clipped = np.clip(5.0 * np.sin(2.0 * np.pi * 1.2 * t), -1.0, 1.0)
        xyz = np.column_stack(
            (clipped, 0.2 * np.sin(2.0 * np.pi * 1.1 * t), 0.1 * np.sin(2.0 * np.pi * 2.3 * t))
        )
        data = _input(xyz, timestamps)
    elif case_name == "noisy":
        data = _input(np.random.default_rng(123).normal(0.0, 0.25, size=(n, 3)), timestamps)
    elif case_name == "all_missing":
        xyz = np.full((n, 3), np.nan)
        data = _input(
            xyz, timestamps, missing_mask=np.ones(n, dtype=bool)
        )
    elif case_name == "short_gap":
        data = _input(
            _pulse_axes(1000, _regular_pulses(0.5, 9.8), seed=11),
            np.concatenate((_uniform(500, fs), 10.0 + _uniform(500, fs))),
        )
    elif case_name == "irregular":
        count = 200
        dt = np.tile(np.array([0.002, 0.018]), (count - 1) // 2 + 1)[: count - 1]
        irregular_t = np.concatenate(([0.0], np.cumsum(dt)))
        data = _input(_pulse_axes(count, np.empty(0)), irregular_t)
    elif case_name == "all_interrupted":
        data = _input(
            _pulse_axes(n, _regular_pulses(0.5, 19.5), seed=12),
            timestamps,
            interruptions=(SensorInterruption(-1.0, 25.0, "paused"),),
        )
    else:  # pragma: no cover - parametrization guard
        raise AssertionError(case_name)

    result = SCGEngine(scg_config).process(data)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is expected_reason
    assert result.quality_category is expected_quality
    if expected_quality is QualityCategory.UNRATED:
        assert result.quality_score is None
    assert result.experimental_only is True
    assert json.loads(json.dumps(result.to_dict())) == result.to_dict()


def test_global_missing_limit_withholds_estimate_but_keeps_quality_score(
    scg_config: SCGConfig,
):
    n = 3000
    timestamps = _uniform(n)
    xyz = _pulse_axes(
        n, _regular_pulses(0.5, timestamps[-1] - 0.2), seed=8
    )
    missing = np.zeros(n, dtype=bool)
    missing[1200:1600] = True
    xyz[missing, :] = np.nan
    result = SCGEngine(scg_config).process(
        _input(xyz, timestamps, missing_mask=missing)
    )
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.MISSING_SAMPLES
    assert result.heart_rate_bpm is None
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.quality_score is not None
    assert result.diagnostics["quality"]["global_missing_rejection"] is True
    assert result.diagnostics["preprocessing"]["diagnostics"]["missing_fraction_exceeded"] is True


def test_motion_rejection_global_limit_returns_motion_artifact(
    scg_config: SCGConfig,
):
    n = 4000
    fs = 100.0
    t = np.arange(n, dtype=np.float64) / fs
    xyz = 0.15 * _pulse_axes(
        n, _regular_pulses(0.5, t[-1] - 0.2), seed=4, noise=0.002
    )
    burst = (t >= 10.0) & (t <= 22.0)
    xyz[burst, :] += 5.0 * np.column_stack(
        (
            np.sin(2.0 * np.pi * 3.0 * t[burst]),
            np.cos(2.0 * np.pi * 3.0 * t[burst]),
            np.sin(2.0 * np.pi * 2.0 * t[burst]),
        )
    )
    result = SCGEngine(scg_config).process(_input(xyz, _uniform(n, fs)))
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.MOTION_ARTIFACT
    assert result.heart_rate_bpm is None
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.quality_score is not None
    assert result.diagnostics["quality"]["global_motion_rejection"] is True


def test_custom_min_duration_boundary_accepts_exact_and_rejects_below(
    scg_config: SCGConfig,
):
    config = replace(
        scg_config,
        timing=replace(scg_config.timing, min_segment_duration_s=1.0),
    )
    # Exactly 1.0 s of elapsed recorded timestamps: 101 samples at 100 Hz.
    t = _uniform(101)
    base = 0.25 * np.sin(2.0 * np.pi * 1.2 * t) + 0.15 * np.sin(
        2.0 * np.pi * 5.0 * t
    )
    steady_axes = np.column_stack((base, 0.7 * base, 0.4 * base))
    accepted = SCGEngine(config).process(_input(steady_axes, t))
    assert accepted.estimate_status is EstimateStatus.UNAVAILABLE
    # It is long enough for preprocessing, so the unavailable reason is not
    # insufficient_data at the preprocessing stage.
    assert accepted.diagnostics["preprocessing"]["failure_reason"] is None
    assert accepted.reason_code is not None

    rejected = SCGEngine(config).process(
        _input(
            steady_axes[:100],
            t[:100],
        )
    )
    assert rejected.reason_code is UnavailableReason.INSUFFICIENT_DATA
    assert rejected.diagnostics["preprocessing"]["failure_reason"] == "insufficient_data"


def test_invalid_engine_arguments_are_rejected(scg_config: SCGConfig):
    with pytest.raises(TypeError, match="SCGConfig"):
        SCGEngine(object())  # type: ignore[arg-type]
    engine = SCGEngine(scg_config)
    with pytest.raises(TypeError, match="SCGInput"):
        engine.process(object())  # type: ignore[arg-type]
    valid = _input(
        _pulse_axes(1200, _regular_pulses(0.5, 11.8), seed=15),
        _uniform(1200),
    )
    with pytest.raises(ValueError, match="now_s"):
        engine.process(valid, now_s=float("nan"))
    with pytest.raises(ValueError, match="now_s"):
        engine.process(valid, now_s=True)


def test_defensive_processing_error_is_returned_as_unavailable_contract_result(
    scg_config: SCGConfig, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated internal failure")

    monkeypatch.setattr("cardion_research.scg.engine.preprocess_scg", _boom)
    data = _input(_pulse_axes(200, np.empty(0)), _uniform(200))
    result = SCGEngine(scg_config).process(data)
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.PROCESSING_ERROR
    assert result.quality_category is QualityCategory.UNRATED
    assert result.quality_score is None
    assert result.diagnostics["stages_completed"] == ["input_validation"]
    assert result.diagnostics["error_type"] == "RuntimeError"
    assert result.diagnostics["error_message"] == "simulated internal failure"
    assert result.experimental_only is True
