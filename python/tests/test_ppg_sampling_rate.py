"""Tests for timestamp-derived PPG effective sampling rate and variable-FPS propagation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardion_research.engine_contracts import (
    EstimateStatus,
    ProcessingMode,
    UnavailableReason,
)
from cardion_research.ppg import (
    PPGEngine,
    PPGInput,
    PPGInputError,
    PPGInterruption,
    PPGMetadata,
    assess_ppg_quality,
    estimate_ppg,
    estimate_ppg_sampling_rate,
    load_ppg_config,
    preprocess_ppg,
)


_PPG_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"


def _load_causal_ppg_config():
    return load_ppg_config(_PPG_CONFIG_PATH, processing_mode=ProcessingMode.CAUSAL_LIVE)


def _synthetic_ppg(timestamps_s: np.ndarray, bpm: float = 72.0) -> np.ndarray:
    period = 60.0 / bpm
    phase = np.mod(timestamps_s, period) / period
    pulse = np.exp(-0.5 * ((phase - 0.25) / 0.08) ** 2) - 0.25 * np.exp(
        -0.5 * ((phase - 0.55) / 0.14) ** 2
    )
    return 120.0 + 4.0 * pulse


def _input_with_timestamps(
    timestamps_s: np.ndarray,
    signal: np.ndarray,
    *,
    nominal_fs: float = 30.0,
    effective_fs: float | None = None,
    interruptions: tuple[PPGInterruption, ...] = (),
) -> PPGInput:
    return PPGInput(
        timestamps_s=timestamps_s,
        signal=signal,
        metadata=PPGMetadata(
            signal_units="counts",
            nominal_sampling_rate_hz=nominal_fs,
            effective_sampling_rate_hz=effective_fs,
            sensor_name="android.camera2",
            channel="camera_y_mean",
            platform="test",
        ),
        interruptions=interruptions,
    )


@pytest.mark.parametrize("actual_fs", [15.0, 24.0, 60.0])
def test_variable_fps_with_30hz_nominal_estimates_actual_cadence_and_bpm(actual_fs: float):
    config = _load_causal_ppg_config()
    n = int(actual_fs * 20.0) + 1
    timestamps = np.arange(n, dtype=np.float64) / actual_fs
    signal = _synthetic_ppg(timestamps, bpm=90.0)

    est = estimate_ppg_sampling_rate(timestamps)
    assert est.status == "valid"
    assert est.stability_status == "stable"
    assert est.effective_sampling_rate_hz == pytest.approx(actual_fs, rel=1e-6)

    result = PPGEngine(config).process(_input_with_timestamps(timestamps, signal, nominal_fs=30.0))
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == pytest.approx(90.0, abs=1e-6)
    pre_diag = result.diagnostics["preprocessing"]["diagnostics"]
    assert pre_diag["nominal_sampling_rate_hz"] == pytest.approx(30.0)
    assert pre_diag["effective_sampling_rate_hz"] == pytest.approx(actual_fs, rel=1e-6)
    assert result.diagnostics["estimation"]["effective_sampling_rate_hz"] == pytest.approx(
        actual_fs, rel=1e-6
    )


def test_rate_change_across_blocks_is_rejected_with_irregular_sampling():
    config = _load_causal_ppg_config()
    t1 = np.arange(150, dtype=np.float64) / 30.0
    t2 = t1[-1] + np.arange(1, 151, dtype=np.float64) / 15.0
    timestamps = np.concatenate((t1, t2))
    signal = _synthetic_ppg(timestamps, bpm=68.0)

    est = estimate_ppg_sampling_rate(timestamps)
    assert est.status == "unstable"
    assert est.stability_status == "rate_change"
    assert est.rate_change_detected is True

    result = PPGEngine(config).process(_input_with_timestamps(timestamps, signal))
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.reason_code is UnavailableReason.IRREGULAR_SAMPLING


def test_metadata_effective_rate_mismatch_fails_validation():
    config = _load_causal_ppg_config()
    timestamps = np.arange(600, dtype=np.float64) / 24.0
    signal = _synthetic_ppg(timestamps)
    data = _input_with_timestamps(timestamps, signal, nominal_fs=30.0, effective_fs=30.0)
    pre = preprocess_ppg(data, config)
    assert pre.failure_reason is UnavailableReason.INVALID_INPUT
    assert "effective_sampling_rate_mismatch" in (pre.failure_detail or "")


def test_metadata_rejects_non_positive_effective_rate():
    with pytest.raises(PPGInputError):
        PPGMetadata(
            signal_units="counts",
            nominal_sampling_rate_hz=30.0,
            effective_sampling_rate_hz=0.0,
        )


def test_gaps_and_interruptions_excluded_from_rate_estimation():
    t1 = np.arange(100, dtype=np.float64) / 24.0
    t2 = t1[-1] + 5.0 + np.arange(100, dtype=np.float64) / 24.0
    timestamps = np.concatenate((t1, t2))
    est = estimate_ppg_sampling_rate(
        timestamps,
        interruptions=(PPGInterruption(t1[-1] + 0.5, t1[-1] + 4.5, "pause"),),
    )
    assert est.status == "valid"
    assert est.effective_sampling_rate_hz == pytest.approx(24.0, rel=1e-6)
    assert est.n_interruption_related_intervals == 1


def test_quality_and_estimation_require_effective_rate_when_segments_exist():
    config = _load_causal_ppg_config()
    timestamps = np.arange(600, dtype=np.float64) / 24.0
    data = _input_with_timestamps(timestamps, _synthetic_ppg(timestamps))
    pre = preprocess_ppg(data, config)
    qual = assess_ppg_quality(pre, config)
    bad_diag = dict(pre.diagnostics)
    bad_diag["effective_sampling_rate_hz"] = None
    bad_pre = type(pre)(
        processing_mode=pre.processing_mode,
        config_digest=pre.config_digest,
        segments=pre.segments,
        skipped_segments=pre.skipped_segments,
        diagnostics=bad_diag,
        failure_reason=None,
        failure_detail=None,
    )
    with pytest.raises(ValueError, match="effective sampling rate"):
        assess_ppg_quality(bad_pre, config)
    with pytest.raises(ValueError, match="effective sampling rate"):
        estimate_ppg(bad_pre, qual, config)
