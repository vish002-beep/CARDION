"""Timestamp-aware segmentation, timing, and rate definition."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cardion_research.analysis.recording import run_single, timestamp_segments
from cardion_research.dsp.peaks import detect_peaks_adaptive
from cardion_research.io.csv_reader import read_signal_csv

from .conftest import synthetic_scg, uniform_timestamps, write_scg_csv


def _gap_data(tmp_path: Path, config, fs: float = 100.0, duration_s: float = 60.0):
    xyz = synthetic_scg(fs_hz=fs, duration_s=duration_s, rate_hz=1.2, noise=0.01, seed=5)
    time_ns = uniform_timestamps(xyz.shape[0], fs).copy()
    # Insert a 6 s dropout at the midpoint. For the 60 s case this is t = 30 s,
    # matching the scale of the large real dropout.
    gap_index = xyz.shape[0] // 2
    time_ns[gap_index:] += int(round(6.0e9))
    path = write_scg_csv(tmp_path / "scg.csv", xyz, time_ns)
    data = read_signal_csv(path, config.base.required_columns)
    return data, xyz, time_ns


def test_gap_recording_is_split_into_independent_segments(tmp_path: Path, config, monkeypatch):
    import cardion_research.analysis.recording as recording_module

    data, xyz, time_ns = _gap_data(tmp_path, config)
    seen_segment_lengths: list[int] = []
    real_preprocess = recording_module._preprocess_variant

    def recording_preprocess(x, fs_hz, variant, dsp):
        seen_segment_lengths.append(int(x.size))
        return real_preprocess(x, fs_hz, variant, dsp)

    monkeypatch.setattr(recording_module, "_preprocess_variant", recording_preprocess)

    outcome = run_single(
        data,
        100.0,
        config.run("V2_bandpass@mag"),
        config.dsp,
        qc=config.qc,
    )

    assert outcome.status == "ok"
    # The filter must be applied to each contiguous segment, never to the concatenated array.
    assert seen_segment_lengths == [3000, xyz.shape[0] - 3000]
    assert outcome.notes["n_gap_segments"] == 2
    assert outcome.notes["n_analyzed_segments"] == 2
    assert outcome.n_samples_analyzed == xyz.shape[0]

    elapsed = (time_ns - time_ns[0]).astype(np.float64) / 1e9
    expected_duration = (elapsed[2999] - elapsed[0]) + (elapsed[-1] - elapsed[3000])
    assert outcome.analyzed_duration_s == pytest.approx(expected_duration)

    peaks = outcome.peaks
    assert peaks is not None
    assert peaks.n > 50
    # Intervals are formed only inside a segment; no cross-gap interval exists.
    assert peaks.intervals_s.size == peaks.n - 2  # two segments, one fewer interval in each
    assert float(np.max(peaks.intervals_s)) < 2.0
    # The peak after the dropout must carry its recorded timestamp, not index/fs.
    assert float(np.max(peaks.times_s)) > 60.0
    assert np.allclose(peaks.times_s, elapsed[peaks.indices])


def test_motion_variant_selection_is_independent_per_gap_segment(
    tmp_path: Path, config, monkeypatch
):
    import cardion_research.analysis.recording as recording_module

    data, xyz, _ = _gap_data(tmp_path, config)
    seen_lengths: list[int] = []
    real_reject = recording_module.reject_and_select

    def recording_reject(segment_xyz, fs_hz, **kwargs):
        seen_lengths.append(int(segment_xyz.shape[0]))
        return real_reject(segment_xyz, fs_hz, **kwargs)

    monkeypatch.setattr(recording_module, "reject_and_select", recording_reject)
    outcome = run_single(
        data,
        100.0,
        config.run("V6_motion@mag"),
        config.dsp,
        qc=config.qc,
    )

    assert seen_lengths == [3000, xyz.shape[0] - 3000]
    assert outcome.status == "ok"
    assert outcome.notes["n_valid_segments"] == 2
    assert outcome.notes["segment_stop_sample"] <= 3000 or outcome.notes["segment_start_sample"] >= 3000
    assert outcome.notes["n_analyzed_segments"] == 1
    assert outcome.analyzed_duration_s < 30.0
    assert outcome.peaks is not None
    assert float(np.max(outcome.peaks.times_s)) < 30.0


def test_candidate_rate_is_peaks_per_analysed_minute(tmp_path: Path, config):
    data, _, _ = _gap_data(tmp_path, config, duration_s=30.0)
    outcome = run_single(
        data,
        100.0,
        config.run("V0_raw@mag"),
        config.dsp,
        qc=config.qc,
    )
    assert outcome.status == "ok"
    assert outcome.peaks is not None
    expected = outcome.peaks.n * 60.0 / outcome.analyzed_duration_s
    assert outcome.peaks.candidate_rate_per_min == pytest.approx(expected)
    assert outcome.peaks.analyzed_duration_s == pytest.approx(outcome.analyzed_duration_s)
    # The definition uses the analysed span, not first-to-last peak span.
    if outcome.peaks.n >= 2:
        span_based = outcome.peaks.n * 60.0 / float(
            outcome.peaks.times_s[-1] - outcome.peaks.times_s[0]
        )
        assert outcome.peaks.candidate_rate_per_min != pytest.approx(span_based, rel=1e-9)


def test_peak_times_use_recorded_time_axis():
    fs = 100.0
    x = synthetic_scg(fs_hz=fs, duration_s=30.0, noise=0.01, seed=7)[:, 0]
    # Timestamps with a known non-index mapping: a clock rate offset.
    time_axis = np.arange(x.size, dtype=np.float64) / fs * 1.05
    result = detect_peaks_adaptive(x, fs, time_axis_s=time_axis)
    assert result.n > 20
    assert np.allclose(result.times_s, time_axis[result.indices])
    assert not np.allclose(result.times_s, result.indices / fs)
    assert result.analyzed_duration_s == pytest.approx(time_axis[-1] - time_axis[0])
    assert result.candidate_rate_per_min == pytest.approx(
        result.n * 60.0 / (time_axis[-1] - time_axis[0])
    )
    assert np.allclose(result.intervals_s, np.diff(time_axis[result.indices]))


def test_timestamp_validation_rejects_invalid_or_missing_values(tmp_path: Path, config):
    xyz = synthetic_scg(fs_hz=100.0, duration_s=10.0, seed=2)
    base_path = write_scg_csv(tmp_path / "scg.csv", xyz, uniform_timestamps(xyz.shape[0], 100.0))
    data = read_signal_csv(base_path, config.base.required_columns)
    spec = config.run("V0_raw@mag")

    cases = {
        "non_finite": replace(
            data, seconds_elapsed=np.where(np.arange(data.n) == 5, np.nan, data.seconds_elapsed)
        ),
        "duplicate_timestamps": replace(
            data,
            time_ns=np.where(np.arange(data.n) == 10, data.time_ns[9], data.time_ns),
        ),
        "non_monotonic": replace(
            data,
            time_ns=np.where(np.arange(data.n) == 10, data.time_ns[9] - 1, data.time_ns),
        ),
        "length_mismatch": replace(data, seconds_elapsed=data.seconds_elapsed[:-1]),
    }
    for reason, broken in cases.items():
        outcome = run_single(broken, 100.0, spec, config.dsp, qc=config.qc)
        assert outcome.status == "skipped"
        assert outcome.skip_reason == f"invalid_timestamps:{reason}"

    # Also reject a non-monotonic seconds_elapsed column even when time is valid.
    broken_elapsed = data.seconds_elapsed.copy()
    broken_elapsed[10] = broken_elapsed[9] - 0.01
    outcome = run_single(
        replace(data, seconds_elapsed=broken_elapsed), 100.0, spec, config.dsp, qc=config.qc
    )
    assert outcome.status == "skipped"
    assert outcome.skip_reason == "invalid_timestamps:non_monotonic"


def test_timestamp_segments_reports_too_few_timestamps(config):
    xyz = synthetic_scg(fs_hz=100.0, duration_s=10.0, seed=3)
    # Build the one-sample SignalData directly; run_single rejects it as too short
    # before timestamp validation, so exercise timestamp_segments itself.
    from cardion_research.analysis.recording import TimestampError
    from cardion_research.io.csv_reader import SignalData

    single = SignalData(
        time_ns=np.array([1_700_000_000_000_000_000], dtype=np.int64),
        seconds_elapsed=np.array([0.0]),
        x=xyz[:1, 0],
        y=xyz[:1, 1],
        z=xyz[:1, 2],
        columns=("time", "seconds_elapsed", "x", "y", "z"),
    )
    with pytest.raises(TimestampError, match="too_few_timestamps"):
        timestamp_segments(single, 100.0, config.qc)
