"""Quality flags and dispositions.

The point of these tests is that a flag never hides a measurement, and that no
recording is ever excluded without a written reason.
"""

from __future__ import annotations

import pytest

from cardion_research.config import QCConfig
from cardion_research.qc.flags import (
    FLAGS,
    QCMeasurements,
    describe,
    disposition,
    evaluate,
    severity_max,
)


def measurements(**overrides) -> QCMeasurements:
    baseline = dict(
        n_samples=9990,
        duration_s=100.0,
        fs_median_hz=100.0,
        fs_slope_hz=100.0,
        fs_window_cv=0.001,
        jitter_cv=0.01,
        n_nonmonotonic=0,
        n_duplicate_timestamps=0,
        gap_count=0,
        duplicate_sample_frac=0.0,
        longest_flat_run=0,
        flatline_axis_count=0,
        clip_fraction=0.0,
        clip_count=0,
        quant_step_min=0.001,
        has_uncal=True,
        has_recording_metadata=True,
        has_general_metadata=True,
    )
    baseline.update(overrides)
    return QCMeasurements(**baseline)


QC = QCConfig()


def test_clean_recording_has_no_flags():
    assert evaluate(measurements(), QC) == []


def test_gap_flag():
    flags = evaluate(measurements(gap_count=2), QC)
    assert "GAP_DETECTED" in flags


def test_short_recording_and_unanalyzable_are_distinct():
    short = evaluate(measurements(duration_s=20.0), QC)
    assert "SHORT_RECORDING" in short
    assert "TOO_SHORT_TO_ANALYZE" not in short

    too_short = evaluate(measurements(duration_s=5.0), QC)
    assert "SHORT_RECORDING" in too_short
    assert "TOO_SHORT_TO_ANALYZE" in too_short


def test_cap_flag_uses_configured_count():
    assert "TRUNCATED_AT_CAP" in evaluate(measurements(n_samples=QC.cap_sample_count), QC)
    assert "TRUNCATED_AT_CAP" not in evaluate(measurements(n_samples=QC.cap_sample_count - 1), QC)


def test_duplicated_samples_threshold():
    assert "DUPLICATED_SAMPLES" not in evaluate(measurements(duplicate_sample_frac=0.2), QC)
    assert "DUPLICATED_SAMPLES" in evaluate(measurements(duplicate_sample_frac=0.5), QC)


def test_flatline_requires_all_three_axes():
    partial = evaluate(measurements(flatline_axis_count=1), QC)
    assert "FLAT_PARTIAL" in partial
    assert "FLATLINE" not in partial

    total = evaluate(measurements(flatline_axis_count=3), QC)
    assert "FLATLINE" in total


def test_flatline_run_uses_fraction_of_recording():
    assert "FLATLINE_RUN" in evaluate(measurements(longest_flat_run=2000), QC)
    assert "FLATLINE_RUN" not in evaluate(measurements(longest_flat_run=100), QC)


def test_clipping_needs_both_count_and_fraction():
    assert "CLIPPING_SUSPECTED" in evaluate(measurements(clip_count=100, clip_fraction=0.01), QC)
    assert "CLIPPING_SUSPECTED" not in evaluate(measurements(clip_count=2, clip_fraction=0.0002), QC)


def test_rate_instability_and_slope_mismatch():
    assert "RATE_UNSTABLE" in evaluate(measurements(fs_window_cv=0.2), QC)
    assert "RATE_MISMATCH_SLOPE" in evaluate(measurements(fs_slope_hz=90.0, fs_median_hz=100.0), QC)
    assert "RATE_MISMATCH_SLOPE" not in evaluate(measurements(fs_slope_hz=100.2, fs_median_hz=100.0), QC)


def test_missing_files_are_flagged():
    flags = evaluate(measurements(has_uncal=False, has_general_metadata=False), QC)
    assert "MISSING_RAW_FILE" in flags
    assert "MISSING_GENERAL_METADATA" in flags


def test_severity_max_prefers_worst():
    assert severity_max([]) == "none"
    assert severity_max(["TRUNCATED_AT_CAP"]) == "info"
    assert severity_max(["HIGH_JITTER", "GAP_DETECTED"]) == "major"
    assert severity_max(["GAP_DETECTED", "NON_MONOTONIC_TIME"]) == "critical"


def test_disposition_is_analyzed_when_clean():
    state, reason = disposition([])
    assert state == "analyzed"
    assert reason is None


def test_disposition_keeps_flagged_recordings():
    state, reason = disposition(["GAP_DETECTED", "SHORT_RECORDING"])
    assert state == "analyzed_with_flags"
    assert reason is None


def test_disposition_always_states_a_reason():
    for name, spec in FLAGS.items():
        if not spec.forces_exclusion:
            continue
        state, reason = disposition([name])
        assert state == "excluded"
        assert reason is not None and name in reason


def test_every_flag_has_a_description():
    for name, spec in FLAGS.items():
        assert spec.description.strip(), name
        assert spec.severity in {"info", "minor", "major", "critical"}, name


def test_describe_rejects_unknown_flag():
    with pytest.raises(KeyError):
        describe("NOT_A_FLAG")


def test_flags_are_deduplicated_and_sorted():
    flags = evaluate(measurements(gap_count=1, n_duplicate_timestamps=1), QC)
    assert flags == sorted(set(flags))
