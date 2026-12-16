"""Synthetic Phase 2 benchmark runner tests.

These tests verify the benchmark harness shape and software outcomes only. They
do not evaluate clinical accuracy or heartbeat-detection validity.
"""

from __future__ import annotations

import json
from pathlib import Path

from cardion_research.scg.benchmark import (
    default_scg_config_path,
    run_scg_synthetic_benchmark,
)
from cardion_research.scg.config import load_scg_config


def test_scg_synthetic_benchmark_reports_explicit_software_outcomes_and_timings():
    config = load_scg_config(default_scg_config_path())
    assert default_scg_config_path() == (
        Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    )
    report = run_scg_synthetic_benchmark(config)
    assert report["modality"] == "scg"
    assert report["benchmark_kind"] == "synthetic_software_behaviour_and_runtime"
    assert report["clinical_accuracy_evaluated"] is False
    assert report["labels_available"] is False
    assert "No clinical accuracy" in report["note"]
    assert report["processing_mode"] == "causal_live"
    assert report["config_digest"] == config.digest()
    assert report["n_cases"] == len(report["cases"]) == 8
    assert report["total_elapsed_s"] >= 0.0
    assert json.loads(json.dumps(report)) == report

    by_name = {case["name"]: case for case in report["cases"]}
    clean = by_name["clean_regular_pulses_72bpm"]
    assert clean["estimate_status"] == "experimental_estimate"
    assert clean["simulated_pulse_rate_bpm"] == 72.0
    assert abs(clean["heart_rate_bpm"] - 72.0) < 5.0
    assert clean["reason_code"] is None
    assert clean["quality_category"] == "good"
    assert clean["elapsed_s"] >= 0.0

    gapped = by_name["timestamp_gap_two_segments"]
    assert gapped["estimate_status"] == "experimental_estimate"
    assert gapped["reason_code"] is None
    assert abs(gapped["heart_rate_bpm"] - 72.0) < 6.0

    interrupted = by_name["explicit_interruption"]
    assert interrupted["estimate_status"] == "experimental_estimate"
    assert interrupted["reason_code"] is None

    assert by_name["white_noise"]["reason_code"] == "noise"
    assert by_name["white_noise"]["heart_rate_bpm"] is None
    assert by_name["flatline"]["reason_code"] == "flatline"
    assert by_name["saturated"]["reason_code"] == "saturation"
    assert by_name["missing_burst"]["reason_code"] == "missing_samples"
    assert by_name["short_recording"]["reason_code"] == "insufficient_data"


def test_scg_benchmark_type_is_validated():
    import pytest

    with pytest.raises(TypeError, match="SCGConfig"):
        run_scg_synthetic_benchmark(object())  # type: ignore[arg-type]


def test_ppg_synthetic_benchmark_reports_explicit_software_outcomes_and_timings():
    import pytest

    from cardion_research.ppg.benchmark import (
        default_ppg_config_path,
        run_ppg_synthetic_benchmark,
    )
    from cardion_research.ppg.config import load_ppg_config

    config = load_ppg_config(default_ppg_config_path())
    assert default_ppg_config_path() == (
        Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"
    )
    report = run_ppg_synthetic_benchmark(config)
    assert report["modality"] == "ppg"
    assert report["benchmark_kind"] == "synthetic_software_behaviour_and_runtime"
    assert report["clinical_accuracy_evaluated"] is False
    assert report["labels_available"] is False
    assert "No clinical accuracy" in report["note"]
    assert report["processing_mode"] == "causal_live"
    assert report["config_digest"] == config.digest()
    assert report["n_cases"] == len(report["cases"]) == 10
    assert report["total_elapsed_s"] >= 0.0
    assert json.loads(json.dumps(report)) == report

    by_name = {case["name"]: case for case in report["cases"]}
    for name in (
        "clean_regular_pulse_72bpm",
        "inverted_polarity_72bpm",
        "timestamp_gap_two_segments",
        "explicit_interruption",
    ):
        case = by_name[name]
        assert case["estimate_status"] == "experimental_estimate"
        assert case["simulated_pulse_rate_bpm"] == 72.0
        assert abs(case["heart_rate_bpm"] - 72.0) < 6.0
        assert case["reason_code"] is None
        assert case["quality_category"] == "good"
        assert case["elapsed_s"] >= 0.0

    artifact = by_name["artifact_burst"]
    assert artifact["estimate_status"] == "experimental_estimate"
    assert artifact["reason_code"] is None
    assert 0.0 < artifact["quality_score"] < 1.0

    assert by_name["white_noise"]["reason_code"] == "noise"
    assert by_name["white_noise"]["heart_rate_bpm"] is None
    assert by_name["flatline"]["reason_code"] == "flatline"
    assert by_name["rail_saturation"]["reason_code"] == "saturation"
    assert by_name["missing_burst"]["reason_code"] == "missing_samples"
    assert by_name["short_recording"]["reason_code"] == "insufficient_data"

    with pytest.raises(TypeError, match="PPGConfig"):
        run_ppg_synthetic_benchmark(object())  # type: ignore[arg-type]
