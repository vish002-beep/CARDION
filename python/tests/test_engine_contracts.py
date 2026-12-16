"""Contract tests for the modality-neutral engine result.

These tests verify software invariants only. They make no claim about
heart-rate accuracy or clinical meaning.
"""

from __future__ import annotations

import json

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
    contract_field_names,
)


def _estimate(**overrides):
    values = {
        "modality": Modality.SCG,
        "processing_mode": ProcessingMode.CAUSAL_LIVE,
        "heart_rate_bpm": 72.0,
        "quality_category": QualityCategory.GOOD,
        "quality_score": 0.9,
        "measurement_timestamp_s": 12.5,
        "analyzed_duration_s": 30.0,
        "analyzed_sample_count": 3000,
        "diagnostics": {"candidate_count": 36},
    }
    values.update(overrides)
    return EngineResult.experimental_estimate(**values)


def _unavailable(**overrides):
    values = {
        "modality": Modality.SCG,
        "processing_mode": ProcessingMode.CAUSAL_LIVE,
        "reason_code": UnavailableReason.INSUFFICIENT_DATA,
    }
    values.update(overrides)
    return EngineResult.unavailable(**values)


def test_experimental_estimate_contract_and_serialization():
    result = _estimate(
        diagnostics={
            "candidate_count": 36,
            "processing_mode": ProcessingMode.CAUSAL_LIVE,
            "numpy_value": np.float64(1.5),
            "numpy_array": np.array([1, 2]),
        }
    )
    assert result.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE
    assert result.heart_rate_bpm == 72.0
    assert result.reason_code is None
    assert result.experimental_only is True
    assert result.schema_version == RESULT_SCHEMA_VERSION
    assert result.modality is Modality.SCG
    assert result.processing_mode is ProcessingMode.CAUSAL_LIVE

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
    assert payload["modality"] == "scg"
    assert payload["processing_mode"] == "causal_live"
    assert payload["estimate_status"] == "experimental_estimate"
    assert payload["quality_category"] == "good"
    assert payload["diagnostics"]["processing_mode"] == "causal_live"
    assert payload["diagnostics"]["numpy_value"] == 1.5
    assert payload["diagnostics"]["numpy_array"] == [1, 2]
    assert json.loads(json.dumps(payload)) == payload


def test_unavailable_contract_has_no_value_and_a_reason():
    result = _unavailable(
        reason_code=UnavailableReason.MOTION_ARTIFACT,
        quality_category=QualityCategory.UNUSABLE,
        quality_score=0.1,
        analyzed_duration_s=4.0,
        analyzed_sample_count=400,
    )
    assert result.estimate_status is EstimateStatus.UNAVAILABLE
    assert result.heart_rate_bpm is None
    assert result.reason_code is UnavailableReason.MOTION_ARTIFACT
    assert result.quality_category is QualityCategory.UNUSABLE
    assert result.to_dict()["reason_code"] == "motion_artifact"
    assert result.to_dict()["heart_rate_bpm"] is None
    assert result.experimental_only is True


def test_unavailable_defaults_to_unrated_duration_zero():
    result = _unavailable()
    assert result.quality_category is QualityCategory.UNRATED
    assert result.quality_score is None
    assert result.analyzed_duration_s == 0.0
    assert result.analyzed_sample_count == 0
    assert result.measurement_timestamp_s is None


def test_offline_zero_phase_is_distinct_from_causal_mode():
    causal = _estimate(processing_mode=ProcessingMode.CAUSAL_LIVE)
    offline = _estimate(processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE)
    assert causal.to_dict()["processing_mode"] == "causal_live"
    assert offline.to_dict()["processing_mode"] == "offline_zero_phase"
    assert causal.processing_mode is not offline.processing_mode


@pytest.mark.parametrize("modality", [Modality.SCG, Modality.PPG])
def test_both_modalities_use_same_contract(modality):
    result = _estimate(modality=modality)
    assert result.modality is modality
    assert result.to_dict()["modality"] == modality.value


def test_experimental_marker_cannot_be_disabled():
    with pytest.raises(ValueError, match="experimental_only"):
        EngineResult(
            modality=Modality.SCG,
            processing_mode=ProcessingMode.CAUSAL_LIVE,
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


def test_unavailable_rejects_value_and_requires_reason():
    with pytest.raises(ValueError, match="heart_rate_bpm must be None"):
        EngineResult(
            modality=Modality.SCG,
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            estimate_status=EstimateStatus.UNAVAILABLE,
            heart_rate_bpm=70.0,
            quality_category=QualityCategory.UNRATED,
            quality_score=None,
            measurement_timestamp_s=None,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
            reason_code=UnavailableReason.INSUFFICIENT_DATA,
        )
    with pytest.raises(ValueError, match="require a reason_code"):
        EngineResult(
            modality=Modality.SCG,
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            estimate_status=EstimateStatus.UNAVAILABLE,
            heart_rate_bpm=None,
            quality_category=QualityCategory.UNRATED,
            quality_score=None,
            measurement_timestamp_s=None,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
        )


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("heart_rate_bpm", 0.0, "finite positive"),
        ("heart_rate_bpm", float("nan"), "finite positive"),
        ("heart_rate_bpm", True, "finite positive"),
        ("measurement_timestamp_s", None, "measurement_timestamp_s"),
        ("measurement_timestamp_s", float("inf"), "measurement_timestamp_s"),
        ("analyzed_duration_s", -1.0, "analyzed_duration_s"),
        ("analyzed_duration_s", float("nan"), "analyzed_duration_s"),
        ("analyzed_sample_count", -1, "analyzed_sample_count"),
        ("analyzed_sample_count", True, "analyzed_sample_count"),
    ],
)
def test_experimental_estimate_invariants(field, value, match):
    with pytest.raises(ValueError, match=match):
        _estimate(**{field: value})


def test_estimate_rejects_quality_category_without_score():
    with pytest.raises(ValueError, match="quality_score"):
        _estimate(quality_category=QualityCategory.UNRATED)


def test_estimate_rejects_reason_code():
    with pytest.raises(ValueError, match="reason_code must be None"):
        EngineResult(
            modality=Modality.SCG,
            processing_mode=ProcessingMode.CAUSAL_LIVE,
            estimate_status=EstimateStatus.EXPERIMENTAL_ESTIMATE,
            heart_rate_bpm=70.0,
            quality_category=QualityCategory.GOOD,
            quality_score=0.8,
            measurement_timestamp_s=1.0,
            analyzed_duration_s=10.0,
            analyzed_sample_count=100,
            reason_code=UnavailableReason.SIGNAL_QUALITY,
        )


@pytest.mark.parametrize(
    "category,score",
    [
        (QualityCategory.GOOD, None),
        (QualityCategory.GOOD, -0.01),
        (QualityCategory.GOOD, 1.01),
        (QualityCategory.GOOD, float("nan")),
        (QualityCategory.GOOD, True),
        (QualityCategory.UNRATED, 0.5),
    ],
)
def test_quality_contract_consistency(category, score):
    with pytest.raises(ValueError, match="quality"):
        _unavailable(quality_category=category, quality_score=score)


def test_diagnostics_must_have_string_keys_and_are_read_only():
    with pytest.raises(ValueError, match="mapping with string keys"):
        _unavailable(diagnostics={1: "bad"})
    result = _unavailable(diagnostics={"stage": "input"})
    assert result.diagnostics["stage"] == "input"
    with pytest.raises(TypeError):
        result.diagnostics["stage"] = "changed"  # type: ignore[index]


def test_enums_and_schema_fields_are_stable_strings():
    assert Modality.SCG.value == "scg"
    assert Modality.PPG.value == "ppg"
    assert ProcessingMode.CAUSAL_LIVE.value == "causal_live"
    assert ProcessingMode.OFFLINE_ZERO_PHASE.value == "offline_zero_phase"
    assert EstimateStatus.EXPERIMENTAL_ESTIMATE.value == "experimental_estimate"
    assert EstimateStatus.UNAVAILABLE.value == "unavailable"
    assert QualityCategory.UNRATED.value == "unrated"
    assert UnavailableReason.GAP_OR_INTERRUPTION.value == "gap_or_interruption"
    assert contract_field_names() == (
        "modality",
        "processing_mode",
        "estimate_status",
        "heart_rate_bpm",
        "quality_category",
        "quality_score",
        "measurement_timestamp_s",
        "analyzed_duration_s",
        "analyzed_sample_count",
        "reason_code",
        "diagnostics",
        "schema_version",
        "experimental_only",
    )
