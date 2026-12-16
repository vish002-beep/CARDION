"""PPG engine configuration loading and validation tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from cardion_research.engine_contracts import ProcessingMode
from cardion_research.ppg.config import PPGConfigError, load_ppg_config


@pytest.fixture
def ppg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_ppg.yaml"


@pytest.fixture
def raw_config(ppg_config_path: Path) -> dict:
    return yaml.safe_load(ppg_config_path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "ppg_config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_loads_explicit_ppg_configuration(ppg_config_path: Path):
    config = load_ppg_config(ppg_config_path)
    assert config.schema_version == "1.0"
    assert config.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert config.filters.order == 4
    assert config.filters.band_low_hz == 0.5
    assert config.filters.band_high_hz == 4.0
    assert config.timing.gap_rel_factor == 3.0
    assert config.timing.gap_abs_floor_s == 0.10
    assert config.timing.min_segment_duration_s == 10.0
    assert config.timing.max_interval_deviation_ratio == 0.25
    assert config.missing_data.max_missing_fraction == 0.10
    assert config.missing_data.max_contiguous_missing_s == 0.50
    assert config.artifact.window_s == 1.0
    assert config.artifact.factor == 3.0
    assert config.quality.flatline_std == pytest.approx(1.0e-9)
    assert config.quality.max_clipped_fraction == 0.02
    assert config.quality.min_clipped_run_samples == 4
    assert config.quality.max_artifact_fraction == 0.25
    assert config.quality.min_quality_score == 0.35
    assert config.quality.fair_min_score == 0.55
    assert config.quality.good_min_score == 0.75
    assert config.quality.noise_flatness_threshold == 0.50
    assert config.quality.noise_flatness_ceiling == 0.80
    assert config.estimation.min_bpm == 40.0
    assert config.estimation.max_bpm == 200.0
    assert config.estimation.min_interval_count == 3
    assert config.estimation.max_interval_cv == 0.20
    assert config.estimation.stale_after_s == 5.0
    assert config.estimation.min_prominence_ratio == 0.25
    assert config.estimation.min_height_ratio == 0.20
    assert config.estimation.polarity == "auto"


def test_processing_mode_override_and_digest_are_explicit(
    ppg_config_path: Path,
):
    causal = load_ppg_config(ppg_config_path)
    offline = load_ppg_config(
        ppg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    offline_from_string = load_ppg_config(
        ppg_config_path, processing_mode="offline_zero_phase"
    )
    assert causal.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert offline_from_string == offline
    assert causal.digest() == load_ppg_config(ppg_config_path).digest()
    assert causal.digest() != offline.digest()
    assert len(causal.digest()) == 64
    assert causal.digest() != causal.to_dict().__str__()


def test_config_to_dict_is_json_serializable(ppg_config_path: Path):
    config = load_ppg_config(ppg_config_path)
    payload = config.to_dict()
    assert payload["processing_mode"] == "causal_live"
    assert payload["processing_mode"] == "causal_live"
    assert json.loads(json.dumps(payload)) == payload
    assert payload["filters"]["band_high_hz"] == 4.0
    assert payload["estimation"]["polarity"] == "auto"


def test_missing_file_empty_file_and_non_mapping_are_rejected(tmp_path: Path):
    with pytest.raises(PPGConfigError, match="not found"):
        load_ppg_config(tmp_path / "missing.yaml")

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(PPGConfigError, match="empty"):
        load_ppg_config(empty)

    list_file = tmp_path / "list.yaml"
    list_file.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(PPGConfigError, match="mapping"):
        load_ppg_config(list_file)


def test_duplicate_yaml_keys_are_rejected(tmp_path: Path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        "schema_version: '1.0'\n"
        "processing:\n"
        "  mode: causal_live\n"
        "  mode: offline_zero_phase\n",
        encoding="utf-8",
    )
    with pytest.raises(PPGConfigError, match="duplicate configuration key"):
        load_ppg_config(path)


def test_invalid_yaml_syntax_raises_config_error(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("processing: [unclosed\n", encoding="utf-8")
    with pytest.raises(PPGConfigError, match="could not read configuration"):
        load_ppg_config(path)


def test_missing_sections_and_unknown_keys_are_rejected(
    tmp_path: Path, raw_config: dict
):
    data = copy.deepcopy(raw_config)
    data["processing"] = {}
    with pytest.raises(PPGConfigError, match="processing.mode is required"):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    del data["filters"]
    with pytest.raises(PPGConfigError, match="missing required section: filters"):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    data["filters"] = []
    with pytest.raises(PPGConfigError, match="section filters must be a mapping"):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    data["unexpected"] = 1
    with pytest.raises(PPGConfigError, match="unknown keys in root"):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    data["filters"]["unexpected"] = 1
    with pytest.raises(PPGConfigError, match="unknown keys in filters"):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    del data["filters"]["order"]
    with pytest.raises(PPGConfigError, match="missing keys in filters"):
        load_ppg_config(_write(tmp_path, data))


def test_ignored_documentation_keys_are_allowed(tmp_path: Path, raw_config: dict):
    data = copy.deepcopy(raw_config)
    data["notes"] = "documentation"
    data["filters"]["rationale"] = "exploratory"
    config = load_ppg_config(_write(tmp_path, data))
    assert config.filters.order == 4


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda d: d.update({"schema_version": ""}), "schema_version"),
        (lambda d: d["processing"].update({"mode": "streaming"}), "processing.mode"),
        (lambda d: d["filters"].update({"order": 0}), "filters.order"),
        (lambda d: d["filters"].update({"order": True}), "filters.order"),
        (lambda d: d["filters"].update({"band_low_hz": 0}), "filters.band_low_hz"),
        (lambda d: d["filters"].update({"band_high_hz": 0.5}), "band_high_hz"),
        (lambda d: d["filters"].update({"band_high_hz": float("nan")}), "band_high_hz"),
        (lambda d: d["timing"].update({"gap_rel_factor": 0}), "timing.gap_rel_factor"),
        (lambda d: d["timing"].update({"gap_abs_floor_s": -1}), "timing.gap_abs_floor_s"),
        (lambda d: d["timing"].update({"min_segment_duration_s": 0}), "timing.min_segment_duration_s"),
        (lambda d: d["timing"].update({"max_interval_deviation_ratio": 1.0}), "max_interval_deviation_ratio"),
        (lambda d: d["timing"].update({"max_interval_deviation_ratio": 0}), "max_interval_deviation_ratio"),
        (lambda d: d["missing_data"].update({"max_missing_fraction": 1.5}), "max_missing_fraction"),
        (lambda d: d["missing_data"].update({"max_missing_fraction": -0.1}), "max_missing_fraction"),
        (lambda d: d["missing_data"].update({"max_contiguous_missing_s": -1}), "max_contiguous_missing_s"),
        (lambda d: d["artifact"].update({"window_s": 0}), "artifact.window_s"),
        (lambda d: d["artifact"].update({"factor": 0}), "artifact.factor"),
        (lambda d: d["quality"].update({"flatline_std": 0}), "flatline_std"),
        (lambda d: d["quality"].update({"max_clipped_fraction": 2.0}), "max_clipped_fraction"),
        (lambda d: d["quality"].update({"min_clipped_run_samples": 0}), "min_clipped_run_samples"),
        (lambda d: d["quality"].update({"min_clipped_run_samples": 2.5}), "min_clipped_run_samples"),
        (lambda d: d["quality"].update({"max_artifact_fraction": -0.1}), "max_artifact_fraction"),
        (lambda d: d["quality"].update({"fair_min_score": 0.30}), "min_quality_score <= fair_min_score"),
        (lambda d: d["quality"].update({"good_min_score": 0.50}), "fair_min_score <= good_min_score"),
        (lambda d: d["quality"].update({"noise_flatness_threshold": 1.0}), "noise_flatness_threshold"),
        (lambda d: d["quality"].update({"noise_flatness_ceiling": 0.0}), "noise_flatness_ceiling"),
        (lambda d: d["quality"].update({"noise_flatness_ceiling": 0.45}), "must exceed noise_flatness_threshold"),
        (lambda d: d["estimation"].update({"min_bpm": 0}), "min_bpm"),
        (lambda d: d["estimation"].update({"max_bpm": 40.0}), "max_bpm must exceed min_bpm"),
        (lambda d: d["estimation"].update({"min_interval_count": 0}), "min_interval_count"),
        (lambda d: d["estimation"].update({"min_interval_count": True}), "min_interval_count"),
        (lambda d: d["estimation"].update({"max_interval_cv": 0}), "max_interval_cv"),
        (lambda d: d["estimation"].update({"stale_after_s": 0}), "stale_after_s"),
        (lambda d: d["estimation"].update({"min_prominence_ratio": 0.0}), "min_prominence_ratio"),
        (lambda d: d["estimation"].update({"min_height_ratio": 1.5}), "min_height_ratio"),
        (lambda d: d["estimation"].update({"polarity": "unknown"}), "polarity"),
        (lambda d: d["estimation"].update({"polarity": 1}), "polarity"),
    ],
)
def test_invalid_configuration_values_are_rejected(
    tmp_path: Path, raw_config: dict, mutate, message: str
):
    data = copy.deepcopy(raw_config)
    mutate(data)
    with pytest.raises(PPGConfigError) as excinfo:
        load_ppg_config(_write(tmp_path, data))
    assert message in str(excinfo.value)


def test_wrong_config_value_types_are_rejected(tmp_path: Path, raw_config: dict):
    data = copy.deepcopy(raw_config)
    data["filters"]["order"] = "four"
    with pytest.raises(PPGConfigError):
        load_ppg_config(_write(tmp_path, data))

    data = copy.deepcopy(raw_config)
    data["artifact"]["factor"] = "three"
    with pytest.raises(PPGConfigError):
        load_ppg_config(_write(tmp_path, data))
