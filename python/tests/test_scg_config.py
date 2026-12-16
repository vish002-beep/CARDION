"""SCG engine configuration loading and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from cardion_research.engine_contracts import ProcessingMode
from cardion_research.scg.config import SCGConfigError, load_scg_config


@pytest.fixture
def scg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"


def test_loads_explicit_scg_configuration(scg_config_path: Path):
    config = load_scg_config(scg_config_path)
    assert config.schema_version == "1.0"
    assert config.processing_mode is ProcessingMode.CAUSAL_LIVE
    assert config.filters.order == 4
    assert config.filters.band_low_hz == 0.5
    assert config.filters.band_high_hz == 30.0
    assert config.timing.gap_rel_factor == 3.0
    assert config.timing.gap_abs_floor_s == 0.05
    assert config.timing.min_segment_duration_s == 10.0
    assert config.timing.max_interval_deviation_ratio == 0.25
    assert config.missing_data.max_missing_fraction == 0.10
    assert config.motion.window_s == 0.5
    assert config.motion.factor == 3.0
    assert config.quality.min_quality_score == 0.35
    assert config.quality.fair_min_score == 0.55
    assert config.quality.good_min_score == 0.75
    assert config.quality.noise_flatness_threshold == 0.55
    assert config.quality.noise_flatness_ceiling == 0.85
    assert config.estimation.min_bpm == 40.0
    assert config.estimation.max_bpm == 200.0
    assert config.estimation.stale_after_s == 5.0
    assert config.estimation.smoothing_s == 0.10
    assert config.estimation.peak_k == 1.0
    payload = config.to_dict()
    assert payload["processing_mode"] == "causal_live"
    assert payload["filters"]["band_high_hz"] == 30.0
    assert payload["motion"]["factor"] == 3.0


def test_digest_is_stable_and_changes_with_mode(scg_config_path: Path):
    first = load_scg_config(scg_config_path)
    second = load_scg_config(scg_config_path)
    offline = load_scg_config(
        scg_config_path, processing_mode=ProcessingMode.OFFLINE_ZERO_PHASE
    )
    offline_string = load_scg_config(
        scg_config_path, processing_mode="offline_zero_phase"
    )
    assert first.digest() == second.digest()
    assert len(first.digest()) == 64
    assert offline.digest() == offline_string.digest()
    assert offline.processing_mode is ProcessingMode.OFFLINE_ZERO_PHASE
    assert offline.digest() != first.digest()
    assert offline.to_dict()["processing_mode"] == "offline_zero_phase"


def test_invalid_mode_override_is_rejected(scg_config_path: Path):
    with pytest.raises(SCGConfigError, match="processing.mode"):
        load_scg_config(scg_config_path, processing_mode="fast_magic")


def test_missing_file_is_rejected(tmp_path: Path):
    with pytest.raises(SCGConfigError, match="not found"):
        load_scg_config(tmp_path / "missing.yaml")


def test_empty_and_non_mapping_files_are_rejected(tmp_path: Path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SCGConfigError, match="empty"):
        load_scg_config(empty)
    sequence = tmp_path / "sequence.yaml"
    sequence.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(SCGConfigError, match="mapping"):
        load_scg_config(sequence)


def _modified_copy(source: Path, target: Path, old: str, new: str) -> Path:
    text = source.read_text(encoding="utf-8")
    assert old in text
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    return target


def test_digest_changes_when_threshold_changes(
    scg_config_path: Path, tmp_path: Path
):
    original = load_scg_config(scg_config_path)
    modified_path = _modified_copy(
        scg_config_path,
        tmp_path / "phase2_scg.yaml",
        "min_quality_score: 0.35",
        "min_quality_score: 0.40",
    )
    modified = load_scg_config(modified_path)
    assert modified.quality.min_quality_score == 0.40
    assert modified.digest() != original.digest()


@pytest.mark.parametrize(
    "old,new,match",
    [
        ("  mode: causal_live", "  mode: causal_live\n  extra: true", "unknown keys"),
        ("  mode: causal_live", "  mode: causal_live\n  mode: offline_zero_phase", "mode"),
        ("band_low_hz: 0.5", "band_low_hz: 0.5\n  mystery: 1", "unknown keys"),
        ("band_low_hz: 0.5", "band_low_hz: 30.0", "exceed"),
        ("order: 4", "order: 0", "order"),
        ("gap_abs_floor_s: 0.05", "gap_abs_floor_s: -0.01", "timing"),
        ("max_interval_deviation_ratio: 0.25", "max_interval_deviation_ratio: 1.0", "max_interval_deviation_ratio"),
        ("max_missing_fraction: 0.10", "max_missing_fraction: 1.5", "max_missing_fraction"),
        ("  window_s: 0.5", "  window_s: 0", "motion.window_s"),
        ("  factor: 3.0", "  factor: -1.0", "motion.factor"),
        ("max_motion_fraction: 0.25", "max_motion_fraction: -0.1", "max_motion_fraction"),
        ("fair_min_score: 0.55", "fair_min_score: 0.30", "category thresholds"),
        ("good_min_score: 0.75", "good_min_score: 0.50", "category thresholds"),
        ("noise_flatness_threshold: 0.55", "noise_flatness_threshold: 1.0", "noise_flatness_threshold"),
        ("noise_flatness_ceiling: 0.85", "noise_flatness_ceiling: 0.50", "noise_flatness_ceiling"),
        ("min_bpm: 40.0", "min_bpm: 250.0", "max_bpm must exceed"),
        ("min_interval_count: 3", "min_interval_count: 0", "min_interval_count"),
        ("max_interval_cv: 0.20", "max_interval_cv: 0", "max_interval_cv"),
        ("stale_after_s: 5.0", "stale_after_s: 0", "stale_after_s"),
        ("smoothing_s: 0.10", "smoothing_s: 0", "smoothing_s"),
        ("peak_k: 1.0", "peak_k: -1.0", "peak_k"),
    ],
)
def test_invalid_configuration_values_are_rejected(
    scg_config_path: Path, tmp_path: Path, old: str, new: str, match: str
):
    path = _modified_copy(scg_config_path, tmp_path / "phase2_scg.yaml", old, new)
    with pytest.raises(SCGConfigError, match=match):
        load_scg_config(path)


def test_missing_section_and_missing_key_are_rejected(
    scg_config_path: Path, tmp_path: Path
):
    source = scg_config_path.read_text(encoding="utf-8")
    missing_section = tmp_path / "missing_section.yaml"
    filters_block = (
        "filters:\n"
        "  order: 4\n"
        "  band_low_hz: 0.5\n"
        "  band_high_hz: 30.0\n"
    )
    assert filters_block in source
    missing_section.write_text(
        source.replace(filters_block, "", 1), encoding="utf-8"
    )
    with pytest.raises(SCGConfigError, match="missing required section: filters"):
        load_scg_config(missing_section)

    missing_key = tmp_path / "missing_key.yaml"
    missing_key.write_text(
        source.replace("  stale_after_s: 5.0\n", "", 1), encoding="utf-8"
    )
    with pytest.raises(SCGConfigError, match="missing keys in estimation"):
        load_scg_config(missing_key)


def test_missing_processing_mode_is_rejected(scg_config_path: Path, tmp_path: Path):
    path = _modified_copy(
        scg_config_path,
        tmp_path / "phase2_scg.yaml",
        "processing:\n  mode: causal_live\n",
        "processing: {}\n",
    )
    with pytest.raises(SCGConfigError, match="processing.mode is required"):
        load_scg_config(path)
