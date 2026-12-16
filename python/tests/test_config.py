"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from cardion_research.config import ConfigError, load_config


def test_loads_three_files_and_builds_runs(config):
    assert config.base.phase == 3
    assert config.base.primary_file == "scg.csv"
    assert config.base.raw_file == "uncalibrated_scg.csv"
    assert len(config.runs) >= 10
    assert all(spec.peak_k > 0 for spec in config.runs)


def test_digest_is_stable_across_loads(configs_dir: Path):
    first = load_config(configs_dir)
    second = load_config(configs_dir)
    assert first.digest() == second.digest()
    assert len(first.digest()) == 64


def test_digest_changes_when_a_threshold_changes(configs_dir: Path, tmp_path: Path):
    original = load_config(configs_dir)
    raw = (configs_dir / "qc.yaml").read_text(encoding="utf-8")
    modified_dir = tmp_path / "configs"
    modified_dir.mkdir()
    for name in ("base.yaml", "dsp_variants.yaml"):
        (modified_dir / name).write_text((configs_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
    (modified_dir / "qc.yaml").write_text(
        raw.replace("gap_rel_factor: 3.0", "gap_rel_factor: 2.5"), encoding="utf-8"
    )
    modified = load_config(modified_dir)
    assert modified.qc.gap_rel_factor == 2.5
    assert modified.digest() != original.digest()


def test_unknown_key_is_rejected(configs_dir: Path, tmp_path: Path):
    modified_dir = tmp_path / "configs"
    modified_dir.mkdir()
    for name in ("base.yaml", "dsp_variants.yaml"):
        (modified_dir / name).write_text((configs_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
    (modified_dir / "qc.yaml").write_text(
        (configs_dir / "qc.yaml").read_text(encoding="utf-8") + "\nnot_a_real_key: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(modified_dir)


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path)


def test_run_lookup_by_id(config):
    spec = config.run("V2_bandpass@mag")
    assert spec.variant == "V2_bandpass"
    assert spec.channel == "mag"


def test_run_lookup_unknown_id(config):
    with pytest.raises(ConfigError, match="not present"):
        config.run("does-not-exist")


def test_rationale_keys_are_ignored_not_rejected(config):
    # qc.yaml contains a `rationale` block that must not be treated as a field.
    assert "rationale" in config.raw["qc"]
    assert not hasattr(config.qc, "rationale")


def test_run_ids_are_unique(config):
    ids = [spec.run_id for spec in config.runs]
    assert len(ids) == len(set(ids))


def test_threshold_sensitivity_runs_share_pipeline(config):
    baseline = config.run("V2_bandpass@mag")
    sensitive = config.run("V2_bandpass@mag_k0.5")
    strict = config.run("V2_bandpass@mag_k1.5")
    assert baseline.variant == sensitive.variant == strict.variant
    assert sensitive.peak_k < baseline.peak_k < strict.peak_k
