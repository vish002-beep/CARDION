"""Pipeline orchestration, verification metadata, and stage failure paths."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cardion_research.config import ConfigError
from cardion_research.pipeline import (
    PipelineError,
    stage_benchmark,
    stage_manifest,
    stage_plots,
    stage_qc,
    stage_verify,
)

from .conftest import prepare_project


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_stage_verify_success_writes_metadata(tmp_path: Path, tiny_dataset: Path, configs_dir: Path):
    paths, config = prepare_project(tmp_path, configs_dir)
    stage_manifest(paths, config, tiny_dataset, hash_files=False)

    result = stage_verify(paths, config, tiny_dataset)

    assert result["unchanged"] is True
    assert result["verification_outcome"] == "passed"
    metadata_path = paths.logs / "verify_run_metadata.json"
    assert metadata_path.is_file()
    metadata = _read_json(metadata_path)
    assert metadata["stage"] == "verify"
    assert metadata["verification_outcome"] == "passed"
    assert metadata["unchanged"] is True
    assert metadata["digest_matches"] is True
    assert metadata["recorded_digest"] == metadata["current_digest"]
    assert metadata["timestamp_utc"].endswith("+00:00")
    assert metadata["n_files_recorded"] == metadata["n_files_current"]
    assert metadata["total_bytes_recorded"] == metadata["total_bytes_current"]
    assert metadata["config_digest"] == config.digest()
    assert metadata["check_method"]


def test_stage_verify_mismatch_is_fatal_and_preserves_manifest(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path
):
    paths, config = prepare_project(tmp_path, configs_dir)
    stage_manifest(paths, config, tiny_dataset, hash_files=False)
    manifest_dir = paths.manifests
    manifest_before = {
        path.name: path.read_bytes() for path in sorted(manifest_dir.iterdir()) if path.is_file()
    }
    manifest_log_before = (paths.logs / "manifest_run_metadata.json").read_bytes()

    # Read-only checks are not enough when the tree changes: tamper with one
    # synthetic dataset file, then verify.
    target = tiny_dataset / "Subject_0001" / "Recording_001" / "scg.csv"
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    dataset_files = {
        path: path.read_bytes()
        for path in sorted(tiny_dataset.rglob("*"))
        if path.is_file()
    }

    with pytest.raises(PipelineError, match="verification failed"):
        stage_verify(paths, config, tiny_dataset)

    metadata_path = paths.logs / "verify_run_metadata.json"
    assert metadata_path.is_file()
    metadata = _read_json(metadata_path)
    assert metadata["verification_outcome"] == "failed"
    assert metadata["unchanged"] is False
    assert metadata["digest_matches"] is False
    assert metadata["recorded_digest"] != metadata["current_digest"]
    assert metadata["timestamp_utc"].endswith("+00:00")
    assert metadata["n_files_current"] == len(dataset_files)

    # Verification must not rewrite the manifest, its metadata, or the dataset.
    manifest_after = {
        path.name: path.read_bytes() for path in sorted(manifest_dir.iterdir()) if path.is_file()
    }
    assert manifest_after == manifest_before
    assert (paths.logs / "manifest_run_metadata.json").read_bytes() == manifest_log_before
    assert {
        path: path.read_bytes() for path in sorted(tiny_dataset.rglob("*")) if path.is_file()
    } == dataset_files


def test_stage_verify_missing_manifest_fails_and_records_error(
    tmp_path: Path, configs_dir: Path
):
    paths, config = prepare_project(tmp_path, configs_dir)
    dataset = tmp_path / "empty_dataset"
    dataset.mkdir()

    with pytest.raises(PipelineError, match="manifest"):
        stage_verify(paths, config, dataset)

    metadata = _read_json(paths.logs / "verify_run_metadata.json")
    assert metadata["stage"] == "verify"
    assert metadata["verification_outcome"] == "error"
    assert metadata["unchanged"] is False
    assert "manifest" in metadata["error"]
    assert not (paths.manifests / "recordings.parquet").exists()


def test_manifest_stage_aborts_if_dataset_changes_mid_run(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    import cardion_research.pipeline as pipeline

    paths, config = prepare_project(tmp_path, configs_dir)
    real_build_manifest = pipeline.build_manifest

    def build_and_tamper(*args, **kwargs):
        result = real_build_manifest(*args, **kwargs)
        target = tiny_dataset / "Subject_0001" / "Recording_002" / "scg.csv"
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return result

    monkeypatch.setattr(pipeline, "build_manifest", build_and_tamper)

    with pytest.raises(PipelineError, match="dataset content changed"):
        stage_manifest(paths, config, tiny_dataset, hash_files=False)

    metadata = _read_json(paths.logs / "manifest_run_metadata.json")
    assert metadata["dataset_unchanged"] is False


def test_all_stages_write_metadata_and_expected_outputs(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path
):
    paths, config = prepare_project(tmp_path, configs_dir)

    manifest = stage_manifest(paths, config, tiny_dataset, hash_files=False)
    assert (paths.manifests / "recordings.parquet").is_file()
    assert len(manifest) == 3

    tables = stage_qc(paths, config, manifest)
    assert "disposition" in tables
    assert (paths.qc / "disposition.csv").is_file()

    benchmark = stage_benchmark(paths, config, manifest)
    assert len(benchmark) == len(manifest[manifest["disposition"] != "excluded"]) * len(config.runs)
    assert (paths.benchmark / "benchmark_runs.parquet").is_file()

    produced = stage_plots(paths, config, manifest, benchmark)
    assert "sampling_rate_distribution" in produced
    assert produced["sampling_rate_distribution"].is_file()
    assert (paths.plots / "exemplar_selection.json").is_file()

    result = stage_verify(paths, config, tiny_dataset)
    assert result["unchanged"] is True

    for stage in ("manifest", "qc", "benchmark", "plots", "verify"):
        metadata = _read_json(paths.logs / f"{stage}_run_metadata.json")
        assert metadata["stage"] == stage
        assert metadata["config_digest"] == config.digest()
        assert metadata["python_version"]


def test_stage_benchmark_records_reread_failure_path(tmp_path: Path, configs_dir: Path):
    paths, config = prepare_project(tmp_path, configs_dir)
    dataset = tmp_path / "dataset"
    folder = dataset / "Subject_0001" / "Recording_001"
    folder.mkdir(parents=True)
    # Write only metadata so discovery creates a manifest row, then point at a
    # manifest with a primary path that cannot be re-read by the benchmark.
    import json

    (folder / "recording_metadata.json").write_text(
        json.dumps({"recording_info": {"recording_time": "2023-05-04_10-15-00"}}),
        encoding="utf-8",
    )
    manifest = pd.DataFrame(
        [
            {
                "recording_key": "Subject_0001/Recording_001",
                "subject_id": "Subject_0001",
                "session_id": "Subject_0001/S00",
                "platform": "android",
                "device_name": "Synthetic Phone",
                "fs_median_hz": 100.0,
                "duration_s": 60.0,
                "scg_path": str(folder / "missing_scg.csv"),
                "disposition": "analyzed",
                "has_scg": True,
                "has_uncal": False,
            }
        ]
    )
    paths.benchmark.mkdir(parents=True, exist_ok=True)
    benchmark = stage_benchmark(paths, config, manifest)
    assert len(benchmark) == len(config.runs)
    assert (benchmark["status"] == "error").all()
    assert benchmark["skip_reason"].str.startswith("reread_failed:").all()


def test_stage_benchmark_rejects_unknown_variant(tmp_path: Path, tiny_dataset: Path, configs_dir: Path):
    from dataclasses import replace

    paths, config = prepare_project(tmp_path, configs_dir)
    manifest = stage_manifest(paths, config, tiny_dataset, hash_files=False)
    bad_run = replace(config.runs[0], variant="V99_nonsense")
    bad_config = replace(config, runs=(bad_run,))
    with pytest.raises(ConfigError, match="unknown variants"):
        stage_benchmark(paths, bad_config, manifest)
