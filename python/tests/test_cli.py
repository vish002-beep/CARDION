"""Command-line interface behaviour, exit codes, and verification paths."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from cardion_research import cli

from .conftest import prepare_project


def _run_cli(monkeypatch, tmp_path: Path, configs_dir: Path, argv: list[str]) -> int:
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    return cli.main(argv)


def _base_args(dataset: Path, configs_dir: Path) -> list[str]:
    return ["--dataset-root", str(dataset), "--configs-dir", str(configs_dir), "--quiet"]


def test_cli_all_runs_normally_and_writes_verification_metadata(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    code = _run_cli(
        monkeypatch,
        tmp_path,
        configs_dir,
        ["all", *_base_args(tiny_dataset, tmp_path / "python" / "configs"), "--no-hash"],
    )
    assert code == 0
    project_root = tmp_path
    verify_metadata = project_root / "artifacts" / "logs" / "verify_run_metadata.json"
    assert verify_metadata.is_file()
    loaded = json.loads(verify_metadata.read_text(encoding="utf-8"))
    assert loaded["verification_outcome"] == "passed"
    assert loaded["unchanged"] is True
    assert (project_root / "artifacts" / "benchmark" / "benchmark_runs.parquet").is_file()
    assert (project_root / "documentation" / "figures").is_dir()


def test_cli_verify_exit_0_when_unchanged(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    args = _base_args(tiny_dataset, paths.configs_dir)
    assert cli.main(["manifest", *args, "--no-hash"]) == 0
    assert cli.main(["verify", *args]) == 0
    metadata = json.loads((paths.logs / "verify_run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["verification_outcome"] == "passed"


def test_cli_verify_exit_4_on_mismatch(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    args = _base_args(tiny_dataset, paths.configs_dir)
    assert cli.main(["manifest", *args, "--no-hash"]) == 0
    target = tiny_dataset / "Subject_0001" / "Recording_001" / "scg.csv"
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    assert cli.main(["verify", *args]) == 4
    metadata = json.loads((paths.logs / "verify_run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["verification_outcome"] == "failed"
    assert metadata["unchanged"] is False
    assert metadata["recorded_digest"] != metadata["current_digest"]


def test_cli_invalid_command_is_rejected_by_argparse(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["not-a-command", *_base_args(tiny_dataset, paths.configs_dir)])
    assert excinfo.value.code == 2


def test_cli_missing_configs_dir_returns_2(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    missing = tmp_path / "no_configs"
    code = cli.main(
        ["manifest", "--dataset-root", str(tiny_dataset), "--configs-dir", str(missing), "--quiet"]
    )
    assert code == 2


def test_cli_invalid_config_returns_2(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    (paths.configs_dir / "qc.yaml").write_text(
        (paths.configs_dir / "qc.yaml").read_text(encoding="utf-8") + "\nunknown_key: 1\n",
        encoding="utf-8",
    )
    code = cli.main(
        ["manifest", *_base_args(tiny_dataset, paths.configs_dir), "--no-hash"]
    )
    assert code == 2


def test_cli_missing_dataset_returns_3(
    tmp_path: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    not_a_dataset = tmp_path / "not_a_dataset"
    not_a_dataset.mkdir()
    code = cli.main(["manifest", *_base_args(not_a_dataset, paths.configs_dir), "--no-hash"])
    assert code == 3


def test_cli_missing_manifest_returns_4(
    tmp_path: Path, tiny_dataset: Path, configs_dir: Path, monkeypatch
):
    paths, _ = prepare_project(tmp_path, configs_dir)
    monkeypatch.setattr(cli, "_python_root", lambda: paths.python_root)
    code = cli.main(["qc", *_base_args(tiny_dataset, paths.configs_dir)])
    assert code == 4
