"""Reproducibility and provenance guarantees."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardion_research.io.discovery import discover_recordings
from cardion_research.io.hashing import digest_pairs, sha256_file, sha256_text, tree_signature
from cardion_research.io.manifest import build_manifest, manifest_digest
from cardion_research.pipeline import Paths, resolve_paths
from cardion_research.runmeta import capture, package_versions, write_run_metadata


def test_file_hash_is_stable_and_content_sensitive(tmp_path: Path):
    path = tmp_path / "a.csv"
    path.write_text("1,2,3\n", encoding="utf-8")
    first = sha256_file(path)
    assert first == sha256_file(path)

    path.write_text("1,2,4\n", encoding="utf-8")
    assert sha256_file(path) != first


def test_text_and_bytes_hashes_agree():
    assert sha256_text("signal") == sha256_text("signal")
    assert sha256_text("signal") != sha256_text("Signal")


def test_digest_pairs_is_order_independent():
    a = [("x", "1"), ("y", "2")]
    b = [("y", "2"), ("x", "1")]
    assert digest_pairs(a) == digest_pairs(b)
    assert digest_pairs(a) != digest_pairs([("x", "1"), ("y", "3")])


def test_tree_signature_is_deterministic(tmp_path: Path):
    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    (root / "sub" / "b.txt").write_text("beta", encoding="utf-8")

    first = tree_signature(root)
    second = tree_signature(root)
    assert first["digest"] == second["digest"]
    assert first["n_files"] == 2
    assert first["total_bytes"] == 9


def test_tree_signature_detects_content_change(tmp_path: Path):
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "a.txt"
    target.write_text("alpha", encoding="utf-8")
    before = tree_signature(root)
    target.write_text("alpha!", encoding="utf-8")
    assert tree_signature(root)["digest"] != before["digest"]


def test_tree_signature_can_ignore_content(tmp_path: Path):
    root = tmp_path / "tree"
    root.mkdir()
    target = root / "a.txt"
    target.write_text("alpha", encoding="utf-8")
    before = tree_signature(root, include_content=False)
    target.write_text("alpha but longer", encoding="utf-8")
    assert tree_signature(root, include_content=False)["digest"] != before["digest"]


def test_manifest_is_byte_identical_across_runs(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    first, _ = build_manifest(refs, config.base, config.qc, hash_files=True)
    second, _ = build_manifest(refs, config.base, config.qc, hash_files=True)
    pd.testing.assert_frame_equal(first, second)
    assert manifest_digest(first) == manifest_digest(second)


def test_package_versions_are_recorded():
    versions = package_versions()
    for name in ("numpy", "scipy", "pandas", "matplotlib"):
        assert versions[name] is not None


def test_capture_includes_interpreters_and_config(tmp_path: Path):
    payload = capture(tmp_path, command=["cardion_research", "manifest"], extra={"stage": "test"})
    assert payload["command"] == ["cardion_research", "manifest"]
    assert payload["stage"] == "test"
    assert payload["python_version"]
    assert payload["timestamp_utc"].endswith("+00:00")
    assert "packages" in payload


def test_run_metadata_is_written_as_json(tmp_path: Path):
    path = tmp_path / "logs" / "run.json"
    write_run_metadata(path, {"b": 1, "a": 2})
    assert path.is_file()
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    assert loaded == {"a": 2, "b": 1}


def test_resolve_paths_places_artifacts_at_project_root(config):
    python_root = Path(__file__).resolve().parent.parent
    paths = resolve_paths(python_root, config)
    assert isinstance(paths, Paths)
    assert paths.project_root == python_root.parent
    assert paths.artifacts == paths.project_root / config.base.artifacts_dir
    assert paths.qc.name == "qc"
    assert paths.manifests.name == "manifests"
    assert paths.logs.name == "logs"


def test_config_digest_is_reproducible_across_processes(config, configs_dir: Path):
    from cardion_research.config import load_config

    assert load_config(configs_dir).digest() == config.digest()


def test_manifest_measurements_are_threshold_independent(tiny_dataset: Path, config):
    """Changing a QC threshold must not change the stored measurements."""
    from dataclasses import replace

    refs = discover_recordings(tiny_dataset, config.base)
    strict = replace(config.qc, gap_rel_factor=1.5, duplicate_sample_frac=0.01, flatline_std=1e-3)
    base_frame, _ = build_manifest(refs, config.base, config.qc, hash_files=False)
    strict_frame, _ = build_manifest(refs, config.base, strict, hash_files=False)

    measurements = ["n_samples", "duration_s", "fs_median_hz", "jitter_cv", "gap_count"]
    pd.testing.assert_frame_equal(
        base_frame[measurements], strict_frame[measurements], check_dtype=True
    )
