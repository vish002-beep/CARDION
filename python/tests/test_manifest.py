"""Manifest construction: completeness, exclusions, sessions, round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardion_research.io.discovery import discover_recordings, find_dataset_root, scan_unexpected
from cardion_research.io.hashing import tree_signature
from cardion_research.io.manifest import (
    build_manifest,
    manifest_digest,
    read_manifest,
    write_manifest,
)


def _build(root: Path, config, hash_files: bool = True):
    refs = discover_recordings(root, config.base)
    return build_manifest(refs, config.base, config.qc, hash_files=hash_files)


def test_every_recording_folder_appears(tiny_dataset: Path, config):
    frame, diagnostics = _build(tiny_dataset, config)
    assert len(frame) == 3
    assert diagnostics["n_recording_dirs"] == 3
    assert frame["recording_key"].is_unique


def test_missing_primary_file_is_recorded_not_dropped(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    row = frame[frame["recording_key"] == "Subject_0002/Recording_001"].iloc[0]
    assert row["disposition"] == "excluded"
    assert "MISSING_PRIMARY_FILE" in row["quality_flags"]
    assert isinstance(row["exclusion_reason"], str) and row["exclusion_reason"].strip()
    assert bool(row["has_scg"]) is False


def test_clean_recordings_are_analyzable(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    clean = frame[frame["subject_id"] == "Subject_0001"]
    assert (clean["disposition"] == "analyzed").all()
    assert clean["quality_flags"].fillna("").eq("").all()


def test_sampling_rate_is_measured(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    usable = frame[frame["has_scg"].fillna(False).astype(bool)]
    assert np.allclose(usable["fs_median_hz"].astype(float), 100.0, atol=1e-6)
    assert np.allclose(usable["duration_s"].astype(float), 60.0, atol=0.2)


def test_recordings_within_window_share_a_session(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    sessions = frame[frame["subject_id"] == "Subject_0001"]["session_id"].unique()
    assert len(sessions) == 1
    assert sessions[0].startswith("Subject_0001/S")


def test_staged_hash_is_stored(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    hashed = frame[frame["scg_sha256"].notna()]
    assert len(hashed) == 2
    assert all(len(value) == 64 for value in hashed["scg_sha256"])


def test_hash_can_be_skipped(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config, hash_files=False)
    assert frame["scg_sha256"].isna().all()
    assert frame["scg_bytes"].notna().sum() == 2


def test_gravity_is_measured_from_the_raw_file(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    usable = frame[frame["gravity_magnitude"].notna()]
    assert not usable.empty
    assert (usable["gravity_magnitude"].astype(float) > 9.0).all()


def test_manifest_round_trip(tmp_path: Path, tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    paths = write_manifest(frame, tmp_path / "manifests")
    assert paths["parquet"].is_file()
    assert paths["csv"].is_file()

    restored = read_manifest(paths["parquet"])
    assert list(restored["recording_key"]) == list(frame["recording_key"])
    assert restored["n_samples"].dtype == frame["n_samples"].dtype


def test_manifest_digest_is_stable(tiny_dataset: Path, config):
    first, _ = _build(tiny_dataset, config)
    second, _ = _build(tiny_dataset, config)
    assert manifest_digest(first) == manifest_digest(second)


def test_manifest_digest_changes_with_content(tmp_path: Path, tiny_dataset: Path, config):
    first, _ = _build(tiny_dataset, config)
    mutated = first.copy()
    mutated.loc[0, "disposition"] = "excluded"
    assert manifest_digest(first) != manifest_digest(mutated)


def test_dataset_is_not_modified(tmp_path: Path, config):
    from .conftest import make_recording

    root = tmp_path / "dataset"
    make_recording(root, "Subject_0001", "Recording_001")
    before = tree_signature(root)

    refs = discover_recordings(root, config.base)
    build_manifest(refs, config.base, config.qc, hash_files=True)

    after = tree_signature(root)
    assert before["digest"] == after["digest"]
    assert before["n_files"] == after["n_files"]


def test_discovery_is_sorted_and_complete(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    keys = [ref.recording_key for ref in refs]
    assert keys == sorted(keys)
    assert keys == [
        "Subject_0001/Recording_001",
        "Subject_0001/Recording_002",
        "Subject_0002/Recording_001",
    ]


def test_missing_optional_files_are_marked(tmp_path: Path, config):
    from .conftest import make_recording

    root = tmp_path / "dataset"
    make_recording(
        root,
        "Subject_0001",
        "Recording_001",
        with_raw=False,
        with_recording_meta=False,
        with_general_meta=False,
    )
    frame, _ = _build(root, config)
    row = frame.iloc[0]
    assert bool(row["has_uncal"]) is False
    assert "MISSING_RAW_FILE" in row["quality_flags"]
    assert "MISSING_RECORDING_METADATA" in row["quality_flags"]
    assert "MISSING_GENERAL_METADATA" in row["quality_flags"]


def test_cap_flag_uses_observed_sample_count(tmp_path: Path, config):
    from .conftest import make_recording, synthetic_scg, uniform_timestamps

    root = tmp_path / "dataset"
    xyz = synthetic_scg(fs_hz=100.0, duration_s=99.99)
    xyz = xyz[:9999]
    ts = uniform_timestamps(9999, 100.0)
    make_recording(root, "Subject_0001", "Recording_001", xyz=xyz, time_ns=ts)

    frame, _ = _build(root, config)
    row = frame.iloc[0]
    assert int(row["n_samples"]) == 9999
    assert "TRUNCATED_AT_CAP" in row["quality_flags"]


def test_unexpected_entries_are_reported_not_deleted(tiny_dataset: Path, config):
    stray = tiny_dataset / "Subject_0001" / "notes.txt"
    stray.write_text("scratch\n", encoding="utf-8")
    unexpected = scan_unexpected(tiny_dataset, config.base)
    assert any(path.name == "notes.txt" for path in unexpected)
    assert stray.is_file()


def test_find_dataset_root_validates_candidates(tmp_path: Path, config):
    from dataclasses import replace

    from cardion_research.io.discovery import DatasetNotFound

    with pytest.raises(DatasetNotFound, match="Candidates tried"):
        find_dataset_root(tmp_path, config.base)

    created = tmp_path / "research" / "MSCardio" / "MSCardio"
    (created / "Subject_0001").mkdir(parents=True)
    custom = replace(config.base, dataset_candidates=("research/MSCardio/MSCardio",))
    assert find_dataset_root(tmp_path, custom) == created


def test_finalize_manifest_coerces_dtypes(tiny_dataset: Path, config):
    frame, _ = _build(tiny_dataset, config)
    assert frame["n_samples"].dtype == pd.Int64Dtype()
    assert frame["fs_median_hz"].dtype == np.dtype("float64")
    assert frame["has_scg"].dtype == pd.BooleanDtype()
    assert isinstance(frame["recording_key"].dtype, pd.StringDtype)
