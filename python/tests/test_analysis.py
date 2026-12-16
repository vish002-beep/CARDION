"""Summary tables and single-recording variant execution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardion_research.analysis.benchmark import run_benchmark
from cardion_research.analysis.recording import RunOutcome, build_channel, run_single
from cardion_research.analysis.summaries import (
    disposition_summary,
    exclusion_ledger,
    flag_summary,
    manifest_overview,
    markdown_table,
    missing_file_summary,
    run_consistency,
    skip_reason_summary,
    variant_summary,
    write_summaries,
)
from cardion_research.io.csv_reader import read_signal_csv
from cardion_research.io.discovery import discover_recordings
from cardion_research.io.manifest import build_manifest

from .conftest import synthetic_scg, uniform_timestamps, write_scg_csv


@pytest.fixture
def manifest(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    frame, _ = build_manifest(refs, config.base, config.qc, hash_files=False)
    return frame


def test_markdown_table_renders_rows():
    frame = pd.DataFrame({"a": [1, 2], "b": [0.5, np.nan]})
    text = markdown_table(frame)
    assert "| a | b |" in text
    assert "0.50" in text
    assert text.count("\n") == 4


def test_markdown_table_handles_empty_frame():
    assert "empty" in markdown_table(pd.DataFrame())


def test_overview_counts_match_frame(manifest: pd.DataFrame):
    overview = manifest_overview(manifest)
    assert overview["n_recordings"] == len(manifest)
    assert overview["n_subjects"] == manifest["subject_id"].nunique()
    assert overview["n_excluded"] == int((manifest["disposition"] == "excluded").sum())


def test_disposition_shares_sum_to_one(manifest: pd.DataFrame):
    frame = disposition_summary(manifest)
    assert frame["recordings"].sum() == len(manifest)
    assert frame["share"].sum() == pytest.approx(1.0)


def test_flag_summary_carries_severity_and_description(manifest: pd.DataFrame):
    frame = flag_summary(manifest)
    assert not frame.empty
    assert {"flag", "severity", "recordings", "description"} <= set(frame.columns)
    assert "MISSING_PRIMARY_FILE" in set(frame["flag"])


def test_exclusion_ledger_states_a_reason(manifest: pd.DataFrame):
    frame = exclusion_ledger(manifest)
    assert not frame.empty
    assert frame["exclusion_reason"].notna().all()
    assert frame["recording_key"].is_unique


def test_missing_file_summary_is_explicit(manifest: pd.DataFrame):
    frame = missing_file_summary(manifest).set_index("item")
    assert int(frame.loc["missing_primary_signal", "recordings"]) == 1
    assert int(frame.loc["missing_raw_signal", "recordings"]) == 0


def test_skip_reason_summary_of_empty_benchmark():
    empty = pd.DataFrame(columns=["run_id", "status", "skip_reason", "recording_key"])
    assert skip_reason_summary(empty).empty
    assert run_consistency(empty).empty
    assert variant_summary(empty).empty


def test_run_consistency_csv_is_not_truncated(manifest: pd.DataFrame, config, tmp_path: Path):
    # More than 200 synthetic recordings exercise the former head(200) cap.
    rows = []
    for index in range(240):
        rows.append(
            {
                "recording_key": f"Subject_{index:04d}/Recording_001",
                "subject_id": f"Subject_{index:04d}",
                "session_id": f"Subject_{index:04d}/S00",
                "platform": "android",
                "device_name": "Synthetic Phone",
                "fs_median_hz": 100.0,
                "duration_s": 60.0,
                "run_id": "V0_raw@mag",
                "variant": "V0_raw",
                "channel": "mag",
                "detector": "adaptive",
                "peak_k": 1.0,
                "status": "ok",
                "skip_reason": None,
                "n_candidate_peaks": index,
                "candidate_peak_rate_per_min": float(index),
                "interval_cv": 0.1,
                "cardiac_band_ratio": 0.5,
                "dominant_frequency_hz": 1.2,
                "runtime_ms": 1.0,
            }
        )
    benchmark = pd.DataFrame(rows)
    out_dir = tmp_path / "benchmark"
    tables = write_summaries(manifest, benchmark, tmp_path / "qc", out_dir)
    assert len(tables["run_consistency"]) == 240
    written = pd.read_csv(out_dir / "run_consistency.csv")
    assert len(written) == 240


def test_write_summaries_creates_csv_files(manifest: pd.DataFrame, tmp_path: Path):
    tables = write_summaries(manifest, pd.DataFrame(), tmp_path)
    for name in tables:
        assert (tmp_path / f"{name}.csv").is_file()
    assert "disposition" in tables


def test_build_channel_removes_mean_of_magnitude(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    data = read_signal_csv(refs[0].scg_path, config.base.required_columns)
    mag = build_channel(data, "mag")
    assert abs(float(np.mean(mag))) < 1e-9
    axis = build_channel(data, "x")
    assert np.allclose(axis, data.x)


def test_run_single_bandpass_produces_candidates(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    data = read_signal_csv(refs[0].scg_path, config.base.required_columns)
    spec = config.run("V2_bandpass@mag")
    outcome = run_single(data, 100.0, spec, config.dsp)
    assert outcome.status == "ok"
    assert outcome.filter_mode in {"zero_phase", "causal_fallback_short_signal"}
    assert outcome.peaks is not None and outcome.peaks.n > 20
    assert outcome.spectrum.get("dominant_frequency_hz") is not None


def test_run_single_skips_impossible_band(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    data = read_signal_csv(refs[0].scg_path, config.base.required_columns)
    spec = config.run("V3_morph@mag")
    # At 100 Hz the 20-50 Hz band crosses Nyquist, so the run must skip with a
    # recorded reason rather than silently returning something.
    outcome = run_single(data, 100.0, spec, config.dsp)
    assert outcome.status == "skipped"
    assert outcome.skip_reason.startswith("filter_design")


def test_run_single_skips_invalid_rate(tiny_dataset: Path, config):
    refs = discover_recordings(tiny_dataset, config.base)
    data = read_signal_csv(refs[0].scg_path, config.base.required_columns)
    outcome = run_single(data, float("nan"), config.run("V0_raw@mag"), config.dsp)
    assert outcome.status == "skipped"
    assert outcome.skip_reason == "invalid_sampling_rate"


def test_run_single_unknown_variant_is_skipped(tiny_dataset: Path, config):
    from dataclasses import replace

    refs = discover_recordings(tiny_dataset, config.base)
    data = read_signal_csv(refs[0].scg_path, config.base.required_columns)
    spec = replace(config.run("V0_raw@mag"), variant="V99_nonsense")
    outcome = run_single(data, 100.0, spec, config.dsp)
    assert outcome.status == "skipped"
    assert "unknown_variant" in outcome.skip_reason


def test_run_single_motion_variant_reports_rejection(tmp_path: Path, config):
    root = tmp_path / "dataset"
    fs = 100.0
    xyz = synthetic_scg(fs_hz=fs, duration_s=60.0, noise=0.02, seed=9)
    xyz[3000:3500] *= 25.0  # gross motion burst
    path = write_scg_csv(tmp_path / "scg.csv", xyz, uniform_timestamps(xyz.shape[0], fs))
    data = read_signal_csv(path, config.base.required_columns)
    outcome = run_single(data, fs, config.run("V6_motion@mag"), config.dsp)
    assert outcome.status in {"ok", "skipped"}
    assert "rejected_fraction" in outcome.notes
    assert "n_valid_segments" in outcome.notes
    if outcome.status == "ok":
        assert "segment_start_sample" in outcome.notes
        assert "segment_stop_sample" in outcome.notes


def test_benchmark_persists_v6_diagnostics(manifest: pd.DataFrame, config):
    benchmark = run_benchmark(manifest, config)
    required = {
        "rejected_fraction",
        "n_valid_segments",
        "segment_start_sample",
        "segment_stop_sample",
    }
    assert required <= set(benchmark.columns)
    v6 = benchmark[benchmark["variant"] == "V6_motion"]
    assert not v6.empty
    ok = v6[v6["status"] == "ok"]
    assert not ok.empty
    assert ok["rejected_fraction"].notna().all()
    assert ok["n_valid_segments"].notna().all()
    assert (ok["rejected_fraction"] >= 0.0).all()
    assert (ok["rejected_fraction"] <= 1.0).all()
    assert (ok["n_valid_segments"] >= 1).all()
    assert (ok["segment_start_sample"] >= 0).all()
    assert (ok["segment_stop_sample"] > ok["segment_start_sample"]).all()
    # Non-V6 rows leave the V6-only fields empty rather than fabricating values.
    other = benchmark[benchmark["variant"] != "V6_motion"]
    assert other["rejected_fraction"].isna().all()


def test_benchmark_preserves_skipped_v6_diagnostics(manifest: pd.DataFrame, config, monkeypatch):
    import cardion_research.analysis.benchmark as benchmark_module

    def fake_run_single(signal_data, fs_hz, spec, dsp, qc=None):
        if spec.variant == "V6_motion":
            return RunOutcome(
                status="skipped",
                skip_reason="no_motion_free_segment",
                notes={"rejected_fraction": 0.75, "n_valid_segments": 0},
            )
        return RunOutcome(status="skipped", skip_reason="synthetic_test_skip")

    monkeypatch.setattr(benchmark_module, "run_single", fake_run_single)
    benchmark = run_benchmark(manifest, config)
    v6 = benchmark[benchmark["variant"] == "V6_motion"].iloc[0]
    assert v6["status"] == "skipped"
    assert v6["skip_reason"] == "no_motion_free_segment"
    assert float(v6["rejected_fraction"]) == pytest.approx(0.75)
    assert int(v6["n_valid_segments"]) == 0
    assert pd.isna(v6["segment_start_sample"])
    assert pd.isna(v6["segment_stop_sample"])
