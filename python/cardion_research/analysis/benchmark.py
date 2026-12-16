"""Benchmark harness: every run applied to every analyzable recording.

The harness is deliberately variant-agnostic. A run is a configuration row, not
a code path, so adding a pipeline does not require touching the experiment
logic.

This is a *technical* benchmark. It reports behaviour - candidate counts,
interval variability, spectral composition, runtime - not accuracy, because no
reference labels exist.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import pandas as pd

from ..config import BaseConfig, Config
from ..io.csv_reader import SignalFormatError, read_signal_csv
from .recording import run_single

RESULT_COLUMNS: tuple[str, ...] = (
    "recording_key",
    "subject_id",
    "session_id",
    "platform",
    "device_name",
    "fs_median_hz",
    "duration_s",
    "run_id",
    "variant",
    "channel",
    "detector",
    "peak_k",
    "status",
    "skip_reason",
    "filter_mode",
    "n_samples_analyzed",
    "analyzed_duration_s",
    "rejected_fraction",
    "n_valid_segments",
    "segment_start_sample",
    "segment_stop_sample",
    "n_candidate_peaks",
    "candidate_peak_rate_per_min",
    "interval_median_s",
    "interval_iqr_s",
    "interval_cv",
    "cardiac_band_ratio",
    "respiratory_band_ratio",
    "high_band_ratio",
    "dominant_frequency_hz",
    "cardiac_dominant_frequency_hz",
    "spectral_entropy",
    "runtime_ms",
)


def _row_template(manifest_row: pd.Series, config: Config) -> dict:
    return {
        "recording_key": str(manifest_row["recording_key"]),
        "subject_id": str(manifest_row["subject_id"]),
        "session_id": str(manifest_row["session_id"]),
        "platform": str(manifest_row["platform"]),
        "device_name": str(manifest_row["device_name"]),
        "fs_median_hz": float(manifest_row["fs_median_hz"]),
        "duration_s": float(manifest_row["duration_s"]),
    }


def run_benchmark(
    manifest: pd.DataFrame,
    config: Config,
    progress: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Execute the full run grid over every non-excluded recording."""
    analyzable = manifest[manifest["disposition"] != "excluded"].copy()
    analyzable = analyzable.sort_values("recording_key", kind="stable").reset_index(drop=True)

    rows: list[dict] = []
    total = len(analyzable)

    for position, manifest_row in enumerate(analyzable.itertuples(index=False), start=1):
        record = pd.Series(manifest_row._asdict())
        key = str(record["recording_key"])
        if progress is not None:
            progress(position, total, key)

        scg_path = record.get("scg_path")
        try:
            signal_data = read_signal_csv(Path(str(scg_path)), config.base.required_columns)
        except (SignalFormatError, OSError) as exc:
            for spec in config.runs:
                row = _row_template(record, config)
                row.update(
                    {
                        "run_id": spec.run_id,
                        "variant": spec.variant,
                        "channel": spec.channel,
                        "detector": spec.detector,
                        "peak_k": spec.peak_k,
                        "status": "error",
                        "skip_reason": f"reread_failed:{exc}",
                    }
                )
                rows.append(row)
            continue

        fs_hz = float(record["fs_median_hz"])

        for spec in config.runs:
            started = time.perf_counter()
            outcome = run_single(signal_data, fs_hz, spec, config.dsp, qc=config.qc)
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            row = _row_template(record, config)
            row.update(
                {
                    "run_id": spec.run_id,
                    "variant": spec.variant,
                    "channel": spec.channel,
                    "detector": spec.detector,
                    "peak_k": spec.peak_k,
                    "status": outcome.status,
                    "skip_reason": outcome.skip_reason,
                    "filter_mode": outcome.filter_mode,
                    "n_samples_analyzed": outcome.n_samples_analyzed,
                    "analyzed_duration_s": outcome.analyzed_duration_s,
                    "rejected_fraction": outcome.notes.get("rejected_fraction"),
                    "n_valid_segments": outcome.notes.get("n_valid_segments"),
                    "segment_start_sample": outcome.notes.get("segment_start_sample"),
                    "segment_stop_sample": outcome.notes.get("segment_stop_sample"),
                    "runtime_ms": elapsed_ms,
                }
            )

            if outcome.peaks is not None and outcome.status == "ok":
                peaks = outcome.peaks
                median_interval = (
                    float(pd.Series(peaks.intervals_s).median()) if peaks.intervals_s.size else float("nan")
                )
                iqr = (
                    float(
                        pd.Series(peaks.intervals_s).quantile(0.75)
                        - pd.Series(peaks.intervals_s).quantile(0.25)
                    )
                    if peaks.intervals_s.size
                    else float("nan")
                )
                row.update(
                    {
                        "n_candidate_peaks": peaks.n,
                        "candidate_peak_rate_per_min": peaks.candidate_rate_per_min,
                        "interval_median_s": median_interval,
                        "interval_iqr_s": iqr,
                        "interval_cv": peaks.interval_cv,
                    }
                )

            spectrum = outcome.spectrum or {}
            row.update(
                {
                    "cardiac_band_ratio": spectrum.get("cardiac_band_ratio"),
                    "respiratory_band_ratio": spectrum.get("respiratory_band_ratio"),
                    "high_band_ratio": spectrum.get("high_band_ratio"),
                    "dominant_frequency_hz": spectrum.get("dominant_frequency_hz"),
                    "cardiac_dominant_frequency_hz": spectrum.get("cardiac_dominant_frequency_hz"),
                    "spectral_entropy": spectrum.get("spectral_entropy"),
                }
            )
            rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=list(RESULT_COLUMNS))
    for column in RESULT_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    return frame[list(RESULT_COLUMNS)]


def write_benchmark(frame: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "benchmark_runs.parquet"
    csv_path = out_dir / "benchmark_runs.csv"
    frame.to_parquet(parquet_path, index=False)
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    return {"parquet": parquet_path, "csv": csv_path}
