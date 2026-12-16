"""Manifest construction.

One row per recording folder. Nothing is filtered out: a recording without a
signal file, or with an unparsable one, still gets a row with an explicit
disposition and reason.

Measurements and interpretations are kept in separate columns so a QC
threshold can be revised without re-reading the corpus.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from ..config import BaseConfig, QCConfig
from ..qc.flags import QCMeasurements, disposition, evaluate, severity_max
from ..qc.signal import gravity_estimate, signal_stats
from ..qc.timestamps import (
    count_duplicate_timestamps,
    count_nonmonotonic,
    estimate_rate,
    find_gaps,
    longest_segment,
)
from .csv_reader import SignalFormatError, read_signal_csv
from .discovery import RecordingRef
from .hashing import sha256_file
from .metadata import MetadataError, read_general_metadata, read_recording_metadata

STRING_COLUMNS: tuple[str, ...] = (
    "recording_key",
    "subject_id",
    "recording_id",
    "session_id",
    "platform",
    "device_name",
    "source_dir",
    "scg_path",
    "uncal_path",
    "scg_sha256",
    "uncal_sha256",
    "recording_time_raw",
    "recording_timezone",
    "recording_start_utc",
    "quality_flags",
    "flag_severity_max",
    "disposition",
    "exclusion_reason",
    "parse_error",
)

INT_COLUMNS: tuple[str, ...] = (
    "scg_bytes",
    "uncal_bytes",
    "n_samples",
    "t_first_ns",
    "t_last_ns",
    "n_nonmonotonic",
    "n_duplicate_timestamps",
    "gap_count",
    "n_segments",
    "longest_segment_samples",
    "longest_flat_run",
    "flatline_axis_count",
    "clip_count",
    "n_unique_min",
    "flag_count",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "duration_s",
    "fs_median_hz",
    "fs_iqr_hz",
    "fs_slope_hz",
    "fs_window_cv",
    "fs_min_hz",
    "fs_max_hz",
    "dt_min_s",
    "dt_max_s",
    "jitter_cv",
    "gap_max_s",
    "gap_total_s",
    "longest_segment_s",
    "duplicate_sample_frac",
    "clip_fraction",
    "quant_step_min",
    "amp_p999",
    "rms_mag",
    "std_x",
    "std_y",
    "std_z",
    "gravity_magnitude",
    "gravity_dir_x",
    "gravity_dir_y",
    "gravity_dir_z",
)

BOOL_COLUMNS: tuple[str, ...] = (
    "has_scg",
    "has_uncal",
    "has_recording_metadata",
    "has_general_metadata",
)


def _base_row(ref: RecordingRef) -> dict:
    return {
        "recording_key": ref.recording_key,
        "subject_id": ref.subject_id,
        "recording_id": ref.recording_id,
        "session_id": None,
        "platform": None,
        "device_name": None,
        "source_dir": ref.directory.as_posix(),
        "scg_path": ref.scg_path.as_posix() if ref.scg_path else None,
        "uncal_path": ref.uncal_path.as_posix() if ref.uncal_path else None,
        "has_scg": ref.scg_path is not None,
        "has_uncal": ref.uncal_path is not None,
        "has_recording_metadata": ref.recording_meta_path is not None,
        "has_general_metadata": ref.general_meta_path is not None,
        "scg_sha256": None,
        "uncal_sha256": None,
        "scg_bytes": None,
        "uncal_bytes": None,
        "recording_time_raw": None,
        "recording_timezone": None,
        "recording_start_utc": None,
        "n_samples": None,
        "t_first_ns": None,
        "t_last_ns": None,
        "duration_s": None,
        "fs_median_hz": None,
        "fs_iqr_hz": None,
        "fs_slope_hz": None,
        "fs_window_cv": None,
        "fs_min_hz": None,
        "fs_max_hz": None,
        "dt_min_s": None,
        "dt_max_s": None,
        "jitter_cv": None,
        "n_nonmonotonic": None,
        "n_duplicate_timestamps": None,
        "gap_count": None,
        "gap_max_s": None,
        "gap_total_s": None,
        "n_segments": None,
        "longest_segment_samples": None,
        "longest_segment_s": None,
        "duplicate_sample_frac": None,
        "longest_flat_run": None,
        "flatline_axis_count": None,
        "clip_fraction": None,
        "clip_count": None,
        "quant_step_min": None,
        "n_unique_min": None,
        "amp_p999": None,
        "rms_mag": None,
        "std_x": None,
        "std_y": None,
        "std_z": None,
        "gravity_magnitude": None,
        "gravity_dir_x": None,
        "gravity_dir_y": None,
        "gravity_dir_z": None,
        "quality_flags": None,
        "flag_count": 0,
        "flag_severity_max": "none",
        "disposition": None,
        "exclusion_reason": None,
        "parse_error": None,
        "_start_utc": None,
    }


def build_manifest(
    refs: Iterable[RecordingRef],
    base: BaseConfig,
    qc: QCConfig,
    hash_files: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Build the recording manifest.

    Returns the manifest frame and a diagnostics dictionary. The dataset is
    only ever opened for reading.
    """
    refs = list(refs)
    rows: list[dict] = []
    diagnostics = {
        "n_recording_dirs": len(refs),
        "n_hash_failures": 0,
        "n_metadata_errors": 0,
    }

    for position, ref in enumerate(refs, start=1):
        if progress is not None:
            progress(position, len(refs), ref.recording_key)

        row = _base_row(ref)

        if ref.general_meta_path is not None:
            try:
                general = read_general_metadata(ref.general_meta_path)
                row["platform"] = general.get("platform")
                row["device_name"] = general.get("device_name")
            except MetadataError:
                diagnostics["n_metadata_errors"] += 1

        if ref.recording_meta_path is not None:
            try:
                recording_meta = read_recording_metadata(ref.recording_meta_path)
                row["recording_time_raw"] = recording_meta.recording_time_raw
                row["recording_timezone"] = recording_meta.recording_timezone
                if recording_meta.start_utc is not None:
                    row["_start_utc"] = recording_meta.start_utc
                    row["recording_start_utc"] = recording_meta.start_utc.isoformat()
            except MetadataError:
                diagnostics["n_metadata_errors"] += 1

        for path_key, hash_key, size_key in (
            ("scg_path", "scg_sha256", "scg_bytes"),
            ("uncal_path", "uncal_sha256", "uncal_bytes"),
        ):
            path_text = row[path_key]
            if not path_text:
                continue
            path = Path(path_text)
            try:
                row[size_key] = int(path.stat().st_size)
                if hash_files:
                    row[hash_key] = sha256_file(path)
            except OSError:
                diagnostics["n_hash_failures"] += 1

        if ref.scg_path is None:
            flags = ["MISSING_PRIMARY_FILE"]
            if not row["has_uncal"]:
                flags.append("MISSING_RAW_FILE")
            if not row["has_recording_metadata"]:
                flags.append("MISSING_RECORDING_METADATA")
            if not row["has_general_metadata"]:
                flags.append("MISSING_GENERAL_METADATA")
            _apply_outcome(row, flags)
            rows.append(row)
            continue

        try:
            signal_data = read_signal_csv(ref.scg_path, base.required_columns)
        except SignalFormatError as exc:
            row["parse_error"] = str(exc)
            flags = ["PARSE_ERROR"]
            if not row["has_uncal"]:
                flags.append("MISSING_RAW_FILE")
            if not row["has_recording_metadata"]:
                flags.append("MISSING_RECORDING_METADATA")
            if not row["has_general_metadata"]:
                flags.append("MISSING_GENERAL_METADATA")
            _apply_outcome(row, flags)
            rows.append(row)
            continue

        row["n_samples"] = signal_data.n
        row["t_first_ns"] = int(signal_data.time_ns[0])
        row["t_last_ns"] = int(signal_data.time_ns[-1])
        row["n_nonmonotonic"] = count_nonmonotonic(signal_data.time_ns)
        row["n_duplicate_timestamps"] = count_duplicate_timestamps(signal_data.time_ns)

        xyz = signal_data.stacked()
        stats = signal_stats(xyz, flatline_std=qc.flatline_std)
        row.update(
            {
                "duplicate_sample_frac": stats.duplicate_sample_frac,
                "longest_flat_run": stats.longest_flat_run,
                "flatline_axis_count": stats.flatline_axis_count,
                "clip_fraction": stats.clip_fraction,
                "clip_count": stats.clip_count,
                "quant_step_min": stats.quant_step_min,
                "n_unique_min": stats.n_unique_min,
                "amp_p999": stats.amp_p999,
                "rms_mag": stats.rms_mag,
                "std_x": stats.std_x,
                "std_y": stats.std_y,
                "std_z": stats.std_z,
            }
        )

        if signal_data.n >= 2:
            duration = (int(signal_data.time_ns[-1]) - int(signal_data.time_ns[0])) / 1e9
            row["duration_s"] = float(duration)
            try:
                rate = estimate_rate(signal_data.time_ns, window_s=qc.rate_window_s)
            except ValueError:
                rate = None
            if rate is not None:
                row.update(
                    {
                        "fs_median_hz": rate.fs_median_hz,
                        "fs_iqr_hz": rate.fs_iqr_hz,
                        "fs_slope_hz": rate.fs_slope_hz,
                        "fs_window_cv": rate.fs_window_cv,
                        "fs_min_hz": rate.fs_min_hz,
                        "fs_max_hz": rate.fs_max_hz,
                        "dt_min_s": rate.dt_min_s,
                        "dt_max_s": rate.dt_max_s,
                        "jitter_cv": rate.jitter_cv,
                    }
                )
                gaps = find_gaps(
                    signal_data.time_ns,
                    rate.fs_median_hz,
                    rel_factor=qc.gap_rel_factor,
                    abs_floor_s=qc.gap_abs_floor_s,
                )
                n_segments, longest_samples, _ = longest_segment(signal_data.n, gaps.indices)
                row.update(
                    {
                        "gap_count": gaps.count,
                        "gap_max_s": gaps.max_s,
                        "gap_total_s": gaps.total_s,
                        "n_segments": n_segments,
                        "longest_segment_samples": longest_samples,
                        "longest_segment_s": longest_samples / rate.fs_median_hz
                        if rate.fs_median_hz > 0
                        else None,
                    }
                )
        else:
            row["duration_s"] = 0.0
            row["gap_count"] = 0
            row["n_segments"] = 1 if signal_data.n == 1 else 0

        if ref.uncal_path is not None:
            try:
                raw = read_signal_csv(ref.uncal_path, base.required_columns)
                magnitude, direction = gravity_estimate(raw.stacked())
                row["gravity_magnitude"] = magnitude
                row["gravity_dir_x"] = float(direction[0])
                row["gravity_dir_y"] = float(direction[1])
                row["gravity_dir_z"] = float(direction[2])
            except SignalFormatError:
                pass

        measurements = QCMeasurements(
            n_samples=int(row["n_samples"] or 0),
            duration_s=float(row["duration_s"] or 0.0),
            fs_median_hz=float(row["fs_median_hz"] or 0.0),
            fs_slope_hz=float(row["fs_slope_hz"]) if row["fs_slope_hz"] is not None else float("nan"),
            fs_window_cv=float(row["fs_window_cv"] or 0.0),
            jitter_cv=float(row["jitter_cv"] or 0.0),
            n_nonmonotonic=int(row["n_nonmonotonic"] or 0),
            n_duplicate_timestamps=int(row["n_duplicate_timestamps"] or 0),
            gap_count=int(row["gap_count"] or 0),
            duplicate_sample_frac=float(row["duplicate_sample_frac"] or 0.0),
            longest_flat_run=int(row["longest_flat_run"] or 0),
            flatline_axis_count=int(row["flatline_axis_count"] or 0),
            clip_fraction=float(row["clip_fraction"] or 0.0),
            clip_count=int(row["clip_count"] or 0),
            quant_step_min=float(row["quant_step_min"] or 0.0),
            has_uncal=bool(row["has_uncal"]),
            has_recording_metadata=bool(row["has_recording_metadata"]),
            has_general_metadata=bool(row["has_general_metadata"]),
        )
        _apply_outcome(row, evaluate(measurements, qc))
        rows.append(row)

    _assign_session_clusters(rows, base.session_cluster_gap_s)
    frame = finalize_manifest(rows)
    diagnostics["n_dispositions"] = frame["disposition"].value_counts().to_dict()
    return frame, diagnostics


def _apply_outcome(row: dict, flags: list[str]) -> None:
    flags = sorted(set(flags))
    state, reason = disposition(flags)
    row["quality_flags"] = ",".join(flags)
    row["flag_count"] = len(flags)
    row["flag_severity_max"] = severity_max(flags)
    row["disposition"] = state
    row["exclusion_reason"] = reason


def _assign_session_clusters(rows: list[dict], gap_s: float) -> None:
    """Derive an estimated session identifier from recording timestamps.

    MSCardio provides no session identifier. Recordings made within
    ``gap_s`` of each other by the same participant are treated as one
    session so that leakage controls can group by session as well as subject.
    This is our inference, not dataset metadata.
    """
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_subject[row["subject_id"]].append(row)

    floor = datetime.min.replace(tzinfo=timezone.utc)
    for subject_id, items in by_subject.items():
        items.sort(
            key=lambda row: (
                row["_start_utc"] is None,
                row["_start_utc"] or floor,
                row["recording_id"],
            )
        )
        cluster = 0
        previous: datetime | None = None
        for index, row in enumerate(items):
            start = row["_start_utc"]
            if index > 0:
                if start is None or previous is None:
                    cluster += 1
                elif (start - previous).total_seconds() > gap_s:
                    cluster += 1
            row["session_id"] = f"{subject_id}/S{cluster:02d}"
            previous = start


def finalize_manifest(rows: list[dict]) -> pd.DataFrame:
    """Coerce a list of row dictionaries into a typed, analysis-ready frame."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=list(STRING_COLUMNS + INT_COLUMNS + FLOAT_COLUMNS + BOOL_COLUMNS))

    for column in STRING_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = frame[column].astype("string")
    for column in INT_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = pd.array(frame[column], dtype="Int64")
    for column in FLOAT_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in BOOL_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = frame[column].astype("boolean")

    ordered = list(STRING_COLUMNS + INT_COLUMNS + FLOAT_COLUMNS + BOOL_COLUMNS)
    frame = frame[ordered].sort_values("recording_key", kind="stable").reset_index(drop=True)
    return frame


def manifest_digest(frame: pd.DataFrame) -> str:
    """Digest of the identity-bearing manifest columns."""
    digest = hashlib.sha256()
    columns = ["recording_key", "scg_sha256", "disposition", "quality_flags"]
    for _, row in frame.sort_values("recording_key", kind="stable").iterrows():
        parts = [str(row.get(column, "")) for column in columns]
        digest.update("|".join(parts).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_manifest(frame: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "recordings.parquet"
    csv_path = out_dir / "recordings.csv"
    frame.to_parquet(parquet_path, index=False)
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    return {"parquet": parquet_path, "csv": csv_path}


def read_manifest(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)
