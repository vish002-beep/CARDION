"""Summary tables for reporting.

Everything here is descriptive. No table contains an accuracy figure, because
no reference labels exist in this phase.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..qc.flags import FLAGS


def markdown_table(frame: pd.DataFrame, float_digits: int = 2) -> str:
    """Render a small frame as a GitHub-flavoured markdown table.

    Implemented locally so the pipeline does not depend on ``tabulate``.
    """
    if frame.empty:
        return "_(empty)_\n"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.{float_digits}f}"
            )
        else:
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else str(value))
    header = "| " + " | ".join(str(c) for c in display.columns) + " |"
    separator = "| " + " | ".join("---" for _ in display.columns) + " |"
    lines = [header, separator]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


def manifest_overview(manifest: pd.DataFrame) -> dict:
    return {
        "n_recordings": int(len(manifest)),
        "n_subjects": int(manifest["subject_id"].nunique()),
        "n_sessions": int(manifest["session_id"].nunique()),
        "n_with_primary_signal": int(manifest["has_scg"].sum()),
        "n_with_raw_signal": int(manifest["has_uncal"].sum()),
        "n_excluded": int((manifest["disposition"] == "excluded").sum()),
        "n_analyzed": int((manifest["disposition"] == "analyzed").sum()),
        "n_analyzed_with_flags": int((manifest["disposition"] == "analyzed_with_flags").sum()),
        "n_platforms": int(manifest["platform"].nunique(dropna=True)),
    }


def disposition_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    counts = manifest["disposition"].value_counts(dropna=False)
    frame = counts.rename_axis("disposition").reset_index(name="recordings")
    frame["share"] = frame["recordings"] / max(len(manifest), 1)
    return frame


def flag_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Count recordings carrying each flag, with severity and description."""
    records: list[dict] = []
    for name in FLAGS:
        mask = manifest["quality_flags"].fillna("").str.split(",").apply(lambda values: name in values)
        count = int(mask.sum())
        if count == 0:
            continue
        records.append(
            {
                "flag": name,
                "severity": FLAGS[name].severity,
                "recordings": count,
                "share": count / max(len(manifest), 1),
                "forces_exclusion": FLAGS[name].forces_exclusion,
                "description": FLAGS[name].description,
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    order = {"critical": 0, "major": 1, "minor": 2, "info": 3}
    frame["_order"] = frame["severity"].map(order)
    frame = frame.sort_values(["_order", "recordings"], ascending=[True, False])
    return frame.drop(columns="_order").reset_index(drop=True)


def platform_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    usable = manifest[manifest["has_scg"]].copy()
    grouped = usable.groupby("platform", dropna=False)
    frame = pd.DataFrame(
        {
            "recordings": grouped.size(),
            "subjects": grouped["subject_id"].nunique(),
            "fs_median_hz": grouped["fs_median_hz"].median(),
            "fs_p05_hz": grouped["fs_median_hz"].quantile(0.05),
            "fs_p95_hz": grouped["fs_median_hz"].quantile(0.95),
            "duration_median_s": grouped["duration_s"].median(),
            "n_samples_median": grouped["n_samples"].median(),
            "excluded": grouped["disposition"].apply(lambda s: int((s == "excluded").sum())),
        }
    )
    return frame.reset_index()


def device_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    grouped = manifest.groupby(["platform", "device_name"], dropna=False)
    frame = pd.DataFrame(
        {
            "recordings": grouped.size(),
            "subjects": grouped["subject_id"].nunique(),
            "fs_median_hz": grouped["fs_median_hz"].median(),
            "duration_median_s": grouped["duration_s"].median(),
        }
    ).reset_index()
    return frame.sort_values(["recordings"], ascending=False).reset_index(drop=True)


def distribution_summary(manifest: pd.DataFrame, column: str) -> pd.DataFrame:
    usable = manifest[manifest["has_scg"]]
    series = usable[column].dropna()
    if series.empty:
        return pd.DataFrame()
    stats = series.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    return stats.rename_axis("statistic").reset_index(name=column)


def exclusion_ledger(manifest: pd.DataFrame) -> pd.DataFrame:
    excluded = manifest[manifest["disposition"] == "excluded"]
    columns = ["recording_key", "subject_id", "platform", "quality_flags", "exclusion_reason", "parse_error"]
    if excluded.empty:
        return pd.DataFrame(columns=columns)
    return excluded[columns].reset_index(drop=True)


def missing_file_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    checks = {
        "missing_primary_signal": ~manifest["has_scg"].fillna(False).astype(bool),
        "missing_raw_signal": ~manifest["has_uncal"].fillna(False).astype(bool),
        "missing_recording_metadata": ~manifest["has_recording_metadata"].fillna(False).astype(bool),
        "missing_general_metadata": ~manifest["has_general_metadata"].fillna(False).astype(bool),
    }
    records = []
    for name, mask in checks.items():
        count = int(mask.sum())
        records.append(
            {
                "item": name,
                "recordings": count,
                "examples": ", ".join(manifest.loc[mask, "recording_key"].head(5).tolist()),
            }
        )
    return pd.DataFrame(records)


def _empty_benchmark(benchmark: pd.DataFrame) -> bool:
    """True when the benchmark frame cannot support any group-by summary."""
    if benchmark is None or benchmark.empty:
        return True
    return not {"run_id", "status", "recording_key"}.issubset(benchmark.columns)


def variant_summary(benchmark: pd.DataFrame) -> pd.DataFrame:
    """Per-run behaviour. Descriptive only: no accuracy is implied."""
    if _empty_benchmark(benchmark):
        return pd.DataFrame()
    ok = benchmark[benchmark["status"] == "ok"]
    grouped = benchmark.groupby("run_id", dropna=False)
    frame = pd.DataFrame(
        {
            "runs": grouped.size(),
            "runs_ok": grouped["status"].apply(lambda s: int((s == "ok").sum())),
            "runs_skipped": grouped["status"].apply(lambda s: int((s == "skipped").sum())),
            "coverage": grouped["status"].apply(lambda s: float((s == "ok").mean())),
        }
    )
    extras = ok.groupby("run_id").agg(
        candidate_rate_median=("candidate_peak_rate_per_min", "median"),
        candidate_rate_p05=("candidate_peak_rate_per_min", lambda s: s.quantile(0.05)),
        candidate_rate_p95=("candidate_peak_rate_per_min", lambda s: s.quantile(0.95)),
        peaks_median=("n_candidate_peaks", "median"),
        interval_cv_median=("interval_cv", "median"),
        cardiac_ratio_median=("cardiac_band_ratio", "median"),
        dominant_freq_median=("dominant_frequency_hz", "median"),
        runtime_ms_median=("runtime_ms", "median"),
    )
    frame = frame.join(extras, how="left").reset_index()
    return frame.sort_values("run_id", kind="stable").reset_index(drop=True)


def skip_reason_summary(benchmark: pd.DataFrame) -> pd.DataFrame:
    if _empty_benchmark(benchmark):
        return pd.DataFrame(columns=["skip_reason", "runs", "recordings"])
    skipped = benchmark[benchmark["status"] != "ok"]
    frame = (
        skipped.groupby("skip_reason", dropna=False)
        .agg(runs=("run_id", "size"), recordings=("recording_key", "nunique"))
        .reset_index()
        .sort_values("runs", ascending=False)
    )
    return frame.reset_index(drop=True)


def run_consistency(benchmark: pd.DataFrame) -> pd.DataFrame:
    """Recordings where runs disagree strongly, used to locate instability."""
    columns = ["recording_key", "runs", "candidate_rate_min", "candidate_rate_max", "spread"]
    if _empty_benchmark(benchmark):
        return pd.DataFrame(columns=columns)
    ok = benchmark[benchmark["status"] == "ok"]
    if ok.empty:
        return pd.DataFrame(columns=columns)
    grouped = ok.groupby("recording_key")["candidate_peak_rate_per_min"]
    frame = pd.DataFrame(
        {
            "runs": grouped.size(),
            "candidate_rate_min": grouped.min(),
            "candidate_rate_max": grouped.max(),
        }
    )
    frame["spread"] = frame["candidate_rate_max"] - frame["candidate_rate_min"]
    return frame.sort_values("spread", ascending=False).reset_index()


def write_summaries(
    manifest: pd.DataFrame,
    benchmark: pd.DataFrame,
    out_dir: Path,
    benchmark_out_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Write manifest/QC summaries, and benchmark summaries if available.

    Benchmark tables are kept in a separate directory so that re-running the
    QC stage cannot overwrite results produced by a later benchmark stage.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark_out_dir = Path(benchmark_out_dir) if benchmark_out_dir is not None else out_dir

    tables = {
        "disposition": disposition_summary(manifest),
        "flags": flag_summary(manifest),
        "platform": platform_summary(manifest),
        "device": device_summary(manifest),
        "missing_files": missing_file_summary(manifest),
        "exclusions": exclusion_ledger(manifest),
        "fs_distribution": distribution_summary(manifest, "fs_median_hz"),
        "duration_distribution": distribution_summary(manifest, "duration_s"),
    }
    for name, frame in tables.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")

    if not _empty_benchmark(benchmark):
        benchmark_out_dir.mkdir(parents=True, exist_ok=True)
        benchmark_tables = {
            "variant": variant_summary(benchmark),
            "skip_reasons": skip_reason_summary(benchmark),
            "run_consistency": run_consistency(benchmark),
        }
        for name, frame in benchmark_tables.items():
            frame.to_csv(benchmark_out_dir / f"{name}.csv", index=False, encoding="utf-8")
        tables.update(benchmark_tables)

    return tables
