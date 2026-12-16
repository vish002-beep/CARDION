"""Dataset-level figures: distributions, coverage, and quality flags."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import COLORS, apply_style, save_figure


def _platform_series(manifest: pd.DataFrame, column: str) -> dict[str, pd.Series]:
    usable = manifest[manifest["has_scg"]].dropna(subset=[column])
    return {
        platform: usable.loc[usable["platform"] == platform, column].astype(float)
        for platform in ("ios", "android")
        if (usable["platform"] == platform).any()
    }


def sampling_rate_distribution(manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    series = _platform_series(manifest, "fs_median_hz")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [3, 1]})

    values_all = np.concatenate([v.values for v in series.values()]) if series else np.empty(0)
    if values_all.size:
        low = max(0.0, np.floor(values_all.min() / 10.0) * 10.0)
        high = np.ceil(values_all.max() / 10.0) * 10.0 + 10.0
    else:
        low, high = 60.0, 420.0
    bins = np.arange(low, high + 10.0, 10.0)
    ax = axes[0]
    for platform, values in series.items():
        ax.hist(values, bins=bins, alpha=0.55, label=f"{platform} (n={values.size})", color=COLORS.get(platform))
    ax.set_xlabel("Derived sampling rate (Hz)")
    ax.set_ylabel("Recordings")
    ax.set_title("Sampling rate by platform")
    ax.legend(loc="upper right")

    ax = axes[1]
    box_data = [values.values for values in series.values()]
    labels = list(series.keys())
    if box_data:
        ax.boxplot(box_data, tick_labels=labels, widths=0.55)
        ax.set_ylabel("Hz")
    ax.set_title("Median and spread")

    fig.tight_layout()
    return save_figure(fig, path)


def duration_distribution(manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    series = _platform_series(manifest, "duration_s")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    values_all = np.concatenate([v.values for v in series.values()]) if series else np.empty(0)
    if values_all.size:
        high = float(np.ceil(values_all.max() / 5.0) * 5.0) + 5.0
    else:
        high = 140.0
    bins = np.arange(0, high + 5.0, 5.0)
    for platform, values in series.items():
        ax.hist(values, bins=bins, alpha=0.55, label=f"{platform} (n={values.size})", color=COLORS.get(platform))
    ax.set_xlabel("Recording duration (s)")
    ax.set_ylabel("Recordings")
    ax.set_title("Recording duration by platform")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def sample_count_distribution(manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    counts = manifest["n_samples"].dropna().astype(int).value_counts().head(12)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar([str(v) for v in counts.index], counts.values, color=COLORS["raw"])
    ax.set_xlabel("Sample count")
    ax.set_ylabel("Recordings")
    ax.set_title("Most common sample counts (a recurring cap indicates truncation)")
    for index, value in enumerate(counts.values):
        ax.text(index, value, str(int(value)), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    return save_figure(fig, path)


def disposition_counts(manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    counts = manifest["disposition"].value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.barh([str(v) for v in counts.index], counts.values, color=COLORS["filtered"])
    ax.set_xlabel("Recordings")
    ax.set_title("Processing disposition")
    for index, value in enumerate(counts.values):
        ax.text(value, index, f" {int(value)}", va="center", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, path)


def flag_counts(flags: pd.DataFrame, manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    if flags.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No flags triggered", ha="center", va="center")
        ax.axis("off")
        return save_figure(fig, path)

    ordered = flags.iloc[::-1]
    colors = {
        "critical": COLORS["accent"],
        "major": COLORS["variant_b"],
        "minor": COLORS["variant_a"],
        "info": COLORS["raw"],
    }
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(ordered) + 1.6))
    ax.barh(
        ordered["flag"],
        ordered["recordings"],
        color=[colors.get(severity, COLORS["raw"]) for severity in ordered["severity"]],
    )
    total = max(len(manifest), 1)
    for index, (count, share) in enumerate(zip(ordered["recordings"], ordered["share"])):
        ax.text(count, index, f" {int(count)} ({share * 100:.0f}%)", va="center", fontsize=7)
    ax.set_xlabel("Recordings carrying the flag")
    ax.set_title("Quality flags (severity colour-coded)")
    ax.set_xlim(0, max(ordered["recordings"].max() * 1.25, total * 0.05))
    fig.tight_layout()
    return save_figure(fig, path)


def candidate_rate_by_run(variant: pd.DataFrame, path: Path) -> Path:
    apply_style()
    if variant.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No benchmark results", ha="center", va="center")
        ax.axis("off")
        return save_figure(fig, path)

    ordered = variant.sort_values("candidate_rate_median")
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(ordered) + 1.8))
    y = np.arange(len(ordered))
    ax.hlines(
        y,
        ordered["candidate_rate_p05"],
        ordered["candidate_rate_p95"],
        color=COLORS["grid"],
        linewidth=3,
        label="5th-95th percentile",
    )
    ax.plot(ordered["candidate_rate_median"], y, "o", color=COLORS["ink"], markersize=4, label="median")
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["run_id"], fontsize=7)
    ax.set_xlabel("Candidate peaks per minute of analysed signal")
    ax.set_title("Candidate peak rate by pipeline variant")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save_figure(fig, path)


def runtime_by_run(variant: pd.DataFrame, path: Path) -> Path:
    apply_style()
    if variant.empty:
        return candidate_rate_by_run(variant, path)
    ordered = variant.sort_values("runtime_ms_median")
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(ordered) + 1.6))
    ax.barh(ordered["run_id"], ordered["runtime_ms_median"], color=COLORS["variant_a"])
    ax.set_xlabel("Median processing time per recording (ms)")
    ax.set_title("Runtime by pipeline variant (desktop CPU, research harness)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return save_figure(fig, path)


def coverage_by_run(variant: pd.DataFrame, path: Path) -> Path:
    apply_style()
    if variant.empty:
        return candidate_rate_by_run(variant, path)
    ordered = variant.sort_values("coverage")
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(ordered) + 1.6))
    ax.barh(ordered["run_id"], ordered["coverage"] * 100, color=COLORS["filtered"])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Share of recordings producing an output (%)")
    ax.set_title("Variant coverage")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return save_figure(fig, path)


def widest_spread_recording(runs: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Recording with the largest min-to-max candidate rate across variants.

    Returns the recording key and its rows sorted by candidate rate. Selection
    is computed from the benchmark table so the figure cannot drift from the
    reported spread.
    """
    ok = runs[runs["status"] == "ok"] if "status" in runs.columns else runs
    required = {"recording_key", "run_id", "candidate_peak_rate_per_min"}
    if not required.issubset(ok.columns):
        return "", ok.iloc[0:0]
    ok = ok.dropna(subset=["candidate_peak_rate_per_min"])
    if ok.empty:
        return "", ok
    counts = ok.groupby("recording_key")["run_id"].nunique()
    n_runs = ok["run_id"].nunique()
    complete = counts[counts == n_runs].index if n_runs > 0 else counts.index
    if len(complete) == 0:
        complete = counts.index
    subset = ok[ok["recording_key"].isin(complete)]
    spread = subset.groupby("recording_key")["candidate_peak_rate_per_min"].agg(["min", "max"])
    spread["spread"] = spread["max"] - spread["min"]
    key = str(spread["spread"].idxmax())
    rows = subset[subset["recording_key"] == key].sort_values("candidate_peak_rate_per_min")
    return key, rows


def run_spread_example(runs: pd.DataFrame, path: Path) -> Path:
    """Bars for every variant on the recording where variants disagree most.

    The headline result of this phase is a spread, not a rate. A single
    recording drawn once per pipeline makes that spread visible without any
    claim about which bar is correct.
    """
    apply_style()
    key, rows = widest_spread_recording(runs)
    if rows.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No benchmark results", ha="center", va="center")
        ax.axis("off")
        return save_figure(fig, path)

    low = float(rows["candidate_peak_rate_per_min"].min())
    high = float(rows["candidate_peak_rate_per_min"].max())

    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rows) + 1.9))
    y = np.arange(len(rows))
    colors = [
        COLORS["filtered"] if low < v < high else COLORS["accent"]
        for v in rows["candidate_peak_rate_per_min"]
    ]
    ax.barh(y, rows["candidate_peak_rate_per_min"], color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(rows["run_id"], fontsize=7)
    for position, value in zip(y, rows["candidate_peak_rate_per_min"]):
        ax.text(value + high * 0.01, position, f"{value:.0f}", va="center", fontsize=7)
    ax.set_xlim(0, high * 1.12)
    ax.set_xlabel("Candidate peaks per minute of analysed signal")
    ax.set_title(
        f"{key} - the same recording under {len(rows)} pipelines "
        f"({low:.0f} to {high:.0f}/min)"
    )
    fig.tight_layout()
    return save_figure(fig, path)


def amplitude_vs_rate(manifest: pd.DataFrame, path: Path) -> Path:
    apply_style()
    usable = manifest[manifest["has_scg"]].dropna(subset=["amp_p999", "fs_median_hz"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for platform in ("ios", "android"):
        subset = usable[usable["platform"] == platform]
        if subset.empty:
            continue
        ax.scatter(
            subset["fs_median_hz"],
            subset["amp_p999"],
            s=14,
            alpha=0.6,
            label=platform,
            color=COLORS.get(platform),
            edgecolors="none",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Derived sampling rate (Hz, log)")
    ax.set_ylabel("99.9th percentile |acceleration| (assumed m/s², log)")
    ax.set_title("Amplitude against sampling rate")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)
