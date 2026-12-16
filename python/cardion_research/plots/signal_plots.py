"""Signal-level figures.

Exemplar recordings are *selected programmatically* from the manifest (largest
gap, highest duplicated-sample fraction, longest clean segment) rather than
hard-coded, so the figures cannot drift away from the data and the selection
rule is reported alongside the figure.

Peaks drawn on these figures are candidate peaks. Nothing here demonstrates
that a peak is a heartbeat.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import Config
from ..dsp.detrend import detrend_linear
from ..dsp.filters import apply_sos, design_bandpass_sos
from ..dsp.peaks import detect, envelope
from ..dsp.spectral import welch_psd
from ..io.csv_reader import read_signal_csv
from .style import COLORS, apply_style, save_figure


def select_exemplars(manifest: pd.DataFrame) -> dict[str, str]:
    """Choose figure exemplars from measured properties of the manifest.

    Every rule is deterministic and stated explicitly so the chosen recording
    can be audited. Ties are broken by ``recording_key``.
    """
    usable = manifest[
        (manifest["has_scg"].fillna(False).astype(bool))
        & (manifest["disposition"] != "excluded")
        & manifest["fs_median_hz"].notna()
    ].sort_values("recording_key", kind="stable")

    chosen: dict[str, str] = {}

    if not usable.empty:
        by_gap = usable.sort_values(["gap_max_s", "recording_key"], ascending=[False, True])
        chosen["largest_gap"] = str(by_gap.iloc[0]["recording_key"])

        by_duplicate = usable.sort_values(
            ["duplicate_sample_frac", "recording_key"], ascending=[False, True]
        )
        chosen["most_duplicated_samples"] = str(by_duplicate.iloc[0]["recording_key"])

        clean = usable[
            (usable["gap_count"].fillna(0) == 0)
            & (usable["duplicate_sample_frac"].fillna(0.0) < 0.01)
            & (usable["flatline_axis_count"].fillna(3) == 0)
        ]
        pool = clean if not clean.empty else usable
        by_duration = pool.sort_values(["duration_s", "recording_key"], ascending=[False, True])
        chosen["longest_clean"] = str(by_duration.iloc[0]["recording_key"])

        by_rate = usable.sort_values(["fs_median_hz", "recording_key"], ascending=[True, True])
        chosen["slowest_sampling"] = str(by_rate.iloc[0]["recording_key"])

    return chosen


def _load(manifest: pd.DataFrame, config: Config, key: str):
    row = manifest[manifest["recording_key"] == key]
    if row.empty:
        raise KeyError(f"recording {key!r} not present in manifest")
    record = row.iloc[0]
    data = read_signal_csv(Path(str(record["scg_path"])), config.base.required_columns)
    return data, float(record["fs_median_hz"]), record


def _time_axis(data, fs_hz: float) -> np.ndarray:
    return np.arange(data.n, dtype=np.float64) / fs_hz


def preprocessing_chain(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """Raw and band-passed magnitude with candidate peaks marked."""
    data, fs_hz, record = _load(manifest, config, key)
    t = _time_axis(data, fs_hz)
    x = data.channel("mag") - float(np.mean(data.channel("mag")))
    sos = design_bandpass_sos(fs_hz, config.dsp.band_wide[0], config.dsp.band_wide[1], config.dsp.filter_order)
    y, mode = apply_sos(x, sos, zero_phase=config.dsp.zero_phase)
    peaks = detect(y, fs_hz, detector="adaptive", refractory_s=config.dsp.refractory_s, k=1.0)

    env = envelope(y, fs_hz, smoothing_s=config.dsp.smoothing_s)
    scale = float(np.percentile(env, 95)) if env.size else 0.0
    env_scaled = (env / scale * float(np.max(np.abs(y)))) if scale > 0 else env

    window_s = 20.0
    limit = min(t.size, int(window_s * fs_hz))
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)

    axes[0].plot(t[:limit], x[:limit], color=COLORS["raw"], linewidth=0.7)
    axes[0].set_ylabel("a (assumed m/s²)")
    axes[0].set_title(f"{key} - detrended magnitude, fs = {fs_hz:.2f} Hz")

    axes[1].plot(t[:limit], y[:limit], color=COLORS["filtered"], linewidth=0.8, label="band-pass")
    axes[1].plot(
        t[:limit],
        env_scaled[:limit],
        color=COLORS["raw"],
        linewidth=0.9,
        linestyle="--",
        label="analytic envelope (scaled)",
    )
    inside = peaks.indices[peaks.indices < limit]
    if inside.size:
        axes[1].plot(
            inside / fs_hz,
            env_scaled[inside],
            "o",
            color=COLORS["accent"],
            markersize=3.5,
            label=f"candidate peaks (n={inside.size} in view, envelope maxima)",
        )
    axes[1].set_xlabel("Elapsed time within recording (s)")
    axes[1].set_ylabel("a (assumed m/s²)")
    axes[1].set_title(
        f"{config.dsp.band_wide[0]}-{config.dsp.band_wide[1]} Hz, order {config.dsp.filter_order}, {mode}"
    )
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    return save_figure(fig, path)


def variant_comparison(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """The same recording through four preprocessing variants."""
    data, fs_hz, _ = _load(manifest, config, key)
    t = _time_axis(data, fs_hz)
    mag = data.channel("mag") - float(np.mean(data.channel("mag")))

    variants = [
        ("raw", mag),
        ("linear detrend", detrend_linear(mag)),
    ]
    for label, band in (("0.5-30 Hz", config.dsp.band_wide), ("20-50 Hz", config.dsp.band_morph)):
        if band[1] < fs_hz / 2.0:
            sos = design_bandpass_sos(fs_hz, band[0], band[1], config.dsp.filter_order)
            filtered, _ = apply_sos(mag, sos, zero_phase=config.dsp.zero_phase)
            variants.append((label, filtered))

    window_s = 12.0
    limit = min(t.size, int(window_s * fs_hz))
    fig, axes = plt.subplots(len(variants), 1, figsize=(9, 1.5 * len(variants) + 0.9), sharex=True)
    if len(variants) == 1:
        axes = [axes]
    for ax, (label, values) in zip(axes, variants):
        ax.plot(t[:limit], values[:limit], linewidth=0.7, color=COLORS["ink"])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    axes[-1].set_xlabel("Elapsed time within recording (s)")
    axes[0].set_title(f"{key} - preprocessing variants compared on the same window")
    fig.tight_layout()
    return save_figure(fig, path)


def spectrum_comparison(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """Welch PSD of raw magnitude against the band-passed trace."""
    data, fs_hz, _ = _load(manifest, config, key)
    mag = data.channel("mag") - float(np.mean(data.channel("mag")))
    sos = design_bandpass_sos(fs_hz, config.dsp.band_wide[0], config.dsp.band_wide[1], config.dsp.filter_order)
    filtered, _ = apply_sos(mag, sos, zero_phase=config.dsp.zero_phase)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for label, values, colour in (
        ("detrended magnitude", mag, COLORS["raw"]),
        (f"band-pass {config.dsp.band_wide[0]}-{config.dsp.band_wide[1]} Hz", filtered, COLORS["filtered"]),
    ):
        frequencies, power = welch_psd(values, fs_hz, nperseg_s=8.0)
        ax.semilogy(frequencies, np.maximum(power, 1e-18), color=colour, linewidth=1.0, label=label)

    ax.axvspan(0.8, 2.0, color=COLORS["accent"], alpha=0.08)
    ax.text(1.35, ax.get_ylim()[0] * 1.4, "cardiac-rate band", fontsize=7, ha="center", color=COLORS["accent"])
    ax.set_xlim(0, min(50.0, fs_hz / 2.0))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (assumed (m/s²)²/Hz)")
    ax.set_title(f"{key} - power spectral density")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save_figure(fig, path)


def duplicate_sample_evidence(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """Show repeated sample vectors, which the sampling rate alone hides."""
    data, fs_hz, record = _load(manifest, config, key)
    t = _time_axis(data, fs_hz)
    mag = data.channel("mag")

    same = np.all(np.diff(data.stacked(), axis=0) == 0.0, axis=1)
    repeated = np.zeros(t.size, dtype=bool)
    repeated[1:] = same

    # Panel 1: sample-by-sample view. A value that arrives twice in a row makes
    # the trace hold for two timestamps.
    zoom = min(t.size, 24)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})

    ax = axes[0]
    ax.plot(t[:zoom] * 1000.0, mag[:zoom], color=COLORS["raw"], linewidth=0.8, zorder=1)
    ax.plot(
        t[:zoom][~repeated[:zoom]] * 1000.0,
        mag[:zoom][~repeated[:zoom]],
        "o",
        markersize=4.0,
        color=COLORS["filtered"],
        label="new sample",
        zorder=2,
    )
    ax.plot(
        t[:zoom][repeated[:zoom]] * 1000.0,
        mag[:zoom][repeated[:zoom]],
        "o",
        markersize=4.0,
        color=COLORS["accent"],
        label="identical to previous sample",
        zorder=3,
    )
    ax.set_xlabel("Elapsed time within recording (ms)")
    ax.set_ylabel("|a| (assumed m/s²)")
    ax.set_title(f"First {zoom} samples at nominal {fs_hz:.1f} Hz")

    # Panel 2: length of each run of identical consecutive sample values. A run
    # length of two means every value is delivered twice.
    runs: list[int] = []
    current = 1
    for flag in same:
        if flag:
            current += 1
        else:
            runs.append(current)
            current = 1
    runs.append(current)
    lengths, counts = np.unique(np.array(runs, dtype=int), return_counts=True)
    mean_run = float(np.mean(runs)) if runs else 1.0

    ax = axes[1]
    ax.bar(lengths, counts, color=COLORS["variant_a"], width=0.6)
    ax.set_xlabel("Run length of identical consecutive samples")
    ax.set_ylabel("Runs")
    ax.set_title(f"Mean run {mean_run:.2f} -> effective rate ~{fs_hz / mean_run:.1f} Hz")
    ax.set_xticks(lengths)
    for x, y in zip(lengths, counts):
        ax.text(x, y, str(int(y)), ha="center", va="bottom", fontsize=7)

    fig.suptitle(f"{key} - nominal fs {fs_hz:.2f} Hz, but samples repeat", fontsize=10)
    fig.tight_layout()
    return save_figure(fig, path)


def gap_evidence(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """Show an inter-sample gap in the timestamp stream."""
    data, fs_hz, record = _load(manifest, config, key)
    dt = np.diff(data.time_ns.astype(np.int64)) / 1e9
    median_dt = float(np.median(dt))
    index = int(np.argmax(dt))

    t = (data.time_ns.astype(np.int64) - int(data.time_ns[0])) / 1e9
    lo = max(0, index - int(15 * fs_hz))
    hi = min(t.size, index + int(15 * fs_hz))

    fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=False)
    axes[0].plot(t[lo:hi], data.channel("mag")[lo:hi], color=COLORS["raw"], linewidth=0.8)
    axes[0].axvline(t[index], color=COLORS["accent"], linewidth=1.0)
    axes[0].set_ylabel("|a| (assumed m/s²)")
    axes[0].set_title(
        f"{key} - gap of {dt[index]:.3f} s at t = {t[index]:.2f} s (median interval {median_dt * 1000:.1f} ms)"
    )

    around = slice(max(0, index - 200), min(dt.size, index + 200))
    axes[1].plot(np.arange(dt.size)[around], dt[around] * 1000.0, color=COLORS["filtered"], linewidth=0.8)
    axes[1].axvline(index, color=COLORS["accent"], linewidth=1.0)
    axes[1].set_ylabel("Interval (ms)")
    axes[1].set_xlabel("Sample index around the gap")
    axes[1].set_title(f"Total gap count in this recording: {int(record['gap_count'])}")
    fig.tight_layout()
    return save_figure(fig, path)


def causal_vs_zero_phase(manifest: pd.DataFrame, config: Config, key: str, path: Path) -> Path:
    """Quantify the timing cost of causal filtering.

    Causal filtering is what a real-time implementation can do; zero-phase
    filtering is only possible offline. The cost is measured on the quantity
    that matters downstream: the shift in *detected candidate peak* times, not
    a broadband cross-correlation, which is dominated by high-frequency content
    that the filter barely delays.
    """
    data, fs_hz, _ = _load(manifest, config, key)
    mag = data.channel("mag") - float(np.mean(data.channel("mag")))
    sos = design_bandpass_sos(fs_hz, config.dsp.band_wide[0], config.dsp.band_wide[1], config.dsp.filter_order)

    zero_phase, _ = apply_sos(mag, sos, zero_phase=True)
    causal, _ = apply_sos(mag, sos, zero_phase=False)

    peaks_zero = detect(zero_phase, fs_hz, detector="adaptive", refractory_s=config.dsp.refractory_s, k=1.0)
    peaks_causal = detect(causal, fs_hz, detector="adaptive", refractory_s=config.dsp.refractory_s, k=1.0)

    shifts_ms = np.empty(0, dtype=np.float64)
    if peaks_zero.n and peaks_causal.n:
        reference = peaks_zero.times_s
        position = np.searchsorted(reference, peaks_causal.times_s)
        left = np.clip(position - 1, 0, reference.size - 1)
        right = np.clip(position, 0, reference.size - 1)
        nearest = np.where(
            np.abs(peaks_causal.times_s - reference[left]) <= np.abs(peaks_causal.times_s - reference[right]),
            left,
            right,
        )
        # Match inside less than the 0.3 s refractory period so a match cannot
        # bind to an adjacent candidate peak.
        tolerance_s = 0.25
        matched = np.abs(peaks_causal.times_s - reference[nearest]) <= tolerance_s
        shifts_ms = (peaks_causal.times_s[matched] - reference[nearest][matched]) * 1000.0

    median_shift = float(np.median(shifts_ms)) if shifts_ms.size else float("nan")
    iqr_shift = (
        float(np.percentile(shifts_ms, 75) - np.percentile(shifts_ms, 25)) if shifts_ms.size else float("nan")
    )

    t = np.arange(min(zero_phase.size, causal.size), dtype=np.float64) / fs_hz
    window = min(t.size, int(4.0 * fs_hz))
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6))

    ax = axes[0]
    ax.plot(t[:window], zero_phase[:window], color=COLORS["filtered"], linewidth=1.0, label="zero-phase (offline only)")
    ax.plot(
        t[:window],
        causal[:window],
        color=COLORS["accent"],
        linewidth=1.0,
        alpha=0.85,
        label="causal (real-time capable)",
    )
    ax.set_xlabel("Elapsed time within recording (s)")
    ax.set_ylabel("a (assumed m/s²)")
    ax.set_title(f"{key} - first {window / fs_hz:.0f} s of the band-passed trace")
    ax.legend(loc="upper right")

    ax = axes[1]
    if shifts_ms.size:
        ax.hist(shifts_ms, bins=40, color=COLORS["variant_a"])
        ax.axvline(median_shift, color=COLORS["ink"], linewidth=1.0)
        ax.text(median_shift, ax.get_ylim()[1] * 0.9, f" median {median_shift:+.0f} ms", fontsize=8)
    else:
        ax.text(0.5, 0.5, "causal and zero-phase peaks agree exactly", ha="center", va="center")
        ax.axis("off")
    ax.set_xlabel("Causal minus zero-phase peak time (ms)")
    ax.set_ylabel("Candidate peaks")
    ax.set_title(
        f"median {median_shift:+.0f} ms, IQR {iqr_shift:.0f} ms, n = {shifts_ms.size} matched candidate peaks"
    )
    fig.tight_layout()
    return save_figure(fig, path)


def make_signal_figures(
    manifest: pd.DataFrame,
    config: Config,
    out_dir: Path,
    selection_out: Path,
) -> dict[str, Path]:
    """Render every signal-level figure for the selected exemplars."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = select_exemplars(manifest)

    Path(selection_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(selection_out).open("w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2, sort_keys=True)
        handle.write("\n")

    produced: dict[str, Path] = {}
    if "longest_clean" in selection:
        key = selection["longest_clean"]
        produced["preprocessing_chain"] = preprocessing_chain(
            manifest, config, key, out_dir / "preprocessing_chain.png"
        )
        produced["variant_comparison"] = variant_comparison(
            manifest, config, key, out_dir / "variant_comparison.png"
        )
        produced["spectrum_comparison"] = spectrum_comparison(
            manifest, config, key, out_dir / "spectrum_comparison.png"
        )
        produced["causal_vs_zero_phase"] = causal_vs_zero_phase(
            manifest, config, key, out_dir / "causal_vs_zero_phase.png"
        )
    if "most_duplicated_samples" in selection:
        produced["duplicated_samples"] = duplicate_sample_evidence(
            manifest,
            config,
            selection["most_duplicated_samples"],
            out_dir / "duplicated_samples.png",
        )
    if "largest_gap" in selection:
        produced["gap_evidence"] = gap_evidence(
            manifest, config, selection["largest_gap"], out_dir / "gap_evidence.png"
        )
    return produced
