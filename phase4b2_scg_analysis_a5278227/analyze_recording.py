#!/usr/bin/env python3
"""Read-only analysis of the exported CARDION SCG hardware recording.

Reads the archive in memory; never modifies the archive or project sources.
Writes plots and the requested report into this dedicated output directory.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

ARCHIVE = Path(r"C:\Users\varni\Downloads\cardion_scg_a5278227_diagnostics.zip")
OUT = Path(r"C:\Vishranth\Projects\Cardion\phase4b2_scg_analysis_a5278227")
REPORT_NAME = "CARDION_PHASE_4B_2_RAW_SCG_ANALYSIS.md"
SUMMARY_NAME = "analysis_summary.json"

if not ARCHIVE.is_file():
    raise SystemExit(f"Required archive not found: {ARCHIVE}")

OUT.mkdir(parents=True, exist_ok=True)
for target in (OUT / REPORT_NAME, OUT / SUMMARY_NAME):
    if target.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {target}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


archive_sha = sha256_file(ARCHIVE)
with zipfile.ZipFile(ARCHIVE, "r") as zf:
    entries = [(i.filename, i.file_size) for i in zf.infolist()]
    raw_text = zf.read("scg_raw.csv").decode("utf-8")
    diagnostic = json.loads(zf.read("diagnostic_report.json").decode("utf-8"))

rows = list(csv.reader(io.StringIO(raw_text)))
header = rows[0]
if header != ["timestamp_s", "accelerometer_x", "accelerometer_y", "accelerometer_z"]:
    raise SystemExit(f"Unexpected CSV header: {header}")

data = rows[1:]
bad_rows = 0
missing_rows = 0
parsed = []
for r in data:
    if len(r) != 4 or any(v == "" for v in r):
        missing_rows += 1
        bad_rows += 1
        continue
    try:
        parsed.append([float(v) for v in r])
    except ValueError:
        bad_rows += 1

if bad_rows:
    raise SystemExit(f"Found {bad_rows} unparseable/missing CSV rows; cannot treat as clean recording")

arr = np.asarray(parsed, dtype=np.float64)
t = arr[:, 0]
xyz = arr[:, 1:4]
x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
n = len(t)
duration = float(t[-1] - t[0])
dt = np.diff(t)
mean_interval = float(np.mean(dt))
median_interval = float(np.median(dt))
std_interval = float(np.std(dt, ddof=0))
min_interval = float(np.min(dt))
max_interval = float(np.max(dt))
mean_rate = 1.0 / mean_interval
median_rate = 1.0 / median_interval
fs = mean_rate  # quasi-uniform recording; used for exploratory spectral analysis
n_duplicates = int(np.sum(dt == 0.0))
n_nonmonotonic = int(np.sum(dt < 0.0))
strictly_increasing = bool(np.all(dt > 0.0))

# Engine nominal contract (Phase 4B.1) for comparison.
nominal_fs = 50.0
nominal_dt = 1.0 / nominal_fs
gap_threshold = max(3.0 * nominal_dt, 0.05)
irregular_threshold = 0.25 * nominal_dt
n_gap_boundaries = int(np.sum(dt > gap_threshold))
deviations = np.abs(dt - nominal_dt)
n_irregular_boundaries = int(np.sum((dt <= gap_threshold) & (deviations > irregular_threshold)))
max_interval_ratio = max_interval / min_interval

# Axis statistics.
def pct(a, q):
    return float(np.percentile(a, q))


def axis_stats(a):
    mean = float(np.mean(a))
    median = float(np.median(a))
    centered = a - mean
    std = float(np.std(a, ddof=0))
    return {
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": mean,
        "median": median,
        "std": std,
        "rms": float(np.sqrt(np.mean(a * a))),
        "p1": pct(a, 1),
        "p5": pct(a, 5),
        "p25": pct(a, 25),
        "p50": pct(a, 50),
        "p75": pct(a, 75),
        "p95": pct(a, 95),
        "p99": pct(a, 99),
        "peak_to_peak": float(np.max(a) - np.min(a)),
        "range": float(np.max(a) - np.min(a)),
        "dynamic_std": std,
        "dynamic_rms": float(np.sqrt(np.mean(centered * centered))),
    }


stats_x = axis_stats(x)
stats_y = axis_stats(y)
stats_z = axis_stats(z)
magnitude = np.sqrt(x * x + y * y + z * z)
stats_mag = axis_stats(magnitude)
mean_vector = np.mean(xyz, axis=0)
mean_vector_mag = float(np.linalg.norm(mean_vector))

# Clipping/suspicious repetition checks (sensor full range is not exported).
def repetition_diagnostics(a):
    # Longest run of exactly equal consecutive samples and most frequent value count.
    max_run = 1
    run = 1
    for i in range(1, len(a)):
        if a[i] == a[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    values, counts = np.unique(a, return_counts=True)
    return {
        "unique_values": int(values.size),
        "longest_identical_run": int(max_run),
        "most_frequent_value": float(values[int(np.argmax(counts))]),
        "most_frequent_count": int(np.max(counts)),
    }


repeat_x = repetition_diagnostics(x)
repeat_y = repetition_diagnostics(y)
repeat_z = repetition_diagnostics(z)

# First differences and largest vector/axis steps (transient observations).
steps = np.sqrt(
    np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2
)
top_step_idx = np.argsort(steps)[-10:][::-1]
top_steps = [
    {
        "index": int(i),
        "time_s": float(t[i + 1] - t[0]),
        "absolute_timestamp_s": float(t[i + 1]),
        "vector_step_m_s2": float(steps[i]),
        "x_step": float(x[i + 1] - x[i]),
        "y_step": float(y[i + 1] - y[i]),
        "z_step": float(z[i + 1] - z[i]),
    }
    for i in top_step_idx
]

# Non-overlapping 5 s windows for sampling stability and time-domain statistics.
window_s = 5.0
window_rows = []
window_start = 0.0
while window_start < duration - 1e-9:
    window_stop = min(window_start + window_s, duration)
    mask = (t - t[0] >= window_start) & (t - t[0] < window_stop + (1e-12 if window_stop == duration else 0))
    idx = np.flatnonzero(mask)
    if idx.size:
        tw = t[idx]
        xw, yw, zw = x[idx], y[idx], z[idx]
        mw = magnitude[idx]
        xyz_w = xyz[idx]
        mu = np.mean(xyz_w, axis=0)
        dyn = xyz_w - mu
        vec_dyn_rms = float(np.sqrt(np.mean(np.sum(dyn * dyn, axis=1))))
        # Orientation difference of this window's mean vector from global mean vector.
        angle = math.degrees(
            math.acos(
                max(-1.0, min(1.0, float(np.dot(mu, mean_vector)) / (np.linalg.norm(mu) * mean_vector_mag)))
            )
        ) if np.linalg.norm(mu) > 0 and mean_vector_mag > 0 else 0.0
        dt_w = np.diff(tw)
        window_rows.append(
            {
                "start_s": float(tw[0] - t[0]),
                "end_s": float(tw[-1] - t[0]),
                "n": int(idx.size),
                "mean_rate_hz": float((idx.size - 1) / (tw[-1] - tw[0])) if tw.size > 1 else None,
                "dt_mean_s": float(np.mean(dt_w)) if dt_w.size else None,
                "dt_min_s": float(np.min(dt_w)) if dt_w.size else None,
                "dt_max_s": float(np.max(dt_w)) if dt_w.size else None,
                "x_mean": float(np.mean(xw)),
                "x_std": float(np.std(xw)),
                "y_mean": float(np.mean(yw)),
                "y_std": float(np.std(yw)),
                "z_mean": float(np.mean(zw)),
                "z_std": float(np.std(zw)),
                "mag_mean": float(np.mean(mw)),
                "mag_std": float(np.std(mw)),
                "mag_min": float(np.min(mw)),
                "mag_max": float(np.max(mw)),
                "vector_dynamic_rms": vec_dyn_rms,
                "mean_vector_angle_deg": angle,
            }
        )
    window_start += window_s

full_windows = [w for w in window_rows if w["n"] > 10 and w["end_s"] - w["start_s"] > 4.5]
window_rates = [w["mean_rate_hz"] for w in full_windows if w["mean_rate_hz"] is not None]

# Quietest 10 s continuous interval: minimize vector dynamic RMS around the window mean vector.
quiet_window_s = 10.0
best = None
sliding_results = []
candidate_start = 0.0
while candidate_start + quiet_window_s <= duration + 1e-9:
    i0 = int(np.searchsorted(t, t[0] + candidate_start, side="left"))
    i1 = int(np.searchsorted(t, t[0] + candidate_start + quiet_window_s, side="right"))
    if i1 - i0 >= 8:
        xyz_w = xyz[i0:i1]
        mu = np.mean(xyz_w, axis=0)
        dyn = xyz_w - mu
        r = float(np.sqrt(np.mean(np.sum(dyn * dyn, axis=1))))
        item = (r, candidate_start, i0, i1, mu)
        sliding_results.append(item)
        if best is None or r < best[0]:
            best = item
    candidate_start += 0.25
quiet_rms, quiet_start, quiet_i0, quiet_i1, quiet_mu = best
quiet_t = t[quiet_i0:quiet_i1] - t[0]
quiet_xyz = xyz[quiet_i0:quiet_i1]
quiet_mag = magnitude[quiet_i0:quiet_i1]
quiet_x = quiet_xyz[:, 0]
quiet_y = quiet_xyz[:, 1]
quiet_z = quiet_xyz[:, 2]
quiet_axis_stats = {
    "x": axis_stats(quiet_x),
    "y": axis_stats(quiet_y),
    "z": axis_stats(quiet_z),
    "magnitude": axis_stats(quiet_mag),
}
quiet_info = {
    "criterion": (
        "Sliding 10.0 s windows (0.25 s start step); minimize RMS of vector dynamic "
        "acceleration sqrt(mean(((a - window_mean_vector)^2 sum over axes)))"
    ),
    "window_start_s": float(quiet_t[0]),
    "window_end_s": float(quiet_t[-1]),
    "start_index": int(quiet_i0),
    "stop_index_exclusive": int(quiet_i1),
    "n_samples": int(quiet_i1 - quiet_i0),
    "vector_dynamic_rms_m_s2": float(quiet_rms),
    "mean_vector": [float(v) for v in quiet_mu],
    "axis_stats": quiet_axis_stats,
}

# Exploratory spectral analysis (Welch, linear detrend, Hann window).
nperseg = 1024
noverlap = 512
detrend = "linear"
window_name = "hann"
freq_resolution = fs / nperseg
nyquist = fs / 2.0
freq_welch = None
welch = {}
for name, series in (("x", x), ("y", y), ("z", z), ("magnitude", magnitude)):
    f, p = signal.welch(
        series,
        fs=fs,
        window=window_name,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
        scaling="density",
        return_onesided=True,
    )
    freq_welch = f
    welch[name] = p

bands = [
    ("0.0-0.5 Hz", 0.0, 0.5),
    ("0.5-4.0 Hz", 0.5, 4.0),
    ("4.0-10.0 Hz", 4.0, 10.0),
    ("10.0-30.0 Hz", 10.0, 30.0),
    ("0.5-30.0 Hz (configured band)", 0.5, 30.0),
    ("30.0-Nyquist Hz", 30.0, nyquist),
    ("0.5-Nyquist Hz", 0.5, nyquist),
]
band_results = {}
for name, p in welch.items():
    total_power = float(np.trapezoid(p, freq_welch))
    rows_band = []
    for label, lo, hi in bands:
        mask = (freq_welch >= lo) & (freq_welch < hi if hi < nyquist else freq_welch <= hi)
        if np.count_nonzero(mask) >= 2:
            power = float(np.trapezoid(p[mask], freq_welch[mask]))
        else:
            power = float(np.sum(p[mask]) * freq_resolution) if np.any(mask) else 0.0
        rows_band.append(
            {
                "label": label,
                "low_hz": lo,
                "high_hz": hi,
                "power": power,
                "percent_of_total": (power / total_power * 100.0) if total_power > 0 else None,
            }
        )
    band_results[name] = rows_band

# Dominant local peaks in Welch PSD within 0.3-30 Hz.
def top_peaks(freqs, psd, low=0.3, high=30.0, max_count=5):
    mask = (freqs >= low) & (freqs <= high)
    f_sub = freqs[mask]
    p_sub = psd[mask]
    peak_idx, props = signal.find_peaks(p_sub, distance=3)
    if peak_idx.size == 0:
        peak_idx = np.array([int(np.argmax(p_sub))])
    order = peak_idx[np.argsort(p_sub[peak_idx])[-max_count:]][::-1]
    result = []
    for idx in order:
        # Parabolic interpolation around the peak bin for a descriptive peak frequency.
        if 0 < idx < len(p_sub) - 1:
            y0, y1, y2 = p_sub[idx - 1], p_sub[idx], p_sub[idx + 1]
            denom = y0 - 2 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
            delta = max(-0.5, min(0.5, float(delta)))
        else:
            delta = 0.0
        peak_freq = float(f_sub[idx] + delta * freq_resolution)
        result.append(
            {
                "frequency_hz": peak_freq,
                "period_s": float(1.0 / peak_freq) if peak_freq > 0 else None,
                "psd": float(p_sub[idx]),
                "psd_db": float(10.0 * math.log10(p_sub[idx])) if p_sub[idx] > 0 else None,
            }
        )
    return result


peak_results = {
    name: top_peaks(freq_welch, p) for name, p in welch.items()
}

# High-frequency floor proxy and peak-to-floor ratio.
floor_results = {}
for name, p in welch.items():
    mask_floor = (freq_welch >= 35.0) & (freq_welch <= 55.0)
    mask_band = (freq_welch >= 0.5) & (freq_welch <= 30.0)
    floor_median = float(np.median(p[mask_floor])) if np.any(mask_floor) else float("nan")
    peak_band = float(np.max(p[mask_band])) if np.any(mask_band) else float("nan")
    floor_results[name] = {
        "floor_band_hz": "35-55 Hz",
        "floor_median_psd": floor_median,
        "peak_0.5_30_psd": peak_band,
        "peak_to_floor_ratio": peak_band / floor_median if floor_median and floor_median > 0 else None,
        "peak_to_floor_db": (
            10.0 * math.log10(peak_band / floor_median)
            if floor_median and floor_median > 0 and peak_band > 0
            else None
        ),
    }

# Spectral consistency over non-overlapping 10 s windows and sliding 10 s windows (5 s step).
def window_psd(seg, nperseg_local=1024, overlap_local=512):
    f, p = signal.welch(
        seg,
        fs=fs,
        window=window_name,
        nperseg=min(nperseg_local, len(seg)),
        noverlap=min(overlap_local, max(0, len(seg) - 1)),
        detrend=detrend,
        scaling="density",
        return_onesided=True,
    )
    return f, p


spectral_consistency = {}
for name, series in (("x", x), ("y", y), ("z", z)):
    window_results = []
    start = 0.0
    psd_vectors = []
    while start + 10.0 <= duration + 1e-9:
        i0 = int(np.searchsorted(t, t[0] + start, side="left"))
        i1 = int(np.searchsorted(t, t[0] + start + 10.0, side="right"))
        seg = series[i0:i1]
        fw, pw = window_psd(seg)
        band_mask = (fw >= 0.5) & (fw <= 30.0)
        p_band = pw[band_mask]
        f_band = fw[band_mask]
        dom_idx = int(np.argmax(p_band))
        total = float(np.trapezoid(pw, fw))
        band_power = float(np.trapezoid(pw[band_mask], fw[band_mask]))
        band_power_4_10 = float(
            np.trapezoid(
                pw[(fw >= 4.0) & (fw <= 10.0)], fw[(fw >= 4.0) & (fw <= 10.0)]
            )
        )
        band_power_10_30 = float(
            np.trapezoid(
                pw[(fw >= 10.0) & (fw <= 30.0)], fw[(fw >= 10.0) & (fw <= 30.0)]
            )
        )
        window_results.append(
            {
                "start_s": start,
                "end_s": start + 10.0,
                "n": int(i1 - i0),
                "dominant_freq_0.5_30_hz": float(f_band[dom_idx]),
                "band_0.5_30_power": band_power,
                "band_0.5_30_fraction": band_power / total if total > 0 else None,
                "band_0.5_4_power": float(
                    np.trapezoid(
                        pw[(fw >= 0.5) & (fw <= 4.0)],
                        fw[(fw >= 0.5) & (fw <= 4.0)],
                    )
                ),
                "band_4_10_power": band_power_4_10,
                "band_10_30_power": band_power_10_30,
            }
        )
        psd_vectors.append(p_band)
        start += 10.0
    corr_matrix = np.corrcoef(np.vstack(psd_vectors)) if len(psd_vectors) > 1 else np.array([[1.0]])
    upper = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
    spectral_consistency[name] = {
        "n_windows": len(window_results),
        "windows": window_results,
        "pairwise_psd_correlation_min": float(np.min(upper)) if upper.size else None,
        "pairwise_psd_correlation_median": float(np.median(upper)) if upper.size else None,
        "pairwise_psd_correlation_max": float(np.max(upper)) if upper.size else None,
    }

# Cross-axis coherence in bands.
coherence = {}
pairs = [("x", "y"), ("x", "z"), ("y", "z")]
for a_name, b_name in pairs:
    a_series = {"x": x, "y": y, "z": z}[a_name]
    b_series = {"x": x, "y": y, "z": z}[b_name]
    f_coh, c_coh = signal.coherence(
        a_series,
        b_series,
        fs=fs,
        window=window_name,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
    )
    entry = {"frequencies": f_coh, "coherence": c_coh}
    for label, lo, hi in (
        ("0.5-4.0 Hz", 0.5, 4.0),
        ("4.0-10.0 Hz", 4.0, 10.0),
        ("10.0-30.0 Hz", 10.0, 30.0),
        ("30.0-Nyquist Hz", 30.0, nyquist),
    ):
        mask = (f_coh >= lo) & (f_coh <= hi)
        coherence[f"{a_name}-{b_name} {label}"] = (
            float(np.mean(c_coh[mask])) if np.any(mask) else None
        )
    coherence[f"{a_name}-{b_name}"] = entry

# Spectral band timelines for sliding 10 s windows (5 s step), for a plot.
band_timeline = {"centers": [], "bands": {
    "0.0-0.5 Hz": [],
    "0.5-4.0 Hz": [],
    "4.0-10.0 Hz": [],
    "10.0-30.0 Hz": [],
    "30.0-Nyquist Hz": [],
}}
center = 0.0
start = 0.0
while start + 10.0 <= duration + 1e-9:
    i0 = int(np.searchsorted(t, t[0] + start, side="left"))
    i1 = int(np.searchsorted(t, t[0] + start + 10.0, side="right"))
    fw, pw = window_psd(z[i0:i1])
    total = float(np.trapezoid(pw, fw))
    band_timeline["centers"].append(float(start + 5.0))
    for label, lo, hi in (
        ("0.0-0.5 Hz", 0.0, 0.5),
        ("0.5-4.0 Hz", 0.5, 4.0),
        ("4.0-10.0 Hz", 4.0, 10.0),
        ("10.0-30.0 Hz", 10.0, 30.0),
        ("30.0-Nyquist Hz", 30.0, nyquist),
    ):
        mask = (fw >= lo) & (fw <= hi)
        power = float(np.trapezoid(pw[mask], fw[mask])) if np.count_nonzero(mask) >= 2 else 0.0
        band_timeline["bands"][label].append((power / total * 100.0) if total > 0 else 0.0)
    start += 5.0

# Plots.
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
rel_t = t - t[0]


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=140)
    plt.close(fig)


# 1. Complete raw X/Y/Z three-panel waveform.
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for ax, vals, label, color in zip(
    axes, (x, y, z), ("X (m/s^2)", "Y (m/s^2)", "Z (m/s^2)"), ("#1f77b4", "#ff7f0e", "#2ca02c")
):
    ax.plot(rel_t, vals, linewidth=0.55, color=color)
    ax.set_ylabel(label)
axes[-1].set_xlabel("Elapsed recorded time (s)")
fig.suptitle("SCG raw accelerometer X/Y/Z - complete recording (6469 samples, ~51.888 s)", fontsize=12)
savefig(fig, "01_raw_xyz_complete.png")

# 2. Complete magnitude.
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(rel_t, magnitude, linewidth=0.6, color="#9467bd", label="|a| total acceleration")
ax.axhline(float(np.mean(magnitude)), color="black", linestyle="--", linewidth=0.8, label="mean |a|")
ax.set_xlabel("Elapsed recorded time (s)")
ax.set_ylabel("Acceleration magnitude (m/s^2)")
ax.set_title("SCG raw acceleration magnitude - complete recording")
ax.legend(loc="best")
savefig(fig, "02_acceleration_magnitude_complete.png")

# 3-5. Individual axis plots.
for idx, (vals, label, color, fname) in enumerate(
    (
        (x, "X", "#1f77b4", "03_axis_x_complete.png"),
        (y, "Y", "#ff7f0e", "04_axis_y_complete.png"),
        (z, "Z", "#2ca02c", "05_axis_z_complete.png"),
    ),
    start=3,
):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(rel_t, vals, linewidth=0.55, color=color)
    ax.axhline(float(np.mean(vals)), color="black", linestyle="--", linewidth=0.8, label="mean")
    ax.set_xlabel("Elapsed recorded time (s)")
    ax.set_ylabel(f"{label} (m/s^2)")
    ax.set_title(f"SCG raw accelerometer {label}-axis - complete recording")
    ax.legend(loc="best")
    savefig(fig, fname)

# 6. Windowed statistics (5 s windows).
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
centers = [(w["start_s"] + w["end_s"]) / 2.0 for w in window_rows]
axes[0, 0].plot(centers, [w["mag_mean"] for w in window_rows], marker="o", label="magnitude mean")
axes[0, 0].plot(centers, [w["mag_std"] for w in window_rows], marker="s", label="magnitude std")
axes[0, 0].set_title("5 s window magnitude mean/std")
axes[0, 0].set_xlabel("Window center (s)")
axes[0, 0].set_ylabel("m/s^2")
axes[0, 0].legend()
axes[0, 1].plot(centers, [w["x_std"] for w in window_rows], marker="o", label="X std")
axes[0, 1].plot(centers, [w["y_std"] for w in window_rows], marker="s", label="Y std")
axes[0, 1].plot(centers, [w["z_std"] for w in window_rows], marker="^", label="Z std")
axes[0, 1].set_title("5 s window per-axis std")
axes[0, 1].set_xlabel("Window center (s)")
axes[0, 1].set_ylabel("m/s^2")
axes[0, 1].legend()
axes[1, 0].plot(centers, [w["x_mean"] for w in window_rows], marker="o", label="X mean")
axes[1, 0].plot(centers, [w["y_mean"] for w in window_rows], marker="s", label="Y mean")
axes[1, 0].plot(centers, [w["z_mean"] for w in window_rows], marker="^", label="Z mean")
axes[1, 0].set_title("5 s window per-axis mean / gravity orientation")
axes[1, 0].set_xlabel("Window center (s)")
axes[1, 0].set_ylabel("m/s^2")
axes[1, 0].legend()
axes[1, 1].plot(centers, [w["vector_dynamic_rms"] for w in window_rows], marker="o", color="#d62728")
axes[1, 1].set_title("5 s window vector dynamic RMS (around window mean)")
axes[1, 1].set_xlabel("Window center (s)")
axes[1, 1].set_ylabel("m/s^2")
savefig(fig, "06_windowed_statistics.png")

# 7. Dynamic acceleration over time: global mean removed + sliding 2 s vector RMS.
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
for ax, vals, label, color in zip(
    axes[:3],
    (x - stats_x["mean"], y - stats_y["mean"], z - stats_z["mean"]),
    ("X - global mean", "Y - global mean", "Z - global mean"),
    ("#1f77b4", "#ff7f0e", "#2ca02c"),
):
    ax.plot(rel_t, vals, linewidth=0.5, color=color)
    ax.set_ylabel("m/s^2")
    ax.set_title(label)
# simple centered moving RMS of vector dynamic acceleration, 2 s window
win_n = max(2, int(round(2.0 * fs)))
sq = (x - stats_x["mean"]) ** 2 + (y - stats_y["mean"]) ** 2 + (z - stats_z["mean"]) ** 2
kernel = np.ones(win_n) / win_n
rolling = np.sqrt(np.convolve(sq, kernel, mode="same"))
axes[3].plot(rel_t, rolling, linewidth=0.8, color="#d62728")
axes[3].set_title("Rolling 2 s RMS of global-mean-removed vector acceleration")
axes[3].set_ylabel("m/s^2")
axes[3].set_xlabel("Elapsed recorded time (s)")
savefig(fig, "07_dynamic_acceleration_over_time.png")

# 8. Quietest 10 s interval zoom.
fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
for ax, vals, label, color in zip(
    axes[:3], (quiet_x, quiet_y, quiet_z), ("X", "Y", "Z"), ("#1f77b4", "#ff7f0e", "#2ca02c")
):
    ax.plot(quiet_t, vals, linewidth=0.7, color=color)
    ax.axhline(float(np.mean(vals)), color="black", linestyle="--", linewidth=0.7)
    ax.set_ylabel(f"{label} (m/s^2)")
axes[3].plot(quiet_t, quiet_mag, linewidth=0.7, color="#9467bd")
axes[3].set_ylabel("|a| (m/s^2)")
axes[3].set_xlabel("Elapsed recorded time (s)")
fig.suptitle(
    f"Quietest 10 s continuous interval: {quiet_t[0]:.2f}-{quiet_t[-1]:.2f} s "
    f"(vector dynamic RMS {quiet_rms:.3f} m/s^2)",
    fontsize=11,
)
savefig(fig, "08_quietest_interval_zoom.png")

# 9. Welch PSD.
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, name, color in zip(
    axes.flat, ("x", "y", "z", "magnitude"), ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
):
    p = welch[name]
    ax.semilogy(freq_welch, p, linewidth=0.8, color=color)
    ax.axvspan(0.5, 30.0, color="gray", alpha=0.08, label="configured 0.5-30 Hz")
    ax.axvline(30.0, color="red", linestyle="--", linewidth=0.8)
    ax.set_title(f"{name} Welch PSD (detrend=linear, Hann, 1024 samples)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (m/s^2)^2/Hz")
    ax.legend(loc="best", fontsize=8)
axes[-1, 0].set_xlim(0, nyquist)
axes[-1, 1].set_xlim(0, nyquist)
savefig(fig, "09_welch_psd_axes.png")

# 10. Spectrograms for X/Y/Z.
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, vals, label in zip(axes, (x, y, z), ("X", "Y", "Z")):
    f_sp, t_sp, Sxx = signal.spectrogram(
        vals,
        fs=fs,
        window=window_name,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
        scaling="density",
        mode="psd",
    )
    db = 10.0 * np.log10(np.maximum(Sxx, 1e-18))
    mesh = ax.pcolormesh(t_sp, f_sp, db, shading="auto", cmap="viridis")
    ax.axhline(30.0, color="red", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Hz")
    ax.set_title(f"{label}-axis spectrogram (Hann 1024, 50% overlap, linear detrend)")
    fig.colorbar(mesh, ax=ax, label="dB")
axes[-1].set_xlabel("Elapsed recorded time (s)")
savefig(fig, "10_spectrogram_axes.png")

# 11. Sliding-window band energy fractions for Z (representative) plus axes? Use 3 panels.
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, name in zip(axes, ("x", "y", "z")):
    # Recompute sliding band fractions per axis for plot consistency.
    timeline = {"centers": [], "bands": {k: [] for k in band_timeline["bands"]}}
    start = 0.0
    series = {"x": x, "y": y, "z": z}[name]
    while start + 10.0 <= duration + 1e-9:
        i0 = int(np.searchsorted(t, t[0] + start, side="left"))
        i1 = int(np.searchsorted(t, t[0] + start + 10.0, side="right"))
        fw, pw = window_psd(series[i0:i1])
        total = float(np.trapezoid(pw, fw))
        timeline["centers"].append(float(start + 5.0))
        for label, lo, hi in (
            ("0.0-0.5 Hz", 0.0, 0.5),
            ("0.5-4.0 Hz", 0.5, 4.0),
            ("4.0-10.0 Hz", 4.0, 10.0),
            ("10.0-30.0 Hz", 10.0, 30.0),
            ("30.0-Nyquist Hz", 30.0, nyquist),
        ):
            mask = (fw >= lo) & (fw <= hi)
            power = float(np.trapezoid(pw[mask], fw[mask])) if np.count_nonzero(mask) >= 2 else 0.0
            timeline["bands"][label].append((power / total * 100.0) if total > 0 else 0.0)
        start += 5.0
    for label, vals in timeline["bands"].items():
        ax.plot(timeline["centers"], vals, marker="o", markersize=3, label=label)
    ax.set_title(f"{name}-axis relative band power in sliding 10 s windows (5 s step)")
    ax.set_ylabel("% of 0-Nyquist power")
    ax.legend(loc="best", fontsize=7, ncol=2)
axes[-1].set_xlabel("Window center (s)")
savefig(fig, "11_band_energy_windows.png")

# 12. Cross-axis coherence.
fig, ax = plt.subplots(figsize=(12, 4))
for pair in ("x-y", "x-z", "y-z"):
    entry = coherence[pair]
    ax.plot(entry["frequencies"], entry["coherence"], linewidth=0.8, label=pair)
ax.axvline(30.0, color="red", linestyle="--", linewidth=0.8, label="30 Hz")
ax.set_xlim(0, nyquist)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude-squared coherence")
ax.set_title("Cross-axis coherence (Hann 1024, 50% overlap, linear detrend)")
ax.legend(loc="best")
savefig(fig, "12_coherence_axes.png")

# Summary JSON for reproducibility.
summary = {
    "source_archive": str(ARCHIVE),
    "archive_sha256": archive_sha,
    "archive_entries": entries,
    "csv_header": header,
    "sample_count": int(n),
    "bad_or_missing_rows": int(bad_rows),
    "duration_s": duration,
    "timestamps": {
        "strictly_increasing": strictly_increasing,
        "duplicate_timestamps": n_duplicates,
        "non_monotonic_intervals": n_nonmonotonic,
        "missing_fields_rows": missing_rows,
        "first_timestamp_s": float(t[0]),
        "last_timestamp_s": float(t[-1]),
        "interval_count": int(len(dt)),
        "mean_interval_s": mean_interval,
        "median_interval_s": median_interval,
        "std_interval_s": std_interval,
        "min_interval_s": min_interval,
        "max_interval_s": max_interval,
        "max_over_min_ratio": max_interval_ratio,
        "mean_rate_hz": mean_rate,
        "median_rate_hz": median_rate,
        "nominal_contract_fs_hz": nominal_fs,
        "nominal_contract_dt_s": nominal_dt,
        "gap_threshold_s": gap_threshold,
        "irregular_threshold_s": irregular_threshold,
        "n_gap_boundaries": n_gap_boundaries,
        "n_irregular_boundaries": n_irregular_boundaries,
        "min_deviation_from_0.02_s": float(np.min(deviations)),
        "max_deviation_from_0.02_s": float(np.max(deviations)),
    },
    "axis_statistics": {
        "x": stats_x,
        "y": stats_y,
        "z": stats_z,
        "magnitude": stats_mag,
    },
    "mean_acceleration_vector_m_s2": [float(v) for v in mean_vector],
    "mean_acceleration_vector_magnitude_m_s2": mean_vector_mag,
    "repetition_diagnostics": {"x": repeat_x, "y": repeat_y, "z": repeat_z},
    "top_vector_steps": top_steps,
    "window_5s": window_rows,
    "quietest_10s": quiet_info,
    "spectral": {
        "fs_hz": fs,
        "nyquist_hz": nyquist,
        "nperseg_samples": nperseg,
        "nperseg_seconds": nperseg / fs,
        "noverlap_samples": noverlap,
        "overlap_fraction": noverlap / nperseg,
        "window": window_name,
        "detrend": detrend,
        "frequency_resolution_hz": freq_resolution,
        "band_power": band_results,
        "top_peaks_0.3_30_hz": peak_results,
        "noise_floor_proxy": floor_results,
        "spectral_consistency_10s_windows": spectral_consistency,
        "cross_axis_coherence_band_means": {
            k: v for k, v in coherence.items() if isinstance(v, float)
        },
    },
    "diagnostic_report_excerpt": {
        "session": diagnostic.get("session"),
        "measurement": diagnostic.get("measurement"),
        "sampling_irregularity": diagnostic.get("sampling_irregularity"),
        "preprocessing_failure": {
            "failure_reason": diagnostic.get("engine_diagnostics", {})
            .get("preprocessing", {})
            .get("failure_reason"),
            "failure_detail": diagnostic.get("engine_diagnostics", {})
            .get("preprocessing", {})
            .get("failure_detail"),
        },
        "estimation_unavailable_detail": diagnostic.get("candidate_detection", {}).get(
            "unavailable_detail"
        ),
    },
}
with (OUT / SUMMARY_NAME).open("x", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

# Markdown report ---------------------------------------------------------

def f(x, digits=4):
    if x is None:
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if not math.isfinite(float(x)):
        return "n/a"
    return f"{float(x):.{digits}f}"


def sci(x, digits=4):
    if x is None:
        return "n/a"
    return f"{float(x):.{digits}e}"


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


lines = []
lines.append("# CARDION Phase 4B.2 - Raw SCG Signal Analysis")
lines.append("")
lines.append("**Read-only research investigation of the exported SCG hardware recording.**")
lines.append("")
lines.append(f"- Exact source archive: `{ARCHIVE}`")
lines.append(f"- Archive SHA-256: `{archive_sha}`")
lines.append(f"- Archive entries: {', '.join(f'`{name}` ({size} bytes)' for name, size in entries)}")
lines.append(f"- Generated output directory: `{OUT}`")
lines.append("- Generated analysis files: see the Generated Files section. The original archive was opened read-only and was not modified.")
lines.append("")
lines.append("## 1. Executive Summary")
lines.append("")
lines.append(
    f"The recording contains **{n} raw accelerometer samples** over **{f(duration, 3)} s** at an actual mean rate of "
    f"**{f(mean_rate, 3)} Hz** (median instantaneous rate **{f(median_rate, 3)} Hz**). Timestamps are strictly increasing, "
    "have no duplicates or non-monotonic intervals, and the CSV has no missing sample fields. The recording is complete and "
    "technically stable from the acquisition perspective."
)
lines.append("")
lines.append(
    f"The configured Android SCG pipeline assumes **50 Hz** nominal sampling and a **0.5-30 Hz** filter. At 50 Hz, Nyquist is "
    "25 Hz, so the 30 Hz cutoff is invalid; the exported report records `unsupported_configuration` with "
    "`filter_design: high cutoff 30.0 Hz is at or above Nyquist 25.0 Hz for fs=50.0 Hz`. Independently, the actual ~8.02 ms "
    f"intervals deviate from the assumed 20 ms interval by about 11.9-12.0 ms; all **{n_irregular_boundaries}** boundaries "
    "exceed the 5 ms (25% of 20 ms) irregularity tolerance. Thus the session fails immediately at filter design and has a "
    "second latent timestamp-segmentation failure waiting behind it."
)
lines.append("")
lines.append(
    "The raw signal is gravity-dominated (mean acceleration vector magnitude "
    f"{f(mean_vector_mag, 3)} m/s^2), with substantial dynamic variation and transients on all three axes. The exploratory "
    "analysis identifies low-frequency and higher-frequency energy and cross-axis structure, but **this single recording cannot "
    "establish that any component is cardiac SCG**, cannot validate a heart rate, and cannot distinguish cardiac mechanical "
    "activity from movement, handling, respiration, or sensor noise without controlled repetitions and reference evidence."
)
lines.append("")
lines.append("## 2. Recording Integrity")
lines.append("")
lines.append(row(["Field", "Value"]))
lines.append(row(["---", "---"]))
for label, val in [
    ("Source archive", f"`{ARCHIVE}`"),
    ("SHA-256", f"`{archive_sha}`"),
    ("Archive entries", ", ".join(name for name, _ in entries)),
    ("CSV header", ", ".join(header)),
    ("Total data rows / samples", n),
    ("Unparseable or missing CSV rows", bad_rows),
    ("Recording duration (last - first timestamp)", f"{f(duration, 6)} s"),
    ("First recorded timestamp", f"{t[0]:.9f} s"),
    ("Last recorded timestamp", f"{t[-1]:.9f} s"),
    ("Session active duration (JSON)", f"{diagnostic['session']['active_duration_s']:.6f} s"),
    ("Session started wall ms (JSON)", diagnostic["session"]["started_wall_ms"]),
    ("Session stopped wall ms (JSON)", diagnostic["session"]["stopped_wall_ms"]),
    ("Pause/resume event (JSON)", "pause from 671821.5170193821 s to 671838.7501237161 s; after the last sample (671821.4881921101 s), so no sample interval spans it"),
    ("Missing samples (JSON/session)", diagnostic["session"]["missing_sample_count"]),
    ("Dropped samples (JSON/session)", diagnostic["session"]["dropped_sample_count"]),
]:
    lines.append(row([label, val]))
lines.append("")
lines.append(
    "The raw CSV and JSON agree on 6,469 samples, zero missing samples, zero dropped samples, and approximately 51.888 s recorded "
    "span. The pause interval begins after the last recorded sample; no samples exist after the pause."
)
lines.append("")
lines.append("## 3. Timestamp Analysis")
lines.append("")
lines.append("All interval calculations use the recorded timestamps exactly as exported (seconds).")
lines.append("")
lines.append(row(["Timestamp statistic", "Value"]))
lines.append(row(["---", "---"]))
for label, val in [
    ("Number of intervals", len(dt)),
    ("Strictly increasing", str(strictly_increasing)),
    ("Duplicate timestamps (dt == 0)", n_duplicates),
    ("Non-monotonic intervals (dt < 0)", n_nonmonotonic),
    ("Mean interval", f"{mean_interval:.9f} s ({mean_interval * 1000:.4f} ms)"),
    ("Median interval", f"{median_interval:.9f} s ({median_interval * 1000:.4f} ms)"),
    ("Standard deviation of intervals", f"{std_interval:.9e} s ({std_interval * 1000:.4f} ms)"),
    ("Minimum interval", f"{min_interval:.9f} s ({min_interval * 1000:.4f} ms)"),
    ("Maximum interval", f"{max_interval:.9f} s ({max_interval * 1000:.4f} ms)"),
    ("Max/min interval ratio", f"{max_interval_ratio:.6f}"),
    ("Mean sampling rate (1/mean interval)", f"{mean_rate:.6f} Hz"),
    ("Median instantaneous rate (1/median interval)", f"{median_rate:.6f} Hz"),
    ("Span-based rate ((n-1)/duration)", f"{(n - 1) / duration:.6f} Hz"),
    ("Engine nominal interval assumption", f"{nominal_dt:.6f} s (50 Hz)"),
    ("Engine gap threshold (max(3*0.02, 0.05))", f"{gap_threshold:.6f} s"),
    ("Engine irregularity threshold (0.25*0.02)", f"{irregular_threshold:.6f} s"),
    ("Intervals above gap threshold", n_gap_boundaries),
    ("Intervals flagged irregular by engine rule", n_irregular_boundaries),
    ("Deviation from 20 ms (min / max)", f"{np.min(deviations):.9f} / {np.max(deviations):.9f} s"),
]:
    lines.append(row([label, val]))
lines.append("")
lines.append(
    "There are no gaps or discontinuities in the timestamp intervals: the largest interval is only "
    f"{max_interval:.9f} s ({f((max_interval / median_interval - 1) * 100, 3)}% above the median), and there are no "
    "intervals remotely near the 0.06 s engine gap threshold. The classification of 6,468 irregular boundaries is entirely due "
    "to comparing ~8.0 ms intervals against the assumed 20 ms nominal interval, not due to jitter or missing data."
)
lines.append("")
lines.append("### Sampling-rate stability over 5 s windows")
lines.append("")
lines.append(row(["Window (s)", "n", "Mean rate (Hz)", "Mean dt (ms)", "Min dt (ms)", "Max dt (ms)"]))
lines.append(row(["---", "---", "---", "---", "---", "---"]))
for w in window_rows:
    lines.append(
        row(
            [
                f"{w['start_s']:.2f}-{w['end_s']:.2f}",
                w["n"],
                f(w["mean_rate_hz"], 4),
                f((w["dt_mean_s"] or 0) * 1000, 4),
                f((w["dt_min_s"] or 0) * 1000, 4),
                f((w["dt_max_s"] or 0) * 1000, 4),
            ]
        )
    )
lines.append("")
if window_rates:
    lines.append(
        f"Across complete 5 s windows, mean rate ranged from {f(min(window_rates), 3)} to {f(max(window_rates), 3)} Hz "
        f"(range {f(max(window_rates) - min(window_rates), 3)} Hz). The sampling clock is stable; it is simply near "
        f"{f(mean_rate, 2)} Hz rather than the declared 50 Hz."
    )
lines.append("")
lines.append("## 4. Sampling-Rate Analysis")
lines.append("")
lines.append(
    f"The recording's actual timestamp-derived mean rate is **{f(mean_rate, 6)} Hz**. The Android session metadata declares "
    f"**{f(nominal_fs, 1)} Hz**, where `nominal_dt` is 0.02 s. The ratio of actual to declared rate is "
    f"**{f(mean_rate / nominal_fs, 3)}x**. This is a deterministic mismatch: `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ = 50.0` "
    "is passed into the session and then into `SCGMetadata`; no timestamp-derived rate is fed back into processing."
)
lines.append("")
lines.append(
    "The actual recording has very low timestamp dispersion relative to its mean interval: interval standard deviation is "
    f"{sci(std_interval, 3)} s, coefficient of variation {f(std_interval / mean_interval * 100, 3)}%. Thus the observed ~125 Hz "
    "rate is a stable delivery rate on this device, not noise around 50 Hz. The archive does not include sensor vendor/name/range "
    "metadata or a rationale for the HAL's delivery rate; only the observed timestamps establish the effective rate."
)
lines.append("")
lines.append("### Contract trace established in Phase 4B.1 and verified here")
lines.append("")
lines.append("1. `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ = 50.0`.")
lines.append("2. `MainActivity` constructs `MeasurementSession(nominalSamplingRateHz = 50.0)` for SCG.")
lines.append("3. `SessionSnapshot.toScgInput()` copies that value into `SCGMetadata.nominalSamplingRateHz`.")
lines.append("4. `preprocessScg()` uses `data.metadata.nominalSamplingRateHz` for `nominalDt`, gap/irregular thresholds, filter design, motion windows, and downstream frequency/refractory calculations.")
lines.append("5. The JSON `nominal_sampling_rate_hz` is 50.0 while the timestamp interval statistics report ~124.65 Hz; both observations coexist in the same export.")
lines.append("")
lines.append("## 5. Raw Axis Statistics")
lines.append("")
lines.append(
    "All statistics are computed from the 6,469 parsed raw samples in `scg_raw.csv`. Units are m/s^2 as exported. "
    "Dynamic std/dynamic RMS are computed after subtracting the per-axis mean."
)
lines.append("")
lines.append(row(["Axis", "Min", "Max", "Mean", "Median", "Std", "RMS", "Dynamic RMS", "Peak-to-peak"]))
lines.append(row(["---", "---", "---", "---", "---", "---", "---", "---", "---"]))
for name, s in (("X", stats_x), ("Y", stats_y), ("Z", stats_z), ("|a| magnitude", stats_mag)):
    lines.append(
        row(
            [
                name,
                f(s["min"], 4),
                f(s["max"], 4),
                f(s["mean"], 4),
                f(s["median"], 4),
                f(s["std"], 4),
                f(s["rms"], 4),
                f(s["dynamic_rms"], 4),
                f(s["peak_to_peak"], 4),
            ]
        )
    )
lines.append("")
lines.append("### Percentiles")
lines.append("")
lines.append(row(["Axis", "p1", "p5", "p25", "p50", "p75", "p95", "p99"]))
lines.append(row(["---", "---", "---", "---", "---", "---", "---", "---"]))
for name, s in (("X", stats_x), ("Y", stats_y), ("Z", stats_z), ("|a|", stats_mag)):
    lines.append(
        row([name] + [f(s[k], 4) for k in ("p1", "p5", "p25", "p50", "p75", "p95", "p99")])
    )
lines.append("")
lines.append(
    f"**Gravity/static component:** mean acceleration vector = ({f(mean_vector[0], 4)}, {f(mean_vector[1], 4)}, "
    f"{f(mean_vector[2], 4)}) m/s^2; its magnitude is **{f(mean_vector_mag, 4)} m/s^2**, close to nominal gravitational "
    "acceleration. The Z axis carries most of the static gravity component (mean Z = "
    f"{f(stats_z['mean'], 4)} m/s^2), while all axes show substantial variation around their means. The total magnitude "
    f"is not gravity-free cardiac vibration: it varies from {f(stats_mag['min'], 3)} to {f(stats_mag['max'], 3)} m/s^2 with "
    f"std {f(stats_mag['std'], 3)} m/s^2."
)
lines.append("")
lines.append("### Repetition / clipping indicators")
lines.append("")
lines.append(
    "The export does not include the accelerometer's declared full-scale range, so absolute rail saturation cannot be proven "
    "or excluded from the JSON alone. Checks for exact repeated extrema/constant runs show:"
)
for name, r in (("X", repeat_x), ("Y", repeat_y), ("Z", repeat_z)):
    lines.append(
        f"- {name}: {r['unique_values']} unique values; longest identical consecutive run = "
        f"{r['longest_identical_run']} sample(s); most frequent value = {r['most_frequent_value']:.6g} "
        f"({r['most_frequent_count']} occurrences)."
    )
lines.append("")
lines.append(
    "There is no long repeated-value plateau indicating rail clipping in these samples. Large excursions exist (e.g. X range "
    f"{f(stats_x['peak_to_peak'], 2)} m/s^2, Y range {f(stats_y['peak_to_peak'], 2)} m/s^2, Z range "
    f"{f(stats_z['peak_to_peak'], 2)} m/s^2); their origin is not identifiable from this single recording."
)
lines.append("")
lines.append("## 6. Time-Domain Findings")
lines.append("")
lines.append(
    "Plots are in the output directory: `01_raw_xyz_complete.png`, `02_acceleration_magnitude_complete.png`, "
    "`03_axis_x_complete.png`, `04_axis_y_complete.png`, `05_axis_z_complete.png`, "
    "`06_windowed_statistics.png`, `07_dynamic_acceleration_over_time.png`, `08_quietest_interval_zoom.png`."
)
lines.append("")
lines.append("### 5 s window summary")
lines.append("")
lines.append(row(["Window (s)", "n", "|a| mean", "|a| std", "Vec dyn RMS", "X std", "Y std", "Z std", "Mean-vector angle (deg)"]))
lines.append(row(["---", "---", "---", "---", "---", "---", "---", "---", "---"]))
for w in window_rows:
    lines.append(
        row(
            [
                f"{w['start_s']:.2f}-{w['end_s']:.2f}",
                w["n"],
                f(w["mag_mean"], 3),
                f(w["mag_std"], 3),
                f(w["vector_dynamic_rms"], 3),
                f(w["x_std"], 3),
                f(w["y_std"], 3),
                f(w["z_std"], 3),
                f(w["mean_vector_angle_deg"], 2),
            ]
        )
    )
lines.append("")
high_windows = sorted(window_rows, key=lambda w: w["vector_dynamic_rms"], reverse=True)[:3]
low_windows = sorted(window_rows, key=lambda w: w["vector_dynamic_rms"])[:3]
lines.append(
    "The largest 5 s window vector dynamic RMS values occur in windows "
    + ", ".join(f"{w['start_s']:.2f}-{w['end_s']:.2f} s ({f(w['vector_dynamic_rms'], 3)} m/s^2)" for w in high_windows)
    + "; the smallest occur in "
    + ", ".join(f"{w['start_s']:.2f}-{w['end_s']:.2f} s ({f(w['vector_dynamic_rms'], 3)} m/s^2)" for w in low_windows)
    + ". These are descriptive differences; the source of the higher-energy intervals cannot be assigned uniquely from this recording."
)
lines.append("")
lines.append("### Largest sample-to-sample vector steps")
lines.append("")
lines.append(row(["Rank", "Elapsed time (s)", "Vector step (m/s^2)", "dX", "dY", "dZ"]))
lines.append(row(["---", "---", "---", "---", "---", "---"]))
for rank, item in enumerate(top_steps[:10], start=1):
    lines.append(
        row(
            [
                rank,
                f(item["time_s"], 3),
                f(item["vector_step_m_s2"], 3),
                f(item["x_step"], 3),
                f(item["y_step"], 3),
                f(item["z_step"], 3),
            ]
        )
    )
lines.append("")
lines.append(
    "These steps identify abrupt transient sample-to-sample changes. The ten largest steps all occur within the first ~1 s "
    "(elapsed 0.297-0.971 s), which is a clear initial transient period; they are not automatically labeled handling movement "
    "and could reflect movement, contact changes, or other abrupt signal changes. The largest vector step is "
    f"{f(top_steps[0]['vector_step_m_s2'], 3)} m/s^2 at elapsed {f(top_steps[0]['time_s'], 3)} s. Window statistics and "
    "visual inspection also show nonstationary behavior across the recording rather than one constant-amplitude waveform."
)
lines.append("")
lines.append("### Quietest continuous 10 s interval")
lines.append("")
lines.append(f"**Criterion:** {quiet_info['criterion']}.")
lines.append("")
lines.append(row(["Quietest-window field", "Value"]))
lines.append(row(["---", "---"]))
for label, val in [
    ("Elapsed start / end", f"{quiet_info['window_start_s']:.3f} s / {quiet_info['window_end_s']:.3f} s"),
    ("Sample indices (half-open)", f"{quiet_info['start_index']} .. {quiet_info['stop_index_exclusive']}"),
    ("Samples", quiet_info["n_samples"]),
    ("Vector dynamic RMS", f"{f(quiet_rms, 4)} m/s^2"),
    ("Window mean vector", "(" + ", ".join(f(v, 3) for v in quiet_info["mean_vector"]) + ") m/s^2"),
    ("X/Y/Z std", f"{f(quiet_axis_stats['x']['std'], 3)} / {f(quiet_axis_stats['y']['std'], 3)} / {f(quiet_axis_stats['z']['std'], 3)} m/s^2"),
    ("Magnitude mean/std", f"{f(quiet_axis_stats['magnitude']['mean'], 3)} / {f(quiet_axis_stats['magnitude']['std'], 3)} m/s^2"),
]:
    lines.append(row([label, val]))
lines.append("")
lines.append(
    "This quietest 10 s window is only a mechanical-variation minimum under the stated vector-RMS criterion. It does **not** "
    "establish that a cardiac signal is present in that interval; it is a candidate segment for future controlled comparison."
)
lines.append("")
lines.append("## 7. Frequency-Domain Findings")
lines.append("")
lines.append(
    f"**Method and assumptions:** spectral analysis uses sampling frequency `fs = {f(fs, 6)} Hz`, derived from the recorded "
    "timestamp mean interval. The sample timestamps are highly uniform (interval CV "
    f"{f(std_interval / mean_interval * 100, 3)}%), so the sample sequence was treated as a uniform series at that effective "
    "rate for exploratory FFT/Welch estimates; no interpolation or synthetic samples were created. Welch PSD parameters: "
    f"window={window_name}, `nperseg={nperseg}` samples (~{f(nperseg / fs, 3)} s), `noverlap={noverlap}` (50%), "
    f"detrend='{detrend}' (removes DC and linear trend), one-sided density scaling, frequency resolution "
    f"**{f(freq_resolution, 5)} Hz**, Nyquist **{f(nyquist, 3)} Hz**. Plots: `09_welch_psd_axes.png` and "
    "`10_spectrogram_axes.png`."
)
lines.append("")
lines.append("### Integrated band powers from Welch PSD")
lines.append("")
lines.append("Percentages are shares of total integrated PSD over 0 to Nyquist after linear detrending.")
lines.append("")
for name in ("x", "y", "z", "magnitude"):
    lines.append(f"#### {name} axis / series")
    lines.append("")
    lines.append(row(["Band", "Power ((m/s^2)^2)", "Share of 0-Nyquist power (%)"]))
    lines.append(row(["---", "---", "---"]))
    for b in band_results[name]:
        lines.append(row([b["label"], sci(b["power"], 4), f(b["percent_of_total"], 2)]))
    lines.append("")
lines.append("### Top local Welch PSD peaks in 0.3-30 Hz")
lines.append("")
lines.append(
    "These are descriptive spectral peaks only. They are **not** confirmed heartbeats and no physiological BPM is inferred from them."
)
lines.append("")
for name in ("x", "y", "z", "magnitude"):
    lines.append(f"**{name}:**")
    lines.append(row(["Rank", "Frequency (Hz)", "Period (s)", "PSD ((m/s^2)^2/Hz)", "PSD (dB)"]))
    lines.append(row(["---", "---", "---", "---", "---"]))
    for i, p in enumerate(peak_results[name], start=1):
        lines.append(row([i, f(p["frequency_hz"], 3), f(p["period_s"], 3), sci(p["psd"], 3), f(p["psd_db"], 2)]))
    lines.append("")
lines.append("### High-frequency floor proxy")
lines.append("")
lines.append(
    "The 35-55 Hz median PSD is used only as a descriptive high-frequency floor proxy; it is not guaranteed to be "
    "noise-only on a phone accelerometer."
)
lines.append("")
lines.append(row(["Series", "Median PSD 35-55 Hz", "Peak PSD 0.5-30 Hz", "Peak/floor ratio", "Peak/floor (dB)"]))
lines.append(row(["---", "---", "---", "---", "---"]))
for name in ("x", "y", "z", "magnitude"):
    r = floor_results[name]
    lines.append(
        row(
            [
                name,
                sci(r["floor_median_psd"], 3),
                sci(r["peak_0.5_30_psd"], 3),
                f(r["peak_to_floor_ratio"], 2),
                f(r["peak_to_floor_db"], 2),
            ]
        )
    )
lines.append("")
lines.append("### Windowed spectral consistency (non-overlapping 10 s windows)")
lines.append("")
lines.append(
    "Each complete 10 s window was linearly detrended and Welch-estimated (Hann, up to 1024 samples, 50% overlap). "
    "Windows cover 0-10, 10-20, 20-30, 30-40, and 40-50 s; the final ~1.888 s remainder was not included in this table."
)
lines.append("")
for name in ("x", "y", "z"):
    sc = spectral_consistency[name]
    lines.append(f"**{name} axis** - pairwise PSD correlation in 0.5-30 Hz across 10 s windows: "
                 f"min {f(sc['pairwise_psd_correlation_min'], 3)}, median {f(sc['pairwise_psd_correlation_median'], 3)}, "
                 f"max {f(sc['pairwise_psd_correlation_max'], 3)}.")
    lines.append(row(["Window (s)", "n", "Dominant 0.5-30 Hz (Hz)", "Band 0.5-30 fraction"]))
    lines.append(row(["---", "---", "---", "---"]))
    for w in sc["windows"]:
        lines.append(
            row(
                [
                    f"{w['start_s']:.0f}-{w['end_s']:.0f}",
                    w["n"],
                    f(w["dominant_freq_0.5_30_hz"], 3),
                    f(w["band_0.5_30_fraction"], 3),
                ]
            )
        )
    lines.append("")
lines.append(
    "Sliding 10 s window band-share plots are in `11_band_energy_windows.png`. The main qualitative observation is that "
    "spectral energy is distributed over time and frequency, with low-frequency components prominent and varying across "
    "windows; the spectra are not stationary across the recording."
)
lines.append("")
lines.append("### Cross-axis coherence")
lines.append("")
lines.append(
    "Magnitude-squared coherence was computed pairwise (Hann, 1024 samples, 50% overlap, linear detrend); band means are "
    "shown below; plot `12_coherence_axes.png` shows the full curves."
)
lines.append("")
lines.append(row(["Pair / band", "Mean coherence"]))
lines.append(row(["---", "---"]))
for key in sorted(k for k in coherence if isinstance(coherence[k], float)):
    lines.append(row([key, f(coherence[key], 3)]))
lines.append("")
lines.append("## 8. Movement and Stability Analysis")
lines.append("")
lines.append(
    f"- The recording is **gravity dominated**: mean vector magnitude {f(mean_vector_mag, 3)} m/s^2; total |a| mean "
    f"{f(stats_mag['mean'], 3)} m/s^2. A gravity-free dynamic signal must be obtained by removing the static component, "
    "but total acceleration magnitude itself is not a cardiac vibration measurement."
)
lines.append(
    "- **Nonstationary dynamic variation:** per-axis std is "
    f"X {f(stats_x['std'], 3)}, Y {f(stats_y['std'], 3)}, Z {f(stats_z['std'], 3)} m/s^2; 5 s window vector dynamic RMS "
    f"ranges from {f(min(w['vector_dynamic_rms'] for w in window_rows), 3)} to "
    f"{f(max(w['vector_dynamic_rms'] for w in window_rows), 3)} m/s^2. Window mean vectors also change orientation over time "
    f"(angles up to {f(max(w['mean_vector_angle_deg'] for w in window_rows), 2)} degrees from global mean), consistent with "
    "orientation/contact variation or movement, though the exact causes are not identifiable here."
)
lines.append(
    f"- **Transients:** largest sample-to-sample vector step is "
    f"{f(top_steps[0]['vector_step_m_s2'], 3)} m/s^2 at elapsed {f(top_steps[0]['time_s'], 3)} s. The ten largest sample-to-sample "
    "vector steps all occur within the first ~1 s (0.297-0.971 s), a clear initial transient period. Five-second window dynamic "
    "RMS is also elevated at 0-5 s, 45-50 s, and the final partial 50-51.89 s window (where the window mean-vector angle shifts "
    "by 55.93 degrees). These observations may reflect initial placement/settling and later movement, contact changes, or other "
    "abrupt signal changes; the exact causes are not identifiable from this recording alone."
)
lines.append(
    f"- **Quietest interval:** the minimum vector-dynamic-RMS 10 s window under the documented criterion is "
    f"{f(quiet_info['window_start_s'], 3)}-{f(quiet_info['window_end_s'], 3)} s (RMS {f(quiet_rms, 3)} m/s^2). This is a relative "
    "stability observation, not evidence of cardiac signal presence."
)
lines.append(
    "- **Clipping/saturation:** no repeated identical-value plateaus were found; absolute sensor range metadata is absent so "
    "full-scale saturation cannot be independently verified. No suspicious missing-data discontinuities exist."
)
lines.append(
    "- **End-of-recording/pause:** last sample is at elapsed 51.888 s; the session pause starts after the final sample, so "
    "there is no end-of-recording transition into a resumed segment in the raw CSV."
)
lines.append("")
lines.append("## 9. Potential SCG-Related Observations")
lines.append("")
lines.append("### CONFIRMED OBSERVATIONS (directly supported by the recording)")
lines.append("")
lines.append(f"- Acquisition integrity: {n} samples, {f(duration, 3)} s, strictly increasing timestamps, no duplicates, no non-monotonic intervals, no missing fields, actual mean rate {f(mean_rate, 3)} Hz.")
lines.append("- Declared nominal SCG rate is 50 Hz; actual delivery is ~124.65 Hz; this mismatch is present in the exported metadata and timestamps.")
lines.append(f"- Filter design failed because 30 Hz >= 25 Hz Nyquist at nominal 50 Hz; all {n_irregular_boundaries} intervals are classified irregular by the 50 Hz rule even though actual intervals are highly regular.")
lines.append("- Raw X/Y/Z are gravity-dominated and contain substantial dynamic variation and transients; no repeated-value clipping plateau was detected.")
lines.append("- Exploratory spectra contain peaks across multiple bands and cross-axis coherence varies by band/window; no claim of cardiac origin.")
lines.append("")
lines.append("### POSSIBLE INTERPRETATIONS (plausible but not established)")
lines.append("")
lines.append("- Large transients and changing window mean vectors may include handling, placement changes, or body movement; they could also include other mechanical sources.")
lines.append("- Some persistent low-frequency components could include respiratory/movement or mechanical cardiac components; this recording alone cannot separate them.")
lines.append("- A quieter 10 s window exists, but absence of large motion does not prove presence of cardiac SCG.")
lines.append("")
lines.append("### UNKNOWN / NOT ESTABLISHED")
lines.append("")
lines.append("- Whether any spectral component is cardiac mechanical activity (no ECG/reference and no repeated controlled recordings).")
lines.append("- Physiological validity, heart rate accuracy, or clinical significance: **not established**; no BPM is claimed from this recording.")
lines.append("- Cross-session/cross-placement repeatability: cannot be assessed from a single recording.")
lines.append("- Exact sensor model, full-scale range, mounting coupling, and subject state during this recording are not in the export.")
lines.append("")
lines.append("## 10. Existing Pipeline Failure Explanation")
lines.append("")
lines.append("The exported JSON independently matches the source trace from Phase 4B.1:")
lines.append("")
lines.append("1. **Input validation succeeded**: `SCGInput` accepted 6,469 samples, finite strictly increasing timestamps, equal axis lengths, valid units, and the pause interruption entry; missing fraction 0.")
lines.append("2. **Preprocessing timestamp diagnostics executed** using nominal 50 Hz:")
lines.append(f"   - `nominal_sampling_rate_hz = 50.0`, `gap_threshold_s = {diagnostic['engine_diagnostics']['preprocessing']['diagnostics']['gap_threshold_s']}`")
lines.append(f"   - `n_input_samples = {diagnostic['engine_diagnostics']['preprocessing']['diagnostics']['n_input_samples']}`")
lines.append(f"   - `n_gap_boundaries = {diagnostic['engine_diagnostics']['preprocessing']['diagnostics']['n_gap_boundaries']}`")
lines.append(f"   - `n_irregular_interval_boundaries = {diagnostic['engine_diagnostics']['preprocessing']['diagnostics']['n_irregular_interval_boundaries']}`")
lines.append("3. **Filter design failed** in `preprocessScg` because `designBandpassSos(fs=50.0, low=0.5, high=30.0, order=4)` triggered `validateBand` Nyquist check (`30.0 >= 25.0`). The returned failure was `unsupported_configuration` with detail:")
lines.append("")
lines.append("   ```text")
lines.append("   " + str(diagnostic["engine_diagnostics"]["preprocessing"]["failure_detail"]))
lines.append("   ```")
lines.append("")
lines.append("4. **Base segmentation was never executed**: `n_base_segments = 0` is the initial diagnostic placeholder; `baseSegments()` is called only after successful filter design. Thus 6,468 irregular boundary flags were recorded but never used to construct segments in this run.")
lines.append("5. **Quality assessment returned early**: with zero preprocessed segments it returned `quality_category = unrated`, `quality_score = null`, `usable_segment_indices = []`, and reason `unsupported_configuration`.")
lines.append("6. **Estimation returned early**: with no quality-usable segments, `estimate_scg` returned unavailable reason `unsupported_configuration` with `unavailable_detail = \"no quality-usable segments\"`; no PCA, envelope, candidate peaks, intervals, or staleness evaluation ran.")
lines.append("")
lines.append(
    "The absence of candidate detections in this JSON is therefore **not** evidence that the raw recording lacks useful signal; "
    "the algorithm never reached candidate detection. Do not weaken thresholds or change algorithms based on this failure; "
    "first make acquisition sampling-rate metadata and filter/timestamp contracts coherent in an approved future task."
)
lines.append("")
lines.append("## 11. Confirmed Findings, Hypotheses and Unknowns")
lines.append("")
lines.append("### Confirmed findings")
lines.append("")
lines.append(f"- Archive contains exactly `scg_raw.csv` and `diagnostic_report.json`; SHA-256 `{archive_sha}`.")
lines.append(f"- {n} samples, {f(duration, 6)} s span, mean rate {f(mean_rate, 6)} Hz, median rate {f(median_rate, 6)} Hz.")
lines.append(f"- Intervals: mean {mean_interval * 1000:.4f} ms, median {median_interval * 1000:.4f} ms, std {std_interval * 1000:.4f} ms, range {min_interval * 1000:.4f}-{max_interval * 1000:.4f} ms.")
lines.append("- Strictly increasing timestamps, 0 duplicates, 0 non-monotonic intervals, 0 missing CSV sample fields, 0 gap boundaries at 50 Hz contract.")
lines.append(f"- All {n_irregular_boundaries} intervals exceed the 50 Hz 25% irregularity tolerance; filter design fails at 30 Hz vs Nyquist 25 Hz.")
lines.append("- Current session ends with `unsupported_configuration`; processing never reaches segmentation/filtering/PCA/peaks/quality scoring.")
lines.append("- Raw signal is gravity-dominated with nonstationary dynamic variation/transients; no long clipping plateaus detected.")
lines.append("")
lines.append("### Hypotheses requiring further evidence")
lines.append("")
lines.append("- The device sensor HAL delivers ~125 Hz for `SENSOR_DELAY_GAME`; actual hardware scheduling reason is not established by this archive.")
lines.append("- Some dynamic/spectral components could contain mechanical cardiac activity, but movement/contact/respiratory/device sources have not been excluded.")
lines.append("- Quiet intervals may be more suitable for future controlled analysis, but no cardiac presence is proven.")
lines.append("")
lines.append("### Unresolved questions")
lines.append("")
lines.append("- What is the device accelerometer model, declared range/resolution, and actual configured sampling period? (not exported)")
lines.append("- Are observed spectral peaks repeatable across stationary recordings at fixed placement/orientation?")
lines.append("- What component structure appears during quiet stationary periods vs talking/movement/breathing?")
lines.append("- Would any candidate SCG component align with an independent reference signal?")
lines.append("- What is the correct sampling-rate/filter contract to approve for Phase 4C? (do not implement here)")
lines.append("")
lines.append("## 12. Recommended Controlled Experiments")
lines.append("")
lines.append("All experiments should use a coherent future diagnostic build after an approved fix to the sampling-rate/filter contract, and should export raw timestamps/axes for independent analysis. Do not use BPM availability alone as success.")
lines.append("")
lines.append("1. **Stationary chest placement baseline**: seated upright, phone flat against mid-sternum, fixed orientation; 30-60 s per trial, at least 3 repeats; allow 5-10 s initial stabilization and report both full and post-stabilization windows.")
lines.append("2. **Repeated placement**: remove/reposition phone between trials at same documented anatomical location; compare cross-trial axis statistics, spectra, coherence, and candidate components.")
lines.append("3. **Orientation comparison**: portrait, landscape, and reversed orientation at same placement; compare axis distribution/gravity vector; useful to distinguish orientation-dependent coupling from movement.")
lines.append("4. **Multiple chest locations**: upper/mid/lower sternum or documented comfortable positions; analyze each axis independently.")
lines.append("5. **Quiet breathing vs breath-hold vs speaking**: controlled conditions if comfortable/safe; identifies respiratory/speech movement components in frequency/time domains.")
lines.append("6. **Controlled movement trials**: same stationarity followed by deliberate phone movement/talking; establishes movement signatures and validates artifact rejection without confusing them with cardiac signal.")
lines.append("7. **Quietest-window consistency**: apply the documented vector-dynamic-RMS criterion to each trial; compare quiet windows across repeats for persistent components; do not assume quiet = cardiac.")
lines.append("8. **Independent reference (research setting only)**: if available, compare timing/frequency with an independent pulse/ECG reference under approved protocol; otherwise remain explicitly non-diagnostic and do not claim physiological validity.")
lines.append("")
lines.append("## 13. Proposed Next Milestone")
lines.append("")
lines.append(
    "**Proposed next milestone (not implemented):** obtain approval for a Phase 4C work item to make the Android SCG sampling-rate "
    "contract coherent with physical sensor delivery and the configured filter, including explicit validation/diagnostics for "
    "effective sampling rate, after which controlled SCG recordings can be re-collected and analyzed with this same read-only "
    "analysis pipeline. Do not implement acquisition/filter/timestamp/algorithm changes until that approval."
)
lines.append("")
lines.append("## Generated Files")
lines.append("")
lines.append("All generated files are in the dedicated output directory:")
lines.append("")
lines.append(f"`{OUT}`")
lines.append("")
for name in [
    "01_raw_xyz_complete.png",
    "02_acceleration_magnitude_complete.png",
    "03_axis_x_complete.png",
    "04_axis_y_complete.png",
    "05_axis_z_complete.png",
    "06_windowed_statistics.png",
    "07_dynamic_acceleration_over_time.png",
    "08_quietest_interval_zoom.png",
    "09_welch_psd_axes.png",
    "10_spectrogram_axes.png",
    "11_band_energy_windows.png",
    "12_coherence_axes.png",
    SUMMARY_NAME,
    REPORT_NAME,
    "analyze_recording.py",
]:
    lines.append(f"- `{name}`")
lines.append("")
lines.append(
    "No Kotlin/Python/YAML/XML/test/research/artifact files were modified. The original archive was not modified; outputs "
    "were written only to the new dedicated directory."
)
lines.append("")

report_path = OUT / REPORT_NAME
with report_path.open("x", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Wrote {report_path}")
print(f"Wrote {OUT / SUMMARY_NAME}")
print("Generated plots:", len([p for p in OUT.glob("*.png")]))
