# CARDION Phase 4B.2 - Raw SCG Signal Analysis

**Read-only research investigation of the exported SCG hardware recording.**

- Exact source archive: `C:\Users\varni\Downloads\cardion_scg_a5278227_diagnostics.zip`
- Archive SHA-256: `ba10d3e2496d13c6c6bab66d50efa386d77d08a63f581e38ff782c112cc42776`
- Archive entries: `scg_raw.csv` (470680 bytes), `diagnostic_report.json` (11943 bytes)
- Generated output directory: `C:\Vishranth\Projects\Cardion\phase4b2_scg_analysis_a5278227`
- Generated analysis files: see the Generated Files section. The original archive was opened read-only and was not modified.

## 1. Executive Summary

The recording contains **6469 raw accelerometer samples** over **51.888 s** at an actual mean rate of **124.653 Hz** (median instantaneous rate **124.595 Hz**). Timestamps are strictly increasing, have no duplicates or non-monotonic intervals, and the CSV has no missing sample fields. The recording is complete and technically stable from the acquisition perspective.

The configured Android SCG pipeline assumes **50 Hz** nominal sampling and a **0.5-30 Hz** filter. At 50 Hz, Nyquist is 25 Hz, so the 30 Hz cutoff is invalid; the exported report records `unsupported_configuration` with `filter_design: high cutoff 30.0 Hz is at or above Nyquist 25.0 Hz for fs=50.0 Hz`. Independently, the actual ~8.02 ms intervals deviate from the assumed 20 ms interval by about 11.9-12.0 ms; all **6468** boundaries exceed the 5 ms (25% of 20 ms) irregularity tolerance. Thus the session fails immediately at filter design and has a second latent timestamp-segmentation failure waiting behind it.

The raw signal is gravity-dominated (mean acceleration vector magnitude 9.418 m/s^2), with substantial dynamic variation and transients on all three axes. The exploratory analysis identifies low-frequency and higher-frequency energy and cross-axis structure, but **this single recording cannot establish that any component is cardiac SCG**, cannot validate a heart rate, and cannot distinguish cardiac mechanical activity from movement, handling, respiration, or sensor noise without controlled repetitions and reference evidence.

## 2. Recording Integrity

| Field | Value |
| --- | --- |
| Source archive | `C:\Users\varni\Downloads\cardion_scg_a5278227_diagnostics.zip` |
| SHA-256 | `ba10d3e2496d13c6c6bab66d50efa386d77d08a63f581e38ff782c112cc42776` |
| Archive entries | scg_raw.csv, diagnostic_report.json |
| CSV header | timestamp_s, accelerometer_x, accelerometer_y, accelerometer_z |
| Total data rows / samples | 6469 |
| Unparseable or missing CSV rows | 0 |
| Recording duration (last - first timestamp) | 51.888165 s |
| First recorded timestamp | 671769.600027433 s |
| Last recorded timestamp | 671821.488192110 s |
| Session active duration (JSON) | 51.934281 s |
| Session started wall ms (JSON) | 1797443511511 |
| Session stopped wall ms (JSON) | 1797443580680 |
| Pause/resume event (JSON) | pause from 671821.5170193821 s to 671838.7501237161 s; after the last sample (671821.4881921101 s), so no sample interval spans it |
| Missing samples (JSON/session) | 0 |
| Dropped samples (JSON/session) | 0 |

The raw CSV and JSON agree on 6,469 samples, zero missing samples, zero dropped samples, and approximately 51.888 s recorded span. The pause interval begins after the last recorded sample; no samples exist after the pause.

## 3. Timestamp Analysis

All interval calculations use the recorded timestamps exactly as exported (seconds).

| Timestamp statistic | Value |
| --- | --- |
| Number of intervals | 6468 |
| Strictly increasing | True |
| Duplicate timestamps (dt == 0) | 0 |
| Non-monotonic intervals (dt < 0) | 0 |
| Mean interval | 0.008022289 s (8.0223 ms) |
| Median interval | 0.008026006 s (8.0260 ms) |
| Standard deviation of intervals | 1.024549175e-05 s (0.0102 ms) |
| Minimum interval | 0.007995485 s (7.9955 ms) |
| Maximum interval | 0.008093057 s (8.0931 ms) |
| Max/min interval ratio | 1.012203 |
| Mean sampling rate (1/mean interval) | 124.652703 Hz |
| Median instantaneous rate (1/median interval) | 124.594972 Hz |
| Span-based rate ((n-1)/duration) | 124.652703 Hz |
| Engine nominal interval assumption | 0.020000 s (50 Hz) |
| Engine gap threshold (max(3*0.02, 0.05)) | 0.060000 s |
| Engine irregularity threshold (0.25*0.02) | 0.005000 s |
| Intervals above gap threshold | 0 |
| Intervals flagged irregular by engine rule | 6468 |
| Deviation from 20 ms (min / max) | 0.011906943 / 0.012004515 s |

There are no gaps or discontinuities in the timestamp intervals: the largest interval is only 0.008093057 s (0.835% above the median), and there are no intervals remotely near the 0.06 s engine gap threshold. The classification of 6,468 irregular boundaries is entirely due to comparing ~8.0 ms intervals against the assumed 20 ms nominal interval, not due to jitter or missing data.

### Sampling-rate stability over 5 s windows

| Window (s) | n | Mean rate (Hz) | Mean dt (ms) | Min dt (ms) | Max dt (ms) |
| --- | --- | --- | --- | --- | --- |
| 0.00-5.00 | 624 | 124.6420 | 8.0230 | 7.9955 | 8.0870 |
| 5.01-10.00 | 623 | 124.6452 | 8.0228 | 7.9955 | 8.0565 |
| 10.00-14.99 | 623 | 124.6442 | 8.0228 | 7.9955 | 8.0694 |
| 15.00-19.99 | 623 | 124.6308 | 8.0237 | 7.9955 | 8.0565 |
| 20.00-25.00 | 624 | 124.6382 | 8.0232 | 7.9955 | 8.0931 |
| 25.01-30.00 | 623 | 124.6171 | 8.0246 | 7.9955 | 8.0565 |
| 30.01-35.00 | 623 | 124.6965 | 8.0195 | 7.9955 | 8.0260 |
| 35.00-40.00 | 624 | 124.6970 | 8.0194 | 7.9955 | 8.0260 |
| 40.01-45.00 | 623 | 124.6556 | 8.0221 | 7.9955 | 8.0870 |
| 45.01-50.00 | 623 | 124.6529 | 8.0223 | 7.9955 | 8.0260 |
| 50.00-51.89 | 236 | 124.6756 | 8.0208 | 7.9955 | 8.0565 |

Across complete 5 s windows, mean rate ranged from 124.617 to 124.697 Hz (range 0.080 Hz). The sampling clock is stable; it is simply near 124.65 Hz rather than the declared 50 Hz.

## 4. Sampling-Rate Analysis

The recording's actual timestamp-derived mean rate is **124.652703 Hz**. The Android session metadata declares **50.0 Hz**, where `nominal_dt` is 0.02 s. The ratio of actual to declared rate is **2.493x**. This is a deterministic mismatch: `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ = 50.0` is passed into the session and then into `SCGMetadata`; no timestamp-derived rate is fed back into processing.

The actual recording has very low timestamp dispersion relative to its mean interval: interval standard deviation is 1.025e-05 s, coefficient of variation 0.128%. Thus the observed ~125 Hz rate is a stable delivery rate on this device, not noise around 50 Hz. The archive does not include sensor vendor/name/range metadata or a rationale for the HAL's delivery rate; only the observed timestamps establish the effective rate.

### Contract trace established in Phase 4B.1 and verified here

1. `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ = 50.0`.
2. `MainActivity` constructs `MeasurementSession(nominalSamplingRateHz = 50.0)` for SCG.
3. `SessionSnapshot.toScgInput()` copies that value into `SCGMetadata.nominalSamplingRateHz`.
4. `preprocessScg()` uses `data.metadata.nominalSamplingRateHz` for `nominalDt`, gap/irregular thresholds, filter design, motion windows, and downstream frequency/refractory calculations.
5. The JSON `nominal_sampling_rate_hz` is 50.0 while the timestamp interval statistics report ~124.65 Hz; both observations coexist in the same export.

## 5. Raw Axis Statistics

All statistics are computed from the 6,469 parsed raw samples in `scg_raw.csv`. Units are m/s^2 as exported. Dynamic std/dynamic RMS are computed after subtracting the per-axis mean.

| Axis | Min | Max | Mean | Median | Std | RMS | Dynamic RMS | Peak-to-peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X | -14.6765 | 10.2807 | 1.2685 | 1.3096 | 1.1295 | 1.6985 | 1.1295 | 24.9572 |
| Y | -2.0111 | 15.6557 | 1.1799 | 0.7518 | 1.6321 | 2.0139 | 1.6321 | 17.6668 |
| Z | -6.8881 | 21.2581 | 9.2569 | 9.5313 | 1.5057 | 9.3786 | 1.5057 | 28.1462 |
| |a| magnitude | 3.3755 | 21.2592 | 9.7152 | 9.6710 | 0.7160 | 9.7416 | 0.7160 | 17.8837 |

### Percentiles

| Axis | p1 | p5 | p25 | p50 | p75 | p95 | p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| X | -3.7134 | 0.6469 | 1.1564 | 1.3096 | 1.5682 | 1.8172 | 3.5012 |
| Y | 0.2658 | 0.4381 | 0.6345 | 0.7518 | 1.1636 | 2.2314 | 9.6446 |
| Z | 1.9236 | 7.7931 | 9.4451 | 9.5313 | 9.5936 | 9.7205 | 10.1800 |
| |a| | 8.1486 | 9.4480 | 9.6251 | 9.6710 | 9.7273 | 9.9488 | 11.9876 |

**Gravity/static component:** mean acceleration vector = (1.2685, 1.1799, 9.2569) m/s^2; its magnitude is **9.4176 m/s^2**, close to nominal gravitational acceleration. The Z axis carries most of the static gravity component (mean Z = 9.2569 m/s^2), while all axes show substantial variation around their means. The total magnitude is not gravity-free cardiac vibration: it varies from 3.375 to 21.259 m/s^2 with std 0.716 m/s^2.

### Repetition / clipping indicators

The export does not include the accelerometer's declared full-scale range, so absolute rail saturation cannot be proven or excluded from the JSON alone. Checks for exact repeated extrema/constant runs show:
- X: 949 unique values; longest identical consecutive run = 3 sample(s); most frequent value = 1.17795 (49 occurrences).
- Y: 993 unique values; longest identical consecutive run = 4 sample(s); most frequent value = 0.639252 (46 occurrences).
- Z: 790 unique values; longest identical consecutive run = 3 sample(s); most frequent value = 9.56005 (85 occurrences).

There is no long repeated-value plateau indicating rail clipping in these samples. Large excursions exist (e.g. X range 24.96 m/s^2, Y range 17.67 m/s^2, Z range 28.15 m/s^2); their origin is not identifiable from this single recording.

## 6. Time-Domain Findings

Plots are in the output directory: `01_raw_xyz_complete.png`, `02_acceleration_magnitude_complete.png`, `03_axis_x_complete.png`, `04_axis_y_complete.png`, `05_axis_z_complete.png`, `06_windowed_statistics.png`, `07_dynamic_acceleration_over_time.png`, `08_quietest_interval_zoom.png`.

### 5 s window summary

| Window (s) | n | |a| mean | |a| std | Vec dyn RMS | X std | Y std | Z std | Mean-vector angle (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00-5.00 | 624 | 9.857 | 1.967 | 4.577 | 1.795 | 2.760 | 3.180 | 4.23 |
| 5.01-10.00 | 623 | 9.659 | 0.154 | 0.499 | 0.274 | 0.373 | 0.186 | 1.99 |
| 10.00-14.99 | 623 | 9.660 | 0.091 | 0.235 | 0.098 | 0.192 | 0.093 | 2.55 |
| 15.00-19.99 | 623 | 9.660 | 0.096 | 0.313 | 0.252 | 0.156 | 0.101 | 4.20 |
| 20.00-25.00 | 624 | 9.662 | 0.080 | 0.122 | 0.067 | 0.061 | 0.081 | 3.06 |
| 25.01-30.00 | 623 | 9.665 | 0.079 | 0.103 | 0.051 | 0.042 | 0.079 | 3.48 |
| 30.01-35.00 | 623 | 9.737 | 0.081 | 0.151 | 0.099 | 0.079 | 0.082 | 3.30 |
| 35.00-40.00 | 624 | 9.681 | 0.102 | 0.277 | 0.196 | 0.160 | 0.113 | 2.39 |
| 40.01-45.00 | 623 | 9.678 | 0.173 | 0.453 | 0.264 | 0.324 | 0.175 | 1.91 |
| 45.01-50.00 | 623 | 9.811 | 0.733 | 1.531 | 1.374 | 0.398 | 0.543 | 3.92 |
| 50.00-51.89 | 236 | 9.929 | 1.403 | 4.908 | 3.389 | 2.513 | 2.508 | 55.93 |

The largest 5 s window vector dynamic RMS values occur in windows 50.00-51.89 s (4.908 m/s^2), 0.00-5.00 s (4.577 m/s^2), 45.01-50.00 s (1.531 m/s^2); the smallest occur in 25.01-30.00 s (0.103 m/s^2), 20.00-25.00 s (0.122 m/s^2), 30.01-35.00 s (0.151 m/s^2). These are descriptive differences; the source of the higher-energy intervals cannot be assigned uniquely from this recording.

### Largest sample-to-sample vector steps

| Rank | Elapsed time (s) | Vector step (m/s^2) | dX | dY | dZ |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.305 | 10.789 | -9.136 | 5.248 | -2.322 |
| 2 | 0.963 | 9.691 | 2.057 | 0.728 | 9.443 |
| 3 | 0.321 | 9.242 | 2.813 | 0.766 | 8.770 |
| 4 | 0.297 | 8.514 | -7.463 | 2.358 | -3.352 |
| 5 | 0.329 | 7.638 | 0.266 | -0.936 | 7.575 |
| 6 | 0.626 | 6.615 | -3.237 | -2.253 | 5.310 |
| 7 | 0.642 | 6.526 | 1.149 | -0.898 | 6.361 |
| 8 | 0.971 | 5.705 | 0.405 | -1.250 | -5.552 |
| 9 | 0.634 | 5.228 | -1.482 | -1.331 | 4.834 |
| 10 | 0.618 | 4.340 | -0.512 | -0.970 | -4.199 |

These steps identify abrupt transient sample-to-sample changes. The ten largest steps all occur within the first ~1 s (elapsed 0.297-0.971 s), which is a clear initial transient period; they are not automatically labeled handling movement and could reflect movement, contact changes, or other abrupt signal changes. The largest vector step is 10.789 m/s^2 at elapsed 0.305 s. Window statistics and visual inspection also show nonstationary behavior across the recording rather than one constant-amplitude waveform.

### Quietest continuous 10 s interval

**Criterion:** Sliding 10.0 s windows (0.25 s start step); minimize RMS of vector dynamic acceleration sqrt(mean(((a - window_mean_vector)^2 sum over axes))).

| Quietest-window field | Value |
| --- | --- |
| Elapsed start / end | 21.004 s / 30.994 s |
| Sample indices (half-open) | 2618 .. 3864 |
| Samples | 1246 |
| Vector dynamic RMS | 0.1158 m/s^2 |
| Window mean vector | (1.168, 0.673, 9.574) m/s^2 |
| X/Y/Z std | 0.063 / 0.056 / 0.080 m/s^2 |
| Magnitude mean/std | 9.669 / 0.079 m/s^2 |

This quietest 10 s window is only a mechanical-variation minimum under the stated vector-RMS criterion. It does **not** establish that a cardiac signal is present in that interval; it is a candidate segment for future controlled comparison.

## 7. Frequency-Domain Findings

**Method and assumptions:** spectral analysis uses sampling frequency `fs = 124.652703 Hz`, derived from the recorded timestamp mean interval. The sample timestamps are highly uniform (interval CV 0.128%), so the sample sequence was treated as a uniform series at that effective rate for exploratory FFT/Welch estimates; no interpolation or synthetic samples were created. Welch PSD parameters: window=hann, `nperseg=1024` samples (~8.215 s), `noverlap=512` (50%), detrend='linear' (removes DC and linear trend), one-sided density scaling, frequency resolution **0.12173 Hz**, Nyquist **62.326 Hz**. Plots: `09_welch_psd_axes.png` and `10_spectrogram_axes.png`.

### Integrated band powers from Welch PSD

Percentages are shares of total integrated PSD over 0 to Nyquist after linear detrending.

#### x axis / series

| Band | Power ((m/s^2)^2) | Share of 0-Nyquist power (%) |
| --- | --- | --- |
| 0.0-0.5 Hz | 1.3006e-02 | 34.05 |
| 0.5-4.0 Hz | 1.2352e-02 | 32.34 |
| 4.0-10.0 Hz | 8.3792e-03 | 21.94 |
| 10.0-30.0 Hz | 2.8034e-03 | 7.34 |
| 0.5-30.0 Hz (configured band) | 2.3924e-02 | 62.63 |
| 30.0-Nyquist Hz | 9.1297e-05 | 0.24 |
| 0.5-Nyquist Hz | 2.4016e-02 | 62.87 |

#### y axis / series

| Band | Power ((m/s^2)^2) | Share of 0-Nyquist power (%) |
| --- | --- | --- |
| 0.0-0.5 Hz | 5.9379e-02 | 75.93 |
| 0.5-4.0 Hz | 7.2470e-03 | 9.27 |
| 4.0-10.0 Hz | 8.2593e-03 | 10.56 |
| 10.0-30.0 Hz | 1.3174e-03 | 1.68 |
| 0.5-30.0 Hz (configured band) | 1.7111e-02 | 21.88 |
| 30.0-Nyquist Hz | 6.6898e-05 | 0.09 |
| 0.5-Nyquist Hz | 1.7178e-02 | 21.97 |

#### z axis / series

| Band | Power ((m/s^2)^2) | Share of 0-Nyquist power (%) |
| --- | --- | --- |
| 0.0-0.5 Hz | 2.7391e-02 | 59.76 |
| 0.5-4.0 Hz | 6.0694e-03 | 13.24 |
| 4.0-10.0 Hz | 3.6716e-03 | 8.01 |
| 10.0-30.0 Hz | 6.9501e-03 | 15.16 |
| 0.5-30.0 Hz (configured band) | 1.6932e-02 | 36.94 |
| 30.0-Nyquist Hz | 1.3533e-03 | 2.95 |
| 0.5-Nyquist Hz | 1.8300e-02 | 39.93 |

#### magnitude axis / series

| Band | Power ((m/s^2)^2) | Share of 0-Nyquist power (%) |
| --- | --- | --- |
| 0.0-0.5 Hz | 2.2500e-03 | 12.07 |
| 0.5-4.0 Hz | 4.7724e-03 | 25.59 |
| 4.0-10.0 Hz | 3.2859e-03 | 17.62 |
| 10.0-30.0 Hz | 6.7766e-03 | 36.34 |
| 0.5-30.0 Hz (configured band) | 1.5011e-02 | 80.50 |
| 30.0-Nyquist Hz | 1.3297e-03 | 7.13 |
| 0.5-Nyquist Hz | 1.6355e-02 | 87.71 |

### Top local Welch PSD peaks in 0.3-30 Hz

These are descriptive spectral peaks only. They are **not** confirmed heartbeats and no physiological BPM is inferred from them.

**x:**
| Rank | Frequency (Hz) | Period (s) | PSD ((m/s^2)^2/Hz) | PSD (dB) |
| --- | --- | --- | --- | --- |
| 1 | 1.924 | 0.520 | 7.270e-03 | -21.38 |
| 2 | 2.921 | 0.342 | 4.227e-03 | -23.74 |
| 3 | 0.919 | 1.088 | 3.656e-03 | -24.37 |
| 4 | 4.738 | 0.211 | 3.157e-03 | -25.01 |
| 5 | 4.153 | 0.241 | 2.887e-03 | -25.40 |

**y:**
| Rank | Frequency (Hz) | Period (s) | PSD ((m/s^2)^2/Hz) | PSD (dB) |
| --- | --- | --- | --- | --- |
| 1 | 6.737 | 0.148 | 3.583e-03 | -24.46 |
| 2 | 2.278 | 0.439 | 3.307e-03 | -24.81 |
| 3 | 5.150 | 0.194 | 2.829e-03 | -25.48 |
| 4 | 4.141 | 0.241 | 2.681e-03 | -25.72 |
| 5 | 3.106 | 0.322 | 2.487e-03 | -26.04 |

**z:**
| Rank | Frequency (Hz) | Period (s) | PSD ((m/s^2)^2/Hz) | PSD (dB) |
| --- | --- | --- | --- | --- |
| 1 | 2.396 | 0.417 | 3.500e-03 | -24.56 |
| 2 | 3.376 | 0.296 | 2.489e-03 | -26.04 |
| 3 | 4.255 | 0.235 | 1.258e-03 | -29.00 |
| 4 | 0.568 | 1.761 | 1.219e-03 | -29.14 |
| 5 | 15.588 | 0.064 | 1.135e-03 | -29.45 |

**magnitude:**
| Rank | Frequency (Hz) | Period (s) | PSD ((m/s^2)^2/Hz) | PSD (dB) |
| --- | --- | --- | --- | --- |
| 1 | 2.431 | 0.411 | 2.750e-03 | -25.61 |
| 2 | 3.360 | 0.298 | 2.669e-03 | -25.74 |
| 3 | 2.786 | 0.359 | 2.533e-03 | -25.96 |
| 4 | 15.591 | 0.064 | 1.124e-03 | -29.49 |
| 5 | 4.309 | 0.232 | 1.075e-03 | -29.68 |

### High-frequency floor proxy

The 35-55 Hz median PSD is used only as a descriptive high-frequency floor proxy; it is not guaranteed to be noise-only on a phone accelerometer.

| Series | Median PSD 35-55 Hz | Peak PSD 0.5-30 Hz | Peak/floor ratio | Peak/floor (dB) |
| --- | --- | --- | --- | --- |
| x | 2.498e-06 | 7.270e-03 | 2909.78 | 34.64 |
| y | 1.940e-06 | 1.231e-02 | 6345.61 | 38.02 |
| z | 1.610e-05 | 3.500e-03 | 217.41 | 23.37 |
| magnitude | 1.619e-05 | 2.750e-03 | 169.86 | 22.30 |

### Windowed spectral consistency (non-overlapping 10 s windows)

Each complete 10 s window was linearly detrended and Welch-estimated (Hann, up to 1024 samples, 50% overlap). Windows cover 0-10, 10-20, 20-30, 30-40, and 40-50 s; the final ~1.888 s remainder was not included in this table.

**x axis** - pairwise PSD correlation in 0.5-30 Hz across 10 s windows: min 0.187, median 0.262, max 0.516.
| Window (s) | n | Dominant 0.5-30 Hz (Hz) | Band 0.5-30 fraction |
| --- | --- | --- | --- |
| 0-10 | 1247 | 0.974 | 0.294 |
| 10-20 | 1246 | 6.087 | 0.860 |
| 20-30 | 1247 | 14.364 | 0.858 |
| 30-40 | 1247 | 0.609 | 0.458 |
| 40-50 | 1246 | 14.364 | 0.766 |

**y axis** - pairwise PSD correlation in 0.5-30 Hz across 10 s windows: min 0.292, median 0.414, max 0.516.
| Window (s) | n | Dominant 0.5-30 Hz (Hz) | Band 0.5-30 fraction |
| --- | --- | --- | --- |
| 0-10 | 1247 | 0.609 | 0.030 |
| 10-20 | 1246 | 0.852 | 0.217 |
| 20-30 | 1247 | 0.974 | 0.485 |
| 30-40 | 1247 | 10.347 | 0.550 |
| 40-50 | 1246 | 5.721 | 0.418 |

**z axis** - pairwise PSD correlation in 0.5-30 Hz across 10 s windows: min -0.160, median 0.030, max 0.256.
| Window (s) | n | Dominant 0.5-30 Hz (Hz) | Band 0.5-30 fraction |
| --- | --- | --- | --- |
| 0-10 | 1247 | 3.408 | 0.128 |
| 10-20 | 1246 | 15.095 | 0.858 |
| 20-30 | 1247 | 15.582 | 0.795 |
| 30-40 | 1247 | 16.434 | 0.713 |
| 40-50 | 1246 | 18.625 | 0.844 |

Sliding 10 s window band-share plots are in `11_band_energy_windows.png`. The main qualitative observation is that spectral energy is distributed over time and frequency, with low-frequency components prominent and varying across windows; the spectra are not stationary across the recording.

### Cross-axis coherence

Magnitude-squared coherence was computed pairwise (Hann, 1024 samples, 50% overlap, linear detrend); band means are shown below; plot `12_coherence_axes.png` shows the full curves.

| Pair / band | Mean coherence |
| --- | --- |
| x-y 0.5-4.0 Hz | 0.207 |
| x-y 10.0-30.0 Hz | 0.154 |
| x-y 30.0-Nyquist Hz | 0.099 |
| x-y 4.0-10.0 Hz | 0.234 |
| x-z 0.5-4.0 Hz | 0.454 |
| x-z 10.0-30.0 Hz | 0.290 |
| x-z 30.0-Nyquist Hz | 0.155 |
| x-z 4.0-10.0 Hz | 0.256 |
| y-z 0.5-4.0 Hz | 0.297 |
| y-z 10.0-30.0 Hz | 0.160 |
| y-z 30.0-Nyquist Hz | 0.111 |
| y-z 4.0-10.0 Hz | 0.215 |

## 8. Movement and Stability Analysis

- The recording is **gravity dominated**: mean vector magnitude 9.418 m/s^2; total |a| mean 9.715 m/s^2. A gravity-free dynamic signal must be obtained by removing the static component, but total acceleration magnitude itself is not a cardiac vibration measurement.
- **Nonstationary dynamic variation:** per-axis std is X 1.130, Y 1.632, Z 1.506 m/s^2; 5 s window vector dynamic RMS ranges from 0.103 to 4.908 m/s^2. Window mean vectors also change orientation over time (angles up to 55.93 degrees from global mean), consistent with orientation/contact variation or movement, though the exact causes are not identifiable here.
- **Transients:** largest sample-to-sample vector step is 10.789 m/s^2 at elapsed 0.305 s. The ten largest sample-to-sample vector steps all occur within the first ~1 s (0.297-0.971 s), a clear initial transient period. Five-second window dynamic RMS is also elevated at 0-5 s, 45-50 s, and the final partial 50-51.89 s window (where the window mean-vector angle shifts by 55.93 degrees). These observations may reflect initial placement/settling and later movement, contact changes, or other abrupt signal changes; the exact causes are not identifiable from this recording alone.
- **Quietest interval:** the minimum vector-dynamic-RMS 10 s window under the documented criterion is 21.004-30.994 s (RMS 0.116 m/s^2). This is a relative stability observation, not evidence of cardiac signal presence.
- **Clipping/saturation:** no repeated identical-value plateaus were found; absolute sensor range metadata is absent so full-scale saturation cannot be independently verified. No suspicious missing-data discontinuities exist.
- **End-of-recording/pause:** last sample is at elapsed 51.888 s; the session pause starts after the final sample, so there is no end-of-recording transition into a resumed segment in the raw CSV.

## 9. Potential SCG-Related Observations

### CONFIRMED OBSERVATIONS (directly supported by the recording)

- Acquisition integrity: 6469 samples, 51.888 s, strictly increasing timestamps, no duplicates, no non-monotonic intervals, no missing fields, actual mean rate 124.653 Hz.
- Declared nominal SCG rate is 50 Hz; actual delivery is ~124.65 Hz; this mismatch is present in the exported metadata and timestamps.
- Filter design failed because 30 Hz >= 25 Hz Nyquist at nominal 50 Hz; all 6468 intervals are classified irregular by the 50 Hz rule even though actual intervals are highly regular.
- Raw X/Y/Z are gravity-dominated and contain substantial dynamic variation and transients; no repeated-value clipping plateau was detected.
- Exploratory spectra contain peaks across multiple bands and cross-axis coherence varies by band/window; no claim of cardiac origin.

### POSSIBLE INTERPRETATIONS (plausible but not established)

- Large transients and changing window mean vectors may include handling, placement changes, or body movement; they could also include other mechanical sources.
- Some persistent low-frequency components could include respiratory/movement or mechanical cardiac components; this recording alone cannot separate them.
- A quieter 10 s window exists, but absence of large motion does not prove presence of cardiac SCG.

### UNKNOWN / NOT ESTABLISHED

- Whether any spectral component is cardiac mechanical activity (no ECG/reference and no repeated controlled recordings).
- Physiological validity, heart rate accuracy, or clinical significance: **not established**; no BPM is claimed from this recording.
- Cross-session/cross-placement repeatability: cannot be assessed from a single recording.
- Exact sensor model, full-scale range, mounting coupling, and subject state during this recording are not in the export.

## 10. Existing Pipeline Failure Explanation

The exported JSON independently matches the source trace from Phase 4B.1:

1. **Input validation succeeded**: `SCGInput` accepted 6,469 samples, finite strictly increasing timestamps, equal axis lengths, valid units, and the pause interruption entry; missing fraction 0.
2. **Preprocessing timestamp diagnostics executed** using nominal 50 Hz:
   - `nominal_sampling_rate_hz = 50.0`, `gap_threshold_s = 0.06`
   - `n_input_samples = 6469`
   - `n_gap_boundaries = 0`
   - `n_irregular_interval_boundaries = 6468`
3. **Filter design failed** in `preprocessScg` because `designBandpassSos(fs=50.0, low=0.5, high=30.0, order=4)` triggered `validateBand` Nyquist check (`30.0 >= 25.0`). The returned failure was `unsupported_configuration` with detail:

   ```text
   filter_design: high cutoff 30.0 Hz is at or above Nyquist 25.0 Hz for fs=50.0 Hz
   ```

4. **Base segmentation was never executed**: `n_base_segments = 0` is the initial diagnostic placeholder; `baseSegments()` is called only after successful filter design. Thus 6,468 irregular boundary flags were recorded but never used to construct segments in this run.
5. **Quality assessment returned early**: with zero preprocessed segments it returned `quality_category = unrated`, `quality_score = null`, `usable_segment_indices = []`, and reason `unsupported_configuration`.
6. **Estimation returned early**: with no quality-usable segments, `estimate_scg` returned unavailable reason `unsupported_configuration` with `unavailable_detail = "no quality-usable segments"`; no PCA, envelope, candidate peaks, intervals, or staleness evaluation ran.

The absence of candidate detections in this JSON is therefore **not** evidence that the raw recording lacks useful signal; the algorithm never reached candidate detection. Do not weaken thresholds or change algorithms based on this failure; first make acquisition sampling-rate metadata and filter/timestamp contracts coherent in an approved future task.

## 11. Confirmed Findings, Hypotheses and Unknowns

### Confirmed findings

- Archive contains exactly `scg_raw.csv` and `diagnostic_report.json`; SHA-256 `ba10d3e2496d13c6c6bab66d50efa386d77d08a63f581e38ff782c112cc42776`.
- 6469 samples, 51.888165 s span, mean rate 124.652703 Hz, median rate 124.594972 Hz.
- Intervals: mean 8.0223 ms, median 8.0260 ms, std 0.0102 ms, range 7.9955-8.0931 ms.
- Strictly increasing timestamps, 0 duplicates, 0 non-monotonic intervals, 0 missing CSV sample fields, 0 gap boundaries at 50 Hz contract.
- All 6468 intervals exceed the 50 Hz 25% irregularity tolerance; filter design fails at 30 Hz vs Nyquist 25 Hz.
- Current session ends with `unsupported_configuration`; processing never reaches segmentation/filtering/PCA/peaks/quality scoring.
- Raw signal is gravity-dominated with nonstationary dynamic variation/transients; no long clipping plateaus detected.

### Hypotheses requiring further evidence

- The device sensor HAL delivers ~125 Hz for `SENSOR_DELAY_GAME`; actual hardware scheduling reason is not established by this archive.
- Some dynamic/spectral components could contain mechanical cardiac activity, but movement/contact/respiratory/device sources have not been excluded.
- Quiet intervals may be more suitable for future controlled analysis, but no cardiac presence is proven.

### Unresolved questions

- What is the device accelerometer model, declared range/resolution, and actual configured sampling period? (not exported)
- Are observed spectral peaks repeatable across stationary recordings at fixed placement/orientation?
- What component structure appears during quiet stationary periods vs talking/movement/breathing?
- Would any candidate SCG component align with an independent reference signal?
- What is the correct sampling-rate/filter contract to approve for Phase 4C? (do not implement here)

## 12. Recommended Controlled Experiments

All experiments should use a coherent future diagnostic build after an approved fix to the sampling-rate/filter contract, and should export raw timestamps/axes for independent analysis. Do not use BPM availability alone as success.

1. **Stationary chest placement baseline**: seated upright, phone flat against mid-sternum, fixed orientation; 30-60 s per trial, at least 3 repeats; allow 5-10 s initial stabilization and report both full and post-stabilization windows.
2. **Repeated placement**: remove/reposition phone between trials at same documented anatomical location; compare cross-trial axis statistics, spectra, coherence, and candidate components.
3. **Orientation comparison**: portrait, landscape, and reversed orientation at same placement; compare axis distribution/gravity vector; useful to distinguish orientation-dependent coupling from movement.
4. **Multiple chest locations**: upper/mid/lower sternum or documented comfortable positions; analyze each axis independently.
5. **Quiet breathing vs breath-hold vs speaking**: controlled conditions if comfortable/safe; identifies respiratory/speech movement components in frequency/time domains.
6. **Controlled movement trials**: same stationarity followed by deliberate phone movement/talking; establishes movement signatures and validates artifact rejection without confusing them with cardiac signal.
7. **Quietest-window consistency**: apply the documented vector-dynamic-RMS criterion to each trial; compare quiet windows across repeats for persistent components; do not assume quiet = cardiac.
8. **Independent reference (research setting only)**: if available, compare timing/frequency with an independent pulse/ECG reference under approved protocol; otherwise remain explicitly non-diagnostic and do not claim physiological validity.

## 13. Proposed Next Milestone

**Proposed next milestone (not implemented):** obtain approval for a Phase 4C work item to make the Android SCG sampling-rate contract coherent with physical sensor delivery and the configured filter, including explicit validation/diagnostics for effective sampling rate, after which controlled SCG recordings can be re-collected and analyzed with this same read-only analysis pipeline. Do not implement acquisition/filter/timestamp/algorithm changes until that approval.

## Generated Files

All generated files are in the dedicated output directory:

`C:\Vishranth\Projects\Cardion\phase4b2_scg_analysis_a5278227`

- `01_raw_xyz_complete.png`
- `02_acceleration_magnitude_complete.png`
- `03_axis_x_complete.png`
- `04_axis_y_complete.png`
- `05_axis_z_complete.png`
- `06_windowed_statistics.png`
- `07_dynamic_acceleration_over_time.png`
- `08_quietest_interval_zoom.png`
- `09_welch_psd_axes.png`
- `10_spectrogram_axes.png`
- `11_band_energy_windows.png`
- `12_coherence_axes.png`
- `analysis_summary.json`
- `CARDION_PHASE_4B_2_RAW_SCG_ANALYSIS.md`
- `analyze_recording.py`

No Kotlin/Python/YAML/XML/test/research/artifact files were modified. The original archive was not modified; outputs were written only to the new dedicated directory.
