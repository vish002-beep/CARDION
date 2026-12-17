# Recommended Repairs & Final Decision Gate (Tasks 8 & 9)

**Policy:** Preserve strict SCG/PPG modality separation, preserve timestamp provenance (no interpolation/resampling/sample fabrication), and **do not fabricate BPM by weakening safety/consistency safeguards**.

---

## 1. Smallest Coherent Repair Plan (Prioritized)

### Step 1 (`P3` / Diagnostic First — Immediate Evidence Gathering for PPG)
Before altering PPG signal thresholds blindly, capture real PPG hardware evidence:
1. **Add Camera2 telemetry to `CameraPpgAcquirer` & `DiagnosticExporter`** (optional metadata/diagnostics fields only, preserving existing schema):
   - Record camera `CONTROL_AE_TARGET_FPS_RANGE` selected/supported, `SENSOR_INFO_TIMESTAMP_SOURCE` (`UNKNOWN` vs `REALTIME`), frame luma saturation/range diagnostics, and dropped `ImageReader` callback count.
2. **Collect 2–3 controlled physical recordings via existing SAF export (`.zip`):**
   - Resting fingertip PPG (20–30 s, steady contact).
   - Resting chest SCG (20–30 s, phone placed steadily before clicking Start or keeping initial 5 s still).
   - Inspect `ppg_raw.csv` + `diagnostic_report.json` to confirm which exact `UnavailableReason` fires on physical PPG.

### Step 2 (`P1-PPG-1` — PPG Effective Sampling-Rate Contract, Mirroring Phase 4C.2)
1. **Configure Camera2 FPS stability cleanly in `CameraPpgAcquirer.kt`:**
   - Query `CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES` and select a stable range covering `30` fps (e.g. `[30, 30]` if supported, else best range containing `30`), without violating device hardware limits.
   - Evaluate `CONTROL_AE_LOCK` / `CONTROL_AWB_LOCK` only after torch stabilization (or test experimentally before locking so exposure doesn't freeze too dark/saturated).
2. **Implement timestamp-derived effective sampling-rate estimation for PPG** (separate `PPGSamplingRate.kt` / `ppg/sampling_rate.py`, keeping SCG and PPG independent):
   - Retain `30.0 Hz` as `nominalSamplingRateHz` provenance only.
   - Derive effective FPS from `timestampsS` (using the same robust midhinge + gap/interruption exclusion approach, tuned to PPG `gap_abs_floor_s = 0.10`), propagate into `PPGMetadata.effectiveSamplingRateHz`, `PPGPreprocessing` (`irregularBoundary`, `designBandpassSos`, `pgArtifactProfile`), `PPGQuality` (`spectralFlatness`), and `PPGEstimation` (`distanceSamples`).

### Step 3 (`P1-SCG-1`, `P1-SCG-2` — SCG Gravity-Free Motion Proxy & Causal Baseline Anchoring)
1. **Fix `motionProfile` in `SCGPreprocessing.kt` and `python/cardion_research/qc/motion.py`:**
   - Subtract local/segment static gravity before computing dynamic motion RMS (e.g., first-order difference / jerk-RMS or segment-median-vector subtraction `||a[i] - median_vector||` or short causal high-pass / moving-median subtraction of each axis), so `baseline` reflects resting dynamic vibration (~`0.05–0.15 m/s^2`) rather than `~9.81 m/s^2` gravity!
   - Re-verify against `a5278227`: the `0–5 s` (`4.58 m/s^2` dynamic RMS) and `45–52 s` (`4.91 m/s^2` dynamic RMS) handling bursts will be cleanly split out as `motion_artifact`, isolating the quiet `~10–40 s` resting chest span!
2. **Add causal first-sample anchoring per run in `SCGPreprocessing.kt` & `scg/preprocessing.py`:**
   - Subtract `runRaw[0]` (per axis) before `applySos` (matching `PPGPreprocessing.kt:411-412` / `ppg/preprocessing.py:503`) so `~9.8 m/s^2` static gravity never causes a causal IIR startup step transient at sample 0.

### Step 4 (`P0-2`, `P1-SCG-3`, `P1-SCG-4`, `P1-PPG-2` — Live Windowing & Robust Within-Segment Estimation)
1. **Live trailing analysis window in `MainActivity.startTicker()` (`P0-2`):**
   - In live mode (`causal_live`), evaluate a bounded trailing window (e.g. last 20–30 s of `MeasurementSession` or skip initial `1–2 s` contact settling if needed, while preserving full raw session in `MeasurementSession` for export/stop) — or let `estimateScg` / `estimatePpg` evaluate rolling/recent sub-windows inside usable segments so early placement transients do not permanently poison the session.
2. **Local/windowed envelope normalization in SCG (`P1-SCG-3`) & local amplitude scaling in PPG (`P1-PPG-2`):**
   - Replace segment-wide global `percentile(env, 95.0)` in `detectPeaksAdaptive` (or apply windowed local percentile/MAD scaling, e.g. 5–8 s sliding scale) so a localized transient cannot suppress resting cardiac peaks elsewhere in a long segment.
3. **Robust interval consistency without weakening accuracy (`P1-SCG-4`, `P1-PPG-2`):**
   - Instead of rejecting an entire 30–50 s segment because of 1 outlier interval (`tooShort > 0 || tooLong > 0`), evaluate consistency on valid consecutive intervals (or the best contiguous consistent sub-window of `>= minIntervalCount` intervals, requiring both a minimum inlier fraction e.g. `>= 70–80%` and `CV <= maxIntervalCv` over inliers), while preserving `NO_CONSISTENT_ESTIMATE` whenever no consistent cardiac cluster exists.

### Step 5 (`P0-1`, `P0-3`, `P2` — UI Clarity, Clock Alignment, and Pulsatility Gate)
1. **`MeasurementSession.kt` (`P0-3`):** Convert `pause`/`resume`/`stop` interruption timestamps with `sampleClockNow(nowMono)` when `clockOffsetS` is finite so Camera2 pause intervals match `timestampsS`.
2. **`MainActivity.kt` (`P0-1`):** Clarify UI state when `estimateStatus == UNAVAILABLE` with `GOOD`/`FAIR`/`POOR` quality (e.g., show `"Signal clean, no consistent cardiac rhythm yet"` vs `"Unusable"` hiding bogus `"0.0 s analyzed"`).
3. **`PPGQuality` / `SCGQuality` (`P2`):** Add explicit non-pulsatility / low-SNR check (and tune after real PPG recordings are collected).

---

## 2. Expected Files Affected by Each Proposed Repair

| Repair | Android Files | Python Files |
|---|---|---|
| **PPG effective sampling rate (`P1-PPG-1`)** | `CameraPpgAcquirer.kt`, `MeasurementSession.kt`, `PPGInput.kt`, `PPGSamplingRate.kt` (new), `PPGPreprocessing.kt`, `PPGQuality.kt`, `PPGEstimation.kt`, `PPGEngine.kt`, `DiagnosticExporter.kt` | `ppg/sampling_rate.py` (new), `ppg/inputs.py`, `ppg/preprocessing.py`, `ppg/quality.py`, `ppg/estimation.py`, `ppg/engine.py` |
| **SCG gravity-free motion + anchoring (`P1-SCG-1`, `P1-SCG-2`)** | `SCGPreprocessing.kt` | `qc/motion.py`, `scg/preprocessing.py` |
| **Windowed normalization & robust interval consistency (`P1-SCG-3/4`, `P1-PPG-2`)** | `Peaks.kt`, `SCGEstimation.kt`, `PPGEstimation.kt` | `dsp/peaks.py`, `scg/estimation.py`, `ppg/estimation.py` |
| **Live windowing, pause clock, UI clarity (`P0-1/2/3`)** | `MainActivity.kt`, `MeasurementSession.kt`, `strings.xml` | *(Android-only)* |

---

## 3. Required Python / Kotlin Regression Tests (Before Any Code Changes Are Accepted)

1. **SCG motion-with-gravity test (Python + Kotlin):** 124.6 Hz SCG with `~9.7 m/s^2` static gravity, `4.5 m/s^2` handling bursts at start/end, and low-amplitude (`0.03 m/s^2`) periodic cardiac pulses in the middle -> must reject the bursts and recover BPM from the quiet segment; and must still reject noise-only middle segments as `NO_CONSISTENT_ESTIMATE`.
2. **SCG causal startup anchoring test (Python + Kotlin):** Static `9.8 m/s^2` Z offset in `causal_live` mode must not create a `> 1 m/s^2` startup spike at sample 0.
3. **Replay of historical hardware fixture `a5278227`:** Verify whether `a5278227` yields clean segments after gravity-free motion rejection and produces honest diagnostic behavior without forcing BPM if resting SNR is insufficient.
4. **PPG variable/non-30Hz FPS suite (Python + Kotlin):** 15 fps, 24 fps, 60 fps, and AE FPS transition with `nominal = 30.0 Hz` -> must measure effective rate, pass stable non-30Hz rates, and reject rate changes.
5. **PPG non-pulsatile & dicrotic-notch tests (Python + Kotlin):** Low-amplitude sensor noise (above `1e-9`!) and dicrotic notches at `+0.33 s` (`> 0.30 s`).
6. **Android `MeasurementSessionTest` + `DiagnosticExporterTest` + `MainActivity` tests:** Offset-clock pause interruptions, live trailing-window processing, `GOOD`-quality + `NO_CONSISTENT_ESTIMATE` export parity, and UI rendering of `UNUSABLE` vs `GOOD` + `UNAVAILABLE`.

---

## 4. Final Decision Gate Answers (Task 9)

1. **Exact reason SCG does not produce BPM:** **`CONFIRMED` (code + `a5278227` replay):** Gravity (~9.7 m/s²) is not subtracted in `motionProfile` (`threshold ≈ 29 m/s^2`), so start/end handling bursts are not rejected; raw axes (with ~9.5 m/s² gravity) are causally filtered without first-sample anchoring; `detectPeaksAdaptive` normalizes by global `p95` across the full cumulative segment, suppressing resting peaks (`12` candidates in `51.888 s`); and `estimateScg` rejects the entire segment on any single out-of-bounds interval or `CV > 0.20` — all while `SCGQuality` scores the segment `GOOD (0.995)`.
2. **Exact reason PPG does not produce BPM:** **Partially `CONFIRMED` in code, hardware root cause `NOT YET VERIFIED` pending real PPG capture:** PPG lacks a timestamp-derived effective sampling-rate contract (hardcoded `30.0 Hz`, uncontrolled Camera2 FPS/AE), lacks pulsatility/SNR checks in `PPGQuality` (`flatline_std = 1e-9`), and uses cumulative-session global `p95 - p5` / `skewness` + zero-outlier-tolerance interval checks in `PPGEstimation`. Whether physical runs fail via `NO_CONSISTENT_ESTIMATE`, `ESTIMATE_STALE`, or `UNUSABLE` (`NOISE`) requires inspecting at least one physical PPG `.zip` export.
3. **Shared application-level issue?** **No result-discarding or skipped-estimation bug.** Shared **amplifiers** exist: `MainActivity.renderQuality` displays quality scores independently of estimation status (`P0-1`), `startTicker` passes cumulative from-`t=0` buffers (`P0-2`), and `pause`/`resume` use unaligned `monotonicNowS()` (`P0-3`).
4. **Are fresh physical recordings required?** **YES — mandatory.** Zero real PPG recordings exist in the repo, and SCG has only one recording (`a5278227`) with heavy handling bursts and no reference HR.
5. **Smallest coherent repair plan:** (1) Capture diagnostic `.zip` from real PPG + quiet SCG; (2) Add PPG effective sampling-rate contract + Camera2 FPS range control; (3) Subtract gravity in SCG `motionProfile` + anchor causal SCG filtering; (4) Add trailing live windowing + local/windowed peak normalization + outlier-tolerant consistent-subwindow check; (5) Fix `MeasurementSession` pause clock alignment and UI quality/unavailable clarity.
6. **Expected files affected:** Listed in Section 2 above.
7. **Required regression tests:** Listed in Section 3 above.
8. **Remaining unknowns:** Physical Camera2 FPS behavior and Y-luma AC/DC SNR on target phone hardware; resting chest SCG cardiac SNR in quiet segments; optimal dicrotic-notch / S1-S2 handling validated against reference pulse oximeter / ECG.
