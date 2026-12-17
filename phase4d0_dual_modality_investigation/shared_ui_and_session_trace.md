# Shared Application, Session Lifecycle, Export, and UI Trace (Task 4)

**Scope:** `MainActivity.kt`, `MeasurementSession.kt`, `DiagnosticExporter.kt`, `HistoryStore.kt`, `SCGEngine.kt`, `PPGEngine.kt`, `EngineContracts.kt`, `screen_measure.xml`.

---

## 1. Classification of Hypotheses A–E (Task 4)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **A. Estimation genuinely returns no BPM** | **TRUE (`CONFIRMED`)** | Both `SCGEngine.process` (`SCGEngine.kt:63-87`) and `PPGEngine.process` (`PPGEngine.kt:62-86`) return `EngineResult.unavailable(...)` with `heartRateBpm = null` and a non-null `reasonCode` whenever `estimateScg` / `estimatePpg` returns `UNAVAILABLE`. |
| **B. Estimation returns a BPM but the UI fails to display it** | **FALSE (`CONFIRMED`)** | `MainActivity.renderResult` (`MainActivity.kt:813-820`) formats `estimateValue.text = String.format(Locale.US, "%.1f", estimate)` whenever `estimateStatus == EXPERIMENTAL_ESTIMATE && heartRateBpm != null`. |
| **C. Estimation is never executed** | **FALSE (`CONFIRMED`)** | `startTicker` (`MainActivity.kt:596-621`) invokes `processSnapshot` every 500 ms once `snap.timestampsS.size >= 2`, and `stopMeasurement` (`MainActivity.kt:743`) invokes it on stop. Both `SCGEngine` (`line 29`) and `PPGEngine` (`line 30`) call `estimateScg` / `estimatePpg` unconditionally inside `try`. |
| **D. Estimation is executed but its result is discarded** | **FALSE (`CONFIRMED`)** | `startTicker` renders the returned `EngineResult` on the main thread when `isActive && session === current && current.phase() == RUNNING`. `stopMeasurement` stores `result` in `completedSession` (`ExportSession`), renders it via `renderResult(result)`, and persists it to `HistoryStore`. |
| **E. The UI displays signal quality independently of estimation status** | **TRUE (`CONFIRMED`)** | `MainActivity.renderResult` (`MainActivity.kt:837, 840-863`) unconditionally invokes `renderQuality(result)` for both `EXPERIMENTAL_ESTIMATE` and `UNAVAILABLE`. Any non-`UNRATED` `qualityCategory` (`GOOD`, `FAIR`, `POOR`, `UNUSABLE`) with a non-null `qualityScore` is displayed on screen. |

---

## 2. Shared Application & Lifecycle Findings

### 2.1 Unconditional Quality Display & `UNUSABLE` Score Ambiguity (`P0-1`, `CONFIRMED`)
- **Location:** `MainActivity.kt:840-863`, `SCGQuality.kt:142-145`, `PPGQuality.kt:144-147`.
- When `usableSegmentIndices` is non-empty (`GOOD`/`FAIR`/`POOR`) and estimation fails (`NO_CONSISTENT_ESTIMATE` or `ESTIMATE_STALE`), `SCGEstimation.kt:181-200` and `PPGEstimation.kt:145-164` propagate `quality.qualityCategory` and `quality.qualityScore` into `EngineResult.unavailable(...)`. UI shows `"Good"` + `"0.99"` while BPM shows `"—"` (`[no_consistent_estimate]`).
- Even when `usableSegmentIndices` is **empty** (`UNUSABLE`, e.g., `NOISE` or `MOTION_ARTIFACT`), `SCGQuality`/`PPGQuality` still set `qualityScore = allScore` (non-null) alongside `analyzedDurationS = 0.0` and `analyzedSampleCount = 0`. `MainActivity.renderQuality` renders `"Unusable"`, `"0.xx"`, progress bar, and `"Heuristic quality score (0–1, not clinical) from 0.0 s analyzed (0 samples)."`, which is internally contradictory for the user.

### 2.2 Cumulative Full-Session Re-Evaluation on Every 500 ms Tick (`P0-2`, `CONFIRMED`)
- **Location:** `MainActivity.kt:596-621`, `MeasurementSession.kt:234-256`.
- `startTicker` calls `current.snapshot(nowMono)` every 500 ms, copying **all samples since `t = 0`** into `SCGEngine.process` / `PPGEngine.process`.
- Neither engine analyzes a trailing live window (e.g., most recent 15–30 s) or separates initial contact settling from steady state.
- Therefore, an initial 1–5 s placement transient (almost universal when placing a phone on the chest or placing a fingertip on the camera/flash) remains inside the single continuous segment for the entire measurement, distorting global `p95` / `p95-p5` / `skewness` / PCA / `interval_cv` and permanently blocking BPM estimation.
- Additionally, `stopMeasurement` (`MainActivity.kt:743`) executes `processSnapshot(snap, nowS)` synchronously on the main UI thread rather than `Dispatchers.Default`, and re-processing grows `O(N)` every 500 ms (FFT/Hilbert + SOS filtering on cumulative arrays).

### 2.3 Pause/Resume Interruption Clock Mismatch (`P0-3`, `CONFIRMED`)
- **Location:** `MeasurementSession.kt:151-206`, `MainActivity.kt:680, 708`.
- `MeasurementSession.noteFirstSampleClock` aligns `monotonicNowS()` (`SystemClock.elapsedRealtimeNanos() * 1e-9`) to the sensor sample clock via `clockOffsetS = firstSampleTs - startMonotonicS`, used by `sampleClockNow(nowMono)` for `nowS` staleness checks (`MainActivity.kt:604, 735`).
- However, `pause(nowMono)` and `resume(nowMono)` (`MainActivity.kt:680, 708`) and `stop(nowMono)` (`MainActivity.kt:736`) store `SensorInterruption(pauseStartedAtS, nowS, "pause")` / `PPGInterruption(...)` using **unaligned `nowMono`**, not `sampleClockNow(nowMono)`.
- If Camera2 timestamps use `CLOCK_MONOTONIC` (`TIMESTAMP_SOURCE_UNKNOWN`) while `elapsedRealtimeNanos` includes deep-sleep time, `ppgInterruptions` bounds do not match `timestampsS` during paused sessions.

### 2.4 Diagnostic Export & UI Diagnostic Visibility (`P3-1`, `CONFIRMED`)
- `DiagnosticExporter.kt:115-311` accurately exports full `engine_diagnostics`, `candidate_detection` (`n_candidates_total`, `n_intervals_total`, `n_intervals_too_short`, `n_intervals_too_long`, `interval_cv`, `unavailable_detail`), and `sampling_irregularity` (`timestamp_interval_statistics`).
- However, `btnExportDiagnostics` is only shown after `stopMeasurement` (`MainActivity.kt:772`), and `MainActivity` never displays `unavailable_detail`, `n_candidates_total`, or measured FPS/Hz in the live UI, leaving the user with only generic `[no_consistent_estimate]` or `[irregular_sampling]` codes.
