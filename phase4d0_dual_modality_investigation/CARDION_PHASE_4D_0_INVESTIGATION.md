# CARDION Phase 4D.0 — Complete SCG + PPG BPM Estimation Failure Investigation

**Investigation Type:** Read-Only Forensic Source & Artifact Investigation  
**Date:** 2026-12-17  
**Repository:** `C:\Vishranth\Projects\Cardion` (Android subproject: `C:\Vishranth\Projects\Cardion\CARDION`)  
**Reported Symptom:**
- SCG reports signal quality but does not produce BPM.
- PPG reports signal quality but does not produce BPM.

> [!IMPORTANT]
> **Read-Only Compliance:** No existing source files, configuration files, tests, fixtures, XML layouts, research repositories, or prior Phase 4B.2/4C.1/4C.2 outputs were modified, deleted, or overwritten. All findings below are grounded strictly in observed repository files, existing build/test artifacts, and prior recorded analysis artifacts.

---

## 1. Executive Summary

### 1.1 Is there a shared UI / result-discarding bug?
**NO (`CONFIRMED`).** Neither modality fails because an estimated BPM is computed and lost/hidden by the UI:
1. Both `SCGEngine.process` and `PPGEngine.process` execute preprocessing -> quality assessment -> estimation on every 500 ms live ticker (`MainActivity.startTicker`) and on stop (`MainActivity.stopMeasurement`).
2. `MainActivity.renderResult` faithfully renders `heartRateBpm` whenever `estimateStatus == EXPERIMENTAL_ESTIMATE` and renders `"—"` with `[reason_code]` when `estimateStatus == UNAVAILABLE`.
3. **Why quality appears without BPM (`CONFIRMED`):**
   - `SCGQuality` and `PPGQuality` compute **signal-integrity heuristics only** (clipping, relative burst proxy, interval deviation, flatline, and bandpass spectral flatness). Neither checks periodicity, cardiac-band SNR, or beat-interval consistency.
   - Even `QualityCategory.UNUSABLE` receives a numeric `qualityScore` (`0.0..1.0`) when preprocessed segments exist (`SCGQuality.kt:142-145`, `PPGQuality.kt:144-147`).
   - `MainActivity.renderResult` unconditionally calls `renderQuality(result)` (`MainActivity.kt:837, 840-863`), displaying `"Good"`, `"Fair"`, `"Poor"`, or `"Unusable"` alongside the score bar independently of `estimateStatus`.
4. **Shared lifecycle amplifier (`CONFIRMED`):** `MainActivity.startTicker()` passes the **entire cumulative session snapshot from `t = 0`** into the engines every 500 ms (`MainActivity.kt:605-610`). Any early placement/contact transient or single bad interval poisons global segment statistics (`p95`, `p95 - p5`, `skewness`, PCA, interval `CV`) for the remainder of the session.

### 1.2 Why SCG reports signal quality but does not produce BPM
Following Phase 4C.2 (which fixed the 50 Hz vs ~124.65 Hz sampling-rate contract so SCG now passes preprocessing and reaches estimation), **three confirmed modality-specific estimation/preprocessing defects** explain why SCG produces `GOOD` quality yet `NO_CONSISTENT_ESTIMATE`:

1. **`P1` (`CONFIRMED`) — Gravity is NOT subtracted before SCG motion rejection:** `SCGPreprocessing.kt:65-91` (`motionProfile`, mirrored from `python/cardion_research/qc/motion.py:32-68`) computes rolling RMS of total raw magnitude `sqrt(x^2 + y^2 + z^2)` (~9.7 m/s² gravity baseline) and thresholds at `3.0 * median(rms)` (~29.0 m/s²). In the historical hardware recording (`a5278227`), 0–5 s and 45–52 s contain huge handling bursts (`vector_dynamic_rms = 4.58–4.91 m/s^2`, `mag_max = 21.26 m/s^2`), yet **zero samples are rejected** (`motion_fraction = 0.0`, quality = `GOOD` `0.9949875`).
2. **`P1` (`CONFIRMED`) — Global `p95` envelope normalization & global PCA suppress cardiac peaks:** `SCGEstimation.kt:75-122` computes one global PCA over the full segment and `Peaks.kt:176-189` (`detectPeaksAdaptive`) normalizes the Hilbert envelope by its **global 95th percentile** (`scale = percentile(env, 95.0)`, threshold `0.30 * p95`). Unrejected handling transients (plus the unanchored causal filter startup transient from `~9.5 m/s^2` gravity at `SCGPreprocessing.kt:493-498`) set `p95` far above resting cardiac vibrations, leaving only ~12 transient peaks across `51.888 s` (~4.7 s mean interval -> `tooLong > 0` -> `NO_CONSISTENT_ESTIMATE`).
3. **`P1` (`CONFIRMED`) — Zero outlier tolerance in interval consistency:** `SCGEstimation.kt:295-314` rejects the entire segment if even one interval lies outside `[0.30 s, 1.50 s]` (`40–200 BPM`) or `CV > 0.20`, with no sliding-window recovery.
4. **`P2` (`HYPOTHESIS / NOT YET VERIFIED`):** Even after removing gravity and handling transients, resting smartphone chest SCG SNR and S1/S2 (`AO`–`AC` ~0.30–0.35 s near `refractoryS = 0.30 s`) separation require controlled resting recordings with reference ground truth to verify.

### 1.3 Why PPG reports signal quality but does not produce BPM
Unlike SCG, **zero real Android PPG hardware recordings or diagnostic bundles exist in the repository (`NOT YET VERIFIED` on hardware)**. From source inspection, **two confirmed defects** and **one hardware-dependent hypothesis** explain the symptom:

1. **`P1` (`CONFIRMED`) — PPG still uses static `30.0 Hz` nominal sampling-rate contract:** Phase 4C.2 modified only SCG (`CARDION_PHASE_4C_2_SAMPLING_RATE_IMPLEMENTATION_REPORT.md:67`). `CameraPpgAcquirer.kt:296` hardcodes `NOMINAL_SAMPLING_RATE_HZ = 30.0` and `openCaptureSession` (`CameraPpgAcquirer.kt:214-218`) sets `CONTROL_MODE_AUTO` without `CONTROL_AE_TARGET_FPS_RANGE`. `PPGPreprocessing.kt:203-288`, `PPGQuality.kt:42-46,94,172-177`, and `PPGEstimation.kt:103-107,184` use static `30.0 Hz` for irregularity splitting (`[25.0, 41.67] ms`), filter design, spectral flatness, and `distanceSamples = round(0.30 * 30)`. *Note:* If camera FPS deviates beyond `±25%` (`< 24 Hz` or `> 40 Hz`), preprocessing returns `IRREGULAR_SAMPLING` with `QualityCategory.UNRATED` (no quality). If camera FPS stays within `24–40 Hz` (e.g., 25–30 fps) for `>= 10 s`, it passes preprocessing and reports a quality score (`GOOD`/`FAIR`/`POOR` or `UNUSABLE`).
2. **`P1` (`CONFIRMED`) — Strict global amplitude/polarity & zero-outlier interval gating:** `PPGEstimation.kt:47-81, 245-287` uses global `p95 - p5`, `median`, and `skewness` over the full cumulative segment (`MainActivity.startTicker`), `refractoryS = 0.30 s`, and rejects the entire segment on any single interval outside `[0.30 s, 1.50 s]` or `CV > 0.20` (e.g., from initial finger-placement drift, a missed beat, or a prominent dicrotic/diastolic peak `> 0.30 s` post-systole).
3. **`P2` (`HYPOTHESIS`) — Camera2 Auto-Exposure + 8-bit luma AC attenuation / non-pulsatile `GOOD` quality:** `CameraPpgAcquirer` leaves AE/AWB unlocked (`CONTROL_MODE_AUTO`) and averages central 8-bit Y luma (`0..255`). Low AC/DC modulation or AE gain pumping can leave no detectable systolic peaks while `PPGQuality` (`flatline_std = 1e-9` and bandpass-shaped `0.5–4.0 Hz` spectral flatness) still scores the recording `FAIR`/`GOOD` (or `UNUSABLE` with a numeric score shown in UI). **A real Android PPG diagnostic `.zip` export is required to confirm which exact `UnavailableReason` fires on device.**

---

## 2. Repository State (Task 1)

| Item | Observed State (`CONFIRMED`) |
|---|---|
| Root directory | `C:\Vishranth\Projects\Cardion` |
| Root Git status (`git status`) | Branch `master` (up to date with `origin/main`, HEAD `aee6a59`). **Dirty working tree** from Phase 4C.2: 6 modified tracked files (`python/cardion_research/scg/{__init__,engine,estimation,inputs,preprocessing,quality}.py`) and 9 untracked paths (`CARDION/`, `phase4b2_scg_analysis_a5278227/`, `phase4c1_sampling_rate_investigation/`, `phase4c2_sampling_rate_implementation/`, `python/cardion_research/scg/sampling_rate.py`, `python/tests/fixtures/`, `python/tests/test_scg_hardware_rate_fixture.py`, `python/tests/test_scg_sampling_rate.py`, `python/tests/test_scg_sampling_rate_integration.py`). |
| Android subproject Git (`CARDION/.git`) | Nested Git repo on `main` (`520138a Initial commit`). **Dirty:** `README.md` modified; `.gitignore`, `app/`, `build.gradle.kts`, `gradle.properties`, `gradlew`, `gradlew.bat`, `settings.gradle.kts`, `gradle/` untracked. |
| Existing Android build outputs | `CARDION/app/build/outputs/apk/debug/app-debug.apk`, `output-metadata.json`; lint report `CARDION/app/build/reports/lint-results-debug.txt` (**0 errors, 49 warnings**); 9 JUnit XML files in `CARDION/app/build/test-results/testDebugUnitTest/` totaling **85 tests, 0 failures, 0 errors, 0 skipped** (timestamp `2026-12-16T20:21:47–49`). *(Observed from existing build artifacts; no rebuild executed.)* |
| Diagnostic export architecture | `DiagnosticExporter.kt` writes `<session>.zip` via Android SAF containing `scg_raw.csv` or `ppg_raw.csv` (verbatim recorded timestamps + empty fields for missing samples) and `diagnostic_report.json` (`report_schema_version = "1.0-phase4a"`), including `session`, `measurement`, `sampling_configuration`, `sampling_irregularity`, `quality_assessment`, `candidate_detection`, `configuration`, and full `engine_diagnostics`. |
| Existing real recordings in workspace | **SCG:** 0 raw CSVs in workspace, 1 prior hardware diagnostic analysis in `phase4b2_scg_analysis_a5278227/` (`analysis_summary.json`, `6469` samples, `51.888 s`, `124.653 Hz`, sourced from external `cardion_scg_a5278227_diagnostics.zip`). **PPG:** 0 real recordings or exports anywhere in workspace. |

---

## 3. Exact Files Inspected

### Android Implementation (`CARDION/app/src/main/`)
- `kotlin/com/cardion/app/acquisition/sensor/SensorScgAcquirer.kt`
- `kotlin/com/cardion/app/acquisition/camera/CameraPpgAcquirer.kt`
- `kotlin/com/cardion/app/core/config/{SCGConfig.kt, PPGConfig.kt, ConfigJson.kt, ConfigSupport.kt}`
- `kotlin/com/cardion/app/core/contracts/EngineContracts.kt`
- `kotlin/com/cardion/app/core/dsp/{Filters.kt, MathSupport.kt, Peaks.kt}`
- `kotlin/com/cardion/app/core/scg/{SCGInput.kt, SCGSamplingRate.kt, SCGPreprocessing.kt, SCGQuality.kt, SCGEstimation.kt, SCGEngine.kt}`
- `kotlin/com/cardion/app/core/ppg/{PPGInput.kt, PPGPreprocessing.kt, PPGQuality.kt, PPGEstimation.kt, PPGEngine.kt}`
- `kotlin/com/cardion/app/session/{MeasurementSession.kt, HistoryStore.kt}`
- `kotlin/com/cardion/app/export/DiagnosticExporter.kt`
- `kotlin/com/cardion/app/ui/{MainActivity.kt, WaveformView.kt, PulseGlyphView.kt}`
- `res/layout/screen_measure.xml`, `res/values/strings.xml`, `app/build.gradle.kts`

### Python Research Reference & Tests
- `python/configs/{phase2_scg.yaml, phase2_ppg.yaml}`
- `python/cardion_research/scg/{inputs.py, sampling_rate.py, preprocessing.py, quality.py, estimation.py, engine.py, benchmark.py}`
- `python/cardion_research/ppg/{inputs.py, config.py, preprocessing.py, quality.py, estimation.py, engine.py, benchmark.py}`
- `python/cardion_research/dsp/{filters.py, peaks.py, spectral.py}`
- `python/cardion_research/qc/motion.py`
- `python/tests/test_{scg,ppg}_*.py`

### Android Tests, Fixtures, Build Reports & Prior Investigation Reports
- `CARDION/app/src/test/kotlin/com/cardion/app/` (`EngineParityTest.kt`, `SCGSamplingRateTest.kt`, `MeasurementSessionTest.kt`, `DiagnosticExporterTest.kt`, `EngineContractsTest.kt`, `FiltersTest.kt`, `SCGConfigTest.kt`, `PPGConfigTest.kt`)
- `CARDION/app/src/test/resources/fixtures/{scg_hw_rate_124_6.txt, ppg_clean.txt}`
- `CARDION/app/build/reports/lint-results-debug.txt`, `CARDION/app/build/test-results/testDebugUnitTest/TEST-*.xml`
- `phase4b2_scg_analysis_a5278227/{CARDION_PHASE_4B_2_RAW_SCG_ANALYSIS.md, analysis_summary.json}`
- `phase4c1_sampling_rate_investigation/CARDION_PHASE_4C_1_SAMPLING_RATE_INVESTIGATION.md`
- `phase4c2_sampling_rate_implementation/CARDION_PHASE_4C_2_SAMPLING_RATE_IMPLEMENTATION_REPORT.md`
- `documentation/{PHASE_2_SCG_ENGINE.md, PHASE_2_PPG_ENGINE.md, PHASE_3_AUDIT.md, PHASE_3_REMEDIATION.md, PHASE_3_SIGNAL_PROCESSING_REPORT.md}`
- `research/pulsedroid/app/src/main/java/com/pulsedroid/app/sensor/CameraPpgManager.kt`

---

## 4. Prioritized Findings Summary (Task 8)

| ID | Priority | Modality / Scope | Status | Summary & Code Location |
|---|---|---|---|---|
| `P0-1` | **P0** | Shared UI (`MainActivity`) & Quality/Engine Contract | `CONFIRMED` | `MainActivity.renderResult()` (`MainActivity.kt:837,840-863`) always renders `qualityCategory`/`qualityScore` independently of `estimateStatus`; `SCGQuality`/`PPGQuality` return numeric scores even for `UNUSABLE` (with `analyzedDurationS=0.0`, `analyzedSampleCount=0`), and `GOOD` quality does not imply cardiac periodicity. |
| `P0-2` | **P0** | Shared Session / Ticker (`MainActivity`, `MeasurementSession`) | `CONFIRMED` | `MainActivity.startTicker()` (`MainActivity.kt:596-621`) re-processes the entire cumulative recording from `t=0` every 500 ms. Early transients or single bad intervals permanently prevent estimation for the whole session. |
| `P0-3` | **P0** | Shared Session Pause Clock (`MeasurementSession`, `MainActivity`) | `CONFIRMED` | `MeasurementSession.pause`/`resume` (`MeasurementSession.kt:168-206`, `MainActivity.kt:680,708`) record interruptions using raw `monotonicNowS()` rather than `sampleClockNow(nowMono)`. Can misalign pause bounds for Camera2 if timestamp source is not `REALTIME` (affects paused sessions only). |
| `P1-SCG-1` | **P1** | SCG Preprocessing (`SCGPreprocessing.kt`, `qc/motion.py`) | `CONFIRMED` | `motionProfile` (`SCGPreprocessing.kt:65-91`) uses raw magnitude `sqrt(x^2+y^2+z^2)` including `~9.8 m/s^2` gravity, setting `threshold = 3.0 * median(rms) ≈ 29 m/s^2`. Handling bursts up to `21.26 m/s^2` (`4.9 m/s^2` dynamic RMS) are never rejected. |
| `P1-SCG-2` | **P1** | SCG Preprocessing (`SCGPreprocessing.kt`) | `CONFIRMED` | `SCGPreprocessing.kt:493-498` passes raw `x, y, z` (including static gravity) into causal `applySos` without subtracting `runRaw[0]` (unlike `PPGPreprocessing.kt:411-412`), causing a causal startup impulse transient at segment start. |
| `P1-SCG-3` | **P1** | SCG Estimation (`SCGEstimation.kt`, `Peaks.kt`) | `CONFIRMED` | `principalComponent` (`SCGEstimation.kt:75-122`) and `detectPeaksAdaptive` (`Peaks.kt:163-194`) use global PCA and global `percentile(env, 95.0)` scaling (`height=0.30*p95`). Unrejected bursts/transients suppress cardiac peaks (`12` candidates in `51.888 s` on `a5278227` -> `NO_CONSISTENT_ESTIMATE`). |
| `P1-SCG-4` | **P1** | SCG Estimation (`SCGEstimation.kt`) | `CONFIRMED` | `SCGEstimation.kt:295-314` requires 100% of candidate intervals across the segment to lie within `[0.30, 1.50] s` and `CV <= 0.20` with zero outlier tolerance or windowed fallback. |
| `P1-PPG-1` | **P1** | PPG Sampling-Rate Contract (`CameraPpgAcquirer`, `MeasurementSession`, `PPG*`) | `CONFIRMED` | PPG retains hardcoded `NOMINAL_SAMPLING_RATE_HZ = 30.0` (`CameraPpgAcquirer.kt:296`), no `CONTROL_AE_TARGET_FPS_RANGE` (`CameraPpgAcquirer.kt:214-218`), and no timestamp-derived effective sampling-rate estimator (`PPGPreprocessing.kt:203-288`, `PPGQuality.kt:42-46`, `PPGEstimation.kt:103-107,184`). |
| `P1-PPG-2` | **P1** | PPG Estimation (`PPGEstimation.kt`) | `CONFIRMED` | `PPGEstimation.kt:47-81, 245-287` uses global `p95-p5` / `median` / `skewness`, fixed `refractoryS = 0.30 s` (vulnerable to diastolic/dicrotic peaks `> 0.30 s`), and zero-outlier-tolerance global interval checks (`tooShort == 0`, `tooLong == 0`, `CV <= 0.20`). |
| `P2-PPG-1` | **P2** | PPG Acquisition & Optical SNR (`CameraPpgAcquirer`, `PPGQuality`) | `HYPOTHESIS` | Unlocked AE/AWB (`CONTROL_MODE_AUTO`) and 8-bit Y luma mean (`CameraPpgAcquirer.kt:216,299-332`) may compress pulsatile AC amplitude; `PPGQuality` (`flatline_std=1e-9`, bandpass-shaped spectral flatness) can score non-pulsatile noise `FAIR`/`GOOD`. Needs real PPG hardware export to verify exact device failure mode. |
| `P2-SCG-1` | **P2** | SCG Physical Cardiac Signal Recovery | `HYPOTHESIS` | Physical resting chest SCG SNR and S1/S2 (`AO`–`AC`) separability on Android accelerometer hardware are `NOT YET VERIFIED` until tested on clean resting recordings with reference PPG/ECG. |
| `P3-1..3` | **P3** | Diagnostics & Test Coverage | `CONFIRMED` | Zero UI/lifecycle tests for `MainActivity`; zero Android JVM tests for `GOOD`-quality-but-`NO_CONSISTENT_ESTIMATE`, PPG variable FPS, gravity-offset motion, or real-estimation `DiagnosticExporter` payloads; camera FPS/AE/saturation metadata absent from exports. |

---

## 5. Sub-Reports in This Directory

1. [CARDION_PHASE_4D_0_INVESTIGATION.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/CARDION_PHASE_4D_0_INVESTIGATION.md) — Executive summary, repository state, prioritized findings, and final decision gate.
2. [investigation_summary.json](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/investigation_summary.json) — Machine-readable summary of findings, statuses, priorities, line references, and repair plan.
3. [scg_pipeline_trace.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/scg_pipeline_trace.md) — End-to-end SCG trace (Tasks 2).
4. [ppg_pipeline_trace.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/ppg_pipeline_trace.md) — End-to-end PPG trace (Task 3).
5. [shared_ui_and_session_trace.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/shared_ui_and_session_trace.md) — Shared session, lifecycle, export, and UI trace (Task 4).
6. [python_kotlin_comparison.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/python_kotlin_comparison.md) — Python/Kotlin parity and synthetic-vs-real fixture analysis (Task 5).
7. [test_coverage_gaps.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/test_coverage_gaps.md) — Existing tests and missing coverage matrix (Task 6).
8. [recommended_repairs.md](file:///C:/Vishranth/Projects/Cardion/phase4d0_dual_modality_investigation/recommended_repairs.md) — Smallest coherent repair plan, affected files, and required regression tests (Tasks 8–9).
