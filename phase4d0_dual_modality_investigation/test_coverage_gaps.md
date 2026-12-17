# Test & Diagnostic Coverage Audit (Task 6)

**Scope:** Existing coverage across Python (`python/tests/`, 528 baseline tests) and Android Kotlin (`CARDION/app/src/test/`, 85 baseline unit tests) vs the required failure-mode scenarios.

---

## 1. Existing Coverage Inventory (`TESTED`)

- **Android JVM (`CARDION/app/src/test/` — 85 tests in existing XML artifacts):**
  - `ConfigJsonTest` (1), `PPGConfigTest` (9), `SCGConfigTest` (9), `EngineContractsTest` (10), `FiltersTest` (5), `EngineParityTest` (12), `SCGSamplingRateTest` (23), `DiagnosticExporterTest` (10), `MeasurementSessionTest` (6).
- **Python (`python/tests/` — 528 tests reported in baseline):**
  - Covers input validation, config validation, SCG sampling-rate estimation/integration, preprocessing segmentation, quality scoring/gates, estimation consistency/staleness on synthetic waveforms, and `scg_hw_rate_124_6` fixture.

---

## 2. Coverage Matrix for Required Investigation Scenarios

| Required Scenario | Python Coverage | Android JVM / Instrumentation Coverage | Gap Assessment |
|---|---|---|---|
| **Good signal quality with no valid BPM** | **Partial (`TESTED` synthetically):** `test_scg_estimation.py:216` (`GOOD` + `NO_CONSISTENT_ESTIMATE`), `test_ppg_estimation.py:418`. | **MISSING (`0` tests):** `EngineParityTest` only tests clean BPM or `FLATLINE` / `ESTIMATE_STALE` (`UNUSABLE`/`UNRATED` or stale), never `GOOD` quality + `NO_CONSISTENT_ESTIMATE`. | Critical gap in Android test suite. |
| **Candidate peaks rejected by interval constraints** | **Partial (`TESTED` synthetically):** `test_scg_estimation.py:216,241`; `test_ppg_estimation.py:418,446`. | **MISSING (`0` tests)** in `CARDION/app/src/test/`. | Android estimation interval-rejection paths untested directly. |
| **Insufficient candidate count (`< min_interval_count`)** | **TESTED:** `test_scg_estimation.py:194`, `test_ppg_estimation.py:399`. | **MISSING (`0` tests)** in Android tests. | Missing Android coverage. |
| **Unstable acquisition (rate change / jitter)** | **TESTED for SCG** (`test_scg_sampling_rate.py:134,144`, `test_scg_sampling_rate_integration.py:167,183`). **MISSING for PPG** (only simple uniform/jittered tests at 50 Hz). | **TESTED for SCG** (`SCGSamplingRateTest.kt:214,225`). **MISSING for PPG**. | PPG rate instability / FPS shift completely untested. |
| **Missing or invalid timestamps** | **TESTED:** `test_scg_input.py`, `test_ppg_input.py`, `test_scg_sampling_rate.py:116`. | **TESTED:** `MeasurementSessionTest.kt:14`, `SCGSamplingRateTest.kt:186`. | Well covered for inputs/session; missing `MeasurementSession` offset-clock pause test (`P0-3`). |
| **PPG frame-rate variability (15/20/24/60 fps or AE drift)** | **MISSING (`0` tests):** All PPG tests assume `nominal_fs = 50.0` with at most `0.15` within-tolerance jitter (`test_ppg_preprocessing.py:215`). | **MISSING (`0` tests):** `EngineParityTest.kt:94` hardcodes `50.0 Hz`, never exercising `CameraPpgAcquirer`'s `30.0 Hz` contract or variable FPS. | **Critical PPG blind spot.** |
| **Flatline or low-amplitude optical signals** | **Partial:** Pure constant `1.0` flatline tested (`test_ppg_preprocessing.py:427`). Low-amplitude 8-bit quantized / non-pulsatile noise scoring `GOOD` quality is **MISSING**. | **Partial:** `ppg_flatline` parity fixture only (`EngineParityTest.kt:215`). Low-amplitude / zero-pulsatility optical signals **MISSING**. | Need tests showing `1e-9` flatline threshold vs realistic camera noise. |
| **Motion-contaminated signals (especially with gravity ~9.8 m/s²)** | **Partial:** `test_scg_preprocessing.py:521` uses **zero-gravity** synthetic axes, so `motionProfile` passes synthetically. **MISSING** test with gravity (`~9.8 m/s^2`) + `4–5 m/s^2` handling bursts! | **MISSING (`0` tests)** for SCG motion rejection or gravity-bearing bursts (`P1-SCG-1`), and **MISSING** for PPG artifact rejection. | **Critical SCG blind spot** explaining why `a5278227` passed motion check! |
| **Estimation result propagation (Engine -> Session -> UI -> History -> Export)** | N/A (Python has no UI/Session). | **Partial:** `DiagnosticExporterTest` tests empty/mocked maps (`DiagnosticExporterTest.kt:273`), never a real `SCGEngine`/`PPGEngine` `NO_CONSISTENT_ESTIMATE` result. `MeasurementSession` -> `SCGEngine` end-to-end is **MISSING** for PPG and for `NO_CONSISTENT_ESTIMATE`. | Need end-to-end integration test from `MeasurementSession` through `Engine` to `DiagnosticExporter`. |
| **UI unavailable-state & independent quality reporting** | N/A | **MISSING (`0` tests):** No unit, Robolectric, or instrumented tests exist for `MainActivity`, `renderResult`, `renderQuality`, `startTicker`, `CameraPpgAcquirer`, or `SensorScgAcquirer`. | **Zero UI/lifecycle test coverage.** |
