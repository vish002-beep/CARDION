# CARDION Phase 4C.2 - SCG Sampling-Rate Contract Implementation Report

**Status:** implementation, tests, parity fixtures, build, and lint completed.

## 1. Executive Summary

The SCG sampling-rate contract has been corrected across the Python research reference and the Android Kotlin implementation.

Before this milestone, Android hard-coded a declared nominal rate of 50 Hz and both engines used that value as the processing rate. The actual hardware recording was delivered at approximately 124.65 Hz, causing:

- filter-design rejection (`30 Hz >= 25 Hz` Nyquist at assumed 50 Hz),
- classification of all 6,468 intervals as irregular,
- no base segments or meaningful downstream processing.

Implemented changes:

- Deterministic timestamp-derived effective sampling-rate estimator in Python and Kotlin.
- Optional `effective_sampling_rate_hz` metadata field, validated and cross-checked against timestamp evidence.
- Declared/requested nominal rate retained as provenance; no silent 50 Hz fallback for processing.
- Effective interval used for gap and irregularity segmentation thresholds while preserving missing/pause/interruption semantics.
- Filter validation/design uses the validated effective rate; filter cutoff configuration remains unchanged (0.5–30 Hz, order 4).
- Rate-change instability is detected and explicitly rejected; high-dispersion cases remain explicitly reported and fail through segmentation/irregularity behavior.
- Quality, estimation, engine diagnostics, and diagnostic export propagate effective-rate information.
- Python/Kotlin parity verified with existing 100 Hz fixtures plus a new hardware-rate (~124.6 Hz, declared nominal 50 Hz) deterministic fixture.

The historical Phase 4B.2 hardware recording was replayed read-only through the updated Python engine: it now passes effective-rate validation (`124.59496 Hz` effective midhinge centre, status `valid`, stability `stable`), has `0` gap boundaries and `0` irregular boundaries, produces one continuous `51.888 s` segment, and reaches quality assessment (quality `good`, score `0.9949875`). Estimation then returns explicit `no_consistent_estimate` (12 candidates / 11 intervals outside configured bounds); no BPM was forced. This replay is historical regression evidence, not new hardware validation.

## 2. Exact Files Changed

### Python research reference (modified/created)

- **Created:** `python/cardion_research/scg/sampling_rate.py`
- **Modified:** `python/cardion_research/scg/__init__.py`
- **Modified:** `python/cardion_research/scg/inputs.py`
- **Modified:** `python/cardion_research/scg/preprocessing.py`
- **Modified:** `python/cardion_research/scg/quality.py`
- **Modified:** `python/cardion_research/scg/estimation.py`
- **Modified:** `python/cardion_research/scg/engine.py`
- **Created:** `python/tests/test_scg_sampling_rate.py`
- **Created:** `python/tests/test_scg_sampling_rate_integration.py`
- **Created:** `python/tests/test_scg_hardware_rate_fixture.py`
- **Created:** `python/tests/fixtures/scg_hw_rate_124_6.txt`

### Android Kotlin (modified/created)

- **Created:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGSamplingRate.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGInput.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGPreprocessing.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGQuality.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEstimation.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEngine.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/session/MeasurementSession.kt`
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/ui/MainActivity.kt` (passes active SCG config into `toScgInput`)
- **Modified:** `CARDION/app/src/main/kotlin/com/cardion/app/export/DiagnosticExporter.kt`
- **Created:** `CARDION/app/src/test/kotlin/com/cardion/app/core/scg/SCGSamplingRateTest.kt`
- **Modified:** `CARDION/app/src/test/kotlin/com/cardion/app/core/EngineParityTest.kt`
- **Modified:** `CARDION/app/src/test/kotlin/com/cardion/app/core/dsp/FiltersTest.kt`
- **Modified:** `CARDION/app/src/test/kotlin/com/cardion/app/session/MeasurementSessionTest.kt`
- **Modified:** `CARDION/app/src/test/kotlin/com/cardion/app/export/DiagnosticExporterTest.kt`
- **Created:** `CARDION/app/src/test/resources/fixtures/scg_hw_rate_124_6.txt`

### Unchanged by design

- `CARDION/app/src/main/kotlin/com/cardion/app/acquisition/sensor/SensorScgAcquirer.kt` — acquisition behavior and `SENSOR_DELAY_GAME` request unchanged; 50 Hz remains provenance/requested nominal only.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/dsp/Filters.kt` — filter algorithms and cutoff handling unchanged; Nyquist validation already receives the effective sampling rate.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/config/SCGConfig.kt` and `python/configs/phase2_scg.yaml` — cutoff, thresholds, defaults, and config digest unchanged (`01d10c46158bdbac141a96567d2adcb7f2a82859845592f2d2c0d96d14ad2189`).
- All PPG implementation, configuration, UI layout XML, and PPG tests untouched.
- Protected/research directories and prior Phase 4B.2 / Phase 4C.1 output directories untouched.

## 3. Sampling-Rate Estimator Design

Implemented identically in:

- Python: `python/cardion_research/scg/sampling_rate.py`
- Kotlin: `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGSamplingRate.kt`

### Algorithm

1. Validate timestamp array shape/finiteness.
   - Non-finite -> `invalid_timestamps`, reason `non_finite_timestamps`.
   - Fewer than 2 timestamps -> `insufficient_evidence` (`fewer_than_two_timestamps`).
   - Duplicate or negative intervals -> `invalid_timestamps`, reasons `duplicate_timestamps` / `non_monotonic_timestamps`; counts preserved.
   - (`SCGInput`/`MeasurementSession` still reject duplicate/non-monotonic timestamps at their existing borders; estimator is defensively safe if called directly.)

2. Build usable interval evidence in original timestamp order.
   - Exclude intervals with a missing-mask endpoint (`n_missing_adjacent_intervals`).
   - Exclude intervals related to explicit interruptions, including interruptions falling between adjacent samples (`n_interruption_related_intervals`).
   - Exclude non-positive/non-finite intervals defensively.
   - Preserve all excluded counts in diagnostics.

3. Robust effective interval.
   - Compute a robust interval centre using the **midhinge** `(25th percentile + 75th percentile) / 2`, not the raw mean. Rationale: symmetric robust centre; resistant to gaps/outliers; handles symmetric alternating interval distributions where an odd-count median could lock onto one mode.
   - Use configured gap formula to exclude genuine discontinuities from the estimate:
     `gap_threshold = max(gap_rel_factor * center, gap_abs_floor_s)`.
   - Recompute the robust centre up to two deterministic passes on intervals below the gap threshold; require `>= 3` usable/non-gap intervals (`MIN_RATE_EVIDENCE_INTERVALS = 3`).
   - `effective_sampling_interval_s = robust centre of non-gap intervals`; `effective_sampling_rate_hz = 1 / interval`.
   - Statistics reported: mean/min/max/std interval, MAD, robust CV = MAD / effective interval, gap count, irregular count, total/usable/estimation interval counts.

4. Variability and rate stability.
   - `high_dispersion` when `robust_cv > max_interval_deviation_ratio` (0.25, reusing the configured per-interval tolerance).
   - Split non-gap intervals in timestamp order into complete blocks of `MIN_STABILITY_BLOCK_INTERVALS = 16`; compute robust centre per block.
   - `rate_change_ratio = (max(block centre) - min(block centre)) / min(block centre)`.
   - `rate_change_detected` when `rate_change_ratio > RATE_CHANGE_RELATIVE_THRESHOLD = 0.20`.
     - Rationale documented in code: a sustained 20% block-centre shift is a material rate change and is deliberately below the configured 25% per-interval tolerance so a persistent shift cannot be hidden by that tolerance.
   - Stability statuses:
     - `stable`
     - `high_dispersion` (interval variability exceeds tolerance but no sustained rate change)
     - `rate_change`
   - Overall statuses:
     - `valid` when evidence sufficient and `stable`
     - `unstable` when high_dispersion or rate_change
     - `insufficient_evidence` when too few usable/non-gap intervals
     - `invalid_timestamps` for invalid sequences.

5. Global vs segment behavior.
   - For homogeneous recordings (including the real hardware evidence), one validated effective rate applies to the whole recording. The stability estimator verifies block centres do not significantly shift.
   - A sustained significant rate change is explicitly rejected before filter design/segmentation (`IRREGULAR_SAMPLING` with `sampling_rate: significant sampling-rate change detected`), rather than silently applying one global rate.
   - High-dispersion recordings still proceed to effective-interval segmentation; ordinary intervals are classified with the configured relative tolerance and severe jitter rejects through existing `IRREGULAR_SAMPLING`/too-short behavior. No cross-gap/cross-pause processing occurs.

6. Evidence on supplied hardware recording (read-only replay of Phase 4B.2 archive):
   - Effective rate: `124.59496489492003 Hz` (midhinge of ~8.026 ms intervals).
   - Status: `valid`; stability: `stable`; validation reason: `none`.
   - Gap boundaries: `0`; irregular boundaries: `0`.
   - One continuous segment: samples `0..6469`, duration `51.88816467707511 s`.
   - Preprocessing failure: `none`.
   - Quality reached: `good`, score `0.9949875107463976`, 1 usable segment.
   - Estimation reached and returned `no_consistent_estimate` (12 candidates / 11 intervals failing configured bounds); no BPM forced.

## 4. Metadata Propagation

### Contract changes

- `SCGMetadata` (Python and Kotlin) now has optional `effective_sampling_rate_hz` / `effectiveSamplingRateHz`, default `None`/`null`.
- `nominal_sampling_rate_hz` remains the declared/requested rate provenance (Android declares 50.0 from `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ`; never used as processing rate).
- Optional effective metadata validation:
  - must be finite and positive if supplied; invalid values raise `SCGInputError`/`SCGInputError` code `invalid_metadata`.
  - During preprocessing, provided metadata effective rate is cross-checked against the timestamp-derived rate; relative difference `> 1%` (`SCG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE`) returns `INVALID_INPUT` with `effective_sampling_rate_mismatch` detail.
  - If omitted (existing callers/fixtures), preprocessing derives the effective rate from timestamps; no 50 Hz fallback exists.

### Android propagation path

```text
SensorScgAcquirer (recorded SensorEvent timestamps; requested hint kept as provenance)
  -> MeasurementSession (timestamp-preserving sample accumulation)
  -> SessionSnapshot.toScgInput(config) computes effective estimate via SCG estimator
       and sets SCGMetadata.effectiveSamplingRateHz only when estimate.status == valid
  -> SCGInput / SCGMetadata
  -> preprocessScg computes/validates timestamp-derived effective rate (authoritative)
       uses effective interval for gaps/irregularity, filter design, motion windows,
       segment measurements and diagnostics
  -> SCGQuality reads effective_sampling_rate_hz from preprocessing diagnostics
       (required when segments exist; no 50 Hz fallback)
  -> SCGEstimation reads effective_sampling_rate_hz from preprocessing diagnostics
       (required when usable segments exist; no 50 Hz fallback)
  -> SCGEngine propagates input/effective diagnostics
  -> DiagnosticExporter exposes requested/nominal, effective, interval, validation,
       stability, reason, and full estimator diagnostics
```

If an unstable rate is measured, `SessionSnapshot.toScgInput` leaves effective metadata null; preprocessing independently measures and reports/rejects explicitly.

## 5. Segmentation Changes

Implemented in Python `preprocess_scg` and Kotlin `preprocessScg`.

- `nominalDt` is replaced for boundary processing by validated effective interval `effective_dt`.
- Gap threshold preserves configured semantics:
  `gap_threshold = max(config.timing.gap_rel_factor * effective_dt, config.timing.gap_abs_floor_s)`.
- Irregular boundary tolerance:
  `abs(dt - effective_dt) > config.timing.max_interval_deviation_ratio * effective_dt` for non-gap intervals.
- Missing-sample and explicit interruption boundaries/behavior preserved.
- Duplicate/non-monotonic/non-finite timestamp rejection preserved at input/session boundaries.
- No interpolation, resampling, timestamp rewriting, or sample fabrication.
- Failure ordering preserves existing explicit outcomes:
  - empty input -> `insufficient_data`
  - all missing -> `missing_samples`
  - all samples interrupted -> `gap_or_interruption`
  - single valid sample -> existing `too_short` skipped segment, `insufficient_data`
  - invalid timestamp evidence -> `invalid_input`
  - insufficient usable interval evidence -> `insufficient_data`
  - metadata effective mismatch -> `invalid_input`
  - sustained rate change -> `irregular_sampling` with explicit detail
  - filter Nyquist incompatibility -> `unsupported_configuration` with `filter_design:` detail.

## 6. Filter Validation Changes

- `preprocessScg` now calls `designBandpassSos(effective_fs, band_low, band_high, order)` using the validated timestamp-derived effective rate.
- Existing `validateBand` enforces `band_high_hz < effective_fs / 2`.
- Confirmed behavior:
  - Stable 50 Hz timestamps with default 30 Hz cutoff still fail with `unsupported_configuration` (`filter_design: high cutoff 30.0 Hz is at or above Nyquist 25.0 Hz for fs=50.0 Hz` in Kotlin; Python equivalent).
  - Stable ~124.65 Hz timestamps with nominal metadata 50 Hz pass Nyquist and design/apply the configured 0.5–30 Hz, order-4 filter.
  - Missing/invalid/unstable rate evidence is rejected or handled explicitly; no code silently substitutes 50 Hz or changes cutoffs.
- Filter cutoff, order, algorithm, and config digest unchanged.

## 7. Python Implementation Details

- `sampling_rate.py`:
  - `SamplingRateEstimate` dataclass with `to_dict()` diagnostics.
  - `estimate_scg_sampling_rate(timestamps_s, missing_mask=None, interruptions=(), *, gap_rel_factor=3.0, gap_abs_floor_s=0.05, max_interval_deviation_ratio=0.25)`.
  - Handles finite/monotonic validation, missing/interruption exclusion, robust midhinge effective interval, two-pass gap exclusion, MAD/robust CV, block-centre rate change detection, statuses/reasons/counters.
- `inputs.py`: optional `effective_sampling_rate_hz` field and validation; nominal documented as requested/declared provenance.
- `preprocessing.py`: estimator call; effective-rate diagnostics; preserved failure ordering; effective boundaries/filter/motion/run measurement; metadata cross-check; rate-change rejection; high-dispersion continues to segmentation.
- `quality.py`: reads effective rate; early no-segment unrated path does not require rate; when segments exist requires finite positive effective rate (no nominal fallback); spectral flatness uses effective rate; adds effective rate diagnostics/metrics.
- `estimation.py`: reads effective rate; early no-usable-segment unavailable path does not require rate; when usable segments exist requires effective rate; adaptive detector uses effective rate; adds effective diagnostics.
- `engine.py`: input diagnostics include declared `nominal_sampling_rate_hz` and optional `effective_sampling_rate_hz`.
- `__init__.py`: exports estimator/status constants.

## 8. Kotlin Implementation Details

- `SCGSamplingRate.kt` mirrors Python algorithm/field names/constants exactly (`status`, `stability_status`, `validation_reason`, counts, robust stats, estimator map).
- `SCGInput.kt`: optional `effectiveSamplingRateHz` with finite-positive-or-null validation; clarified nominal provenance.
- `SCGPreprocessing.kt`: effective estimator integration, effective boundaries/filter/motion/run measurements, metadata cross-check, explicit rate status/reasons, preserved existing failure semantics.
- `SCGQuality.kt` / `SCGEstimation.kt`: read `effective_sampling_rate_hz`; no fallback to nominal/50 Hz when segments exist; early unavailable paths still return explicit existing reasons; diagnostics include effective rate.
- `SCGEngine.kt`: input diagnostics include effective metadata value alongside nominal.
- `MeasurementSession.kt`: `toScgInput(config = SCGConfig.default())` measures effective rate for SCG snapshots and sets metadata effective field when estimator status is `valid`; `toPpgInput()` unchanged.
- `MainActivity.kt`: passes active `scgConfig` into `toScgInput(scgConfig)`.
- `DiagnosticExporter.kt`: adds requested/nominal, effective rate/interval, validation status, stability status, validation reason, and estimator map under `sampling_configuration` and boundary section while preserving existing fields and diagnostics.

## 9. Python/Kotlin Parity Evidence

- Algorithm/constants mirrored:
  - minimum rate intervals 3
  - stability block intervals 16
  - rate-change relative threshold 0.20
  - metadata effective relative tolerance 0.01
  - max dispersion ratio uses existing configured 0.25
  - robust midhinge centre, MAD robust CV, gap exclusion formula, interruption/missing interval exclusion.
- Existing Python-generated fixtures at 100 Hz continue to match Kotlin `EngineParityTest` (clean, gap, flatline, inverted/stale/offline cases).
- New matching deterministic fixture:
  - `CARDION/app/src/test/resources/fixtures/scg_hw_rate_124_6.txt`
  - `python/tests/fixtures/scg_hw_rate_124_6.txt`
  - Generated from Phase 2 Python engine on synthetic pulse axes at 124.652703 Hz with declared metadata nominal 50 Hz.
  - Expected: `estimate_status=experimental_estimate`, BPM `71.91502117605452`, quality `good` `0.9999999999998671`, measurement timestamp `15.547195909735864`, analyzed duration `16.03655553331372`, sample count `2000`, config digest `01d10c46158bdbac141a96567d2adcb7f2a82859845592f2d2c0d96d14ad2189`, one segment, no failure, effective rate `124.65270337182903 Hz`, validation `valid`, stability `stable`.
  - Python `test_scg_hardware_rate_fixture.py` and Kotlin `EngineParityTest.scgHardwareRate124Point6FixtureMatchesPythonEngineResult` both pass and assert parity fields.
- Historical physical recording replay (Python, read-only): effective rate `124.59496489492003 Hz`, `valid`/`stable`, `0` gap and `0` irregular boundaries, one segment `0..6469` duration `51.88816467707511 s`, `failure_reason=None`, quality `good` `0.9949875107463976`, estimation reaches candidate stage and reports explicit `no_consistent_estimate` without forced BPM.

## 10. Tests Executed and Exact Results

### Python

Focused SCG tests (new + existing SCG/config/input/preprocessing/quality/estimation/engine):
```text
.venv\Scripts\python.exe -B -m pytest python\tests\test_scg_sampling_rate.py python\tests\test_scg_sampling_rate_integration.py python\tests\test_scg_hardware_rate_fixture.py python\tests\test_scg_preprocessing.py python\tests\test_scg_quality.py python\tests\test_scg_estimation.py python\tests\test_scg_engine.py python\tests\test_scg_input.py python\tests\test_scg_config.py -o addopts='' -q
```
Result: **147 passed in 13.35s**.

Full Python regression suite:
```text
.venv\Scripts\python.exe -B -m pytest python\tests -o addopts='' -q
```
Result: **528 passed in 72.75s**.

Import/determinism check:
```text
imports_ok True True
deterministic True valid 124.65
```
(`SCGEngine` and `estimate_scg_sampling_rate` import successfully; repeated estimates identical.)

### Android Kotlin JVM tests

Command:
```text
gradle :app:testDebugUnitTest
```
Result: **85 tests, 0 failures, 0 errors**

| Suite | Tests | Result |
|---|---:|---|
| ConfigJsonTest | 1 | Passed |
| PPGConfigTest | 9 | Passed |
| SCGConfigTest | 9 | Passed |
| EngineContractsTest | 10 | Passed |
| FiltersTest | 5 | Passed |
| EngineParityTest | 12 | Passed |
| SCGSamplingRateTest | 23 | Passed |
| DiagnosticExporterTest | 10 | Passed |
| MeasurementSessionTest | 6 | Passed |

New Kotlin coverage includes stable 50/125 Hz, jitter, outlier gaps, missing samples, interruptions, invalid timestamps, insufficient evidence, high dispersion, rate change, paused boundaries, effective-rate filter/segmentation integration, 50 Hz Nyquist rejection, metadata mismatch, session propagation, exporter fields, and hardware-rate fixture parity.

## 11. Build and Lint Results

Executed:
```text
gradle :app:testDebugUnitTest :app:assembleDebug :app:lintDebug
```
Results:
- `:app:testDebugUnitTest` — **PASSED** (85 tests, 0 failures/errors)
- `:app:assembleDebug` — **PASSED**
- `:app:lintDebug` — **PASSED**, 0 lint errors (existing non-blocking warnings remain; no new errors)
- Debug APK: `CARDION/app/build/outputs/apk/debug/app-debug.apk` (7,246,529 bytes)
- Kotlin compile warnings are pre-existing deprecations in CameraPpgAcquirer/View code; no new compile errors.

## 12. Existing Behavior Preserved

- SCG config cutoffs/order/default thresholds/config digest unchanged.
- PPG implementation, configs, inputs, tests, and UI untouched (PPG tests included in full suite passed).
- SCG quality, motion handling, clipping/flatline checks, PCA, envelope extraction, peak detection, interval consistency, staleness, unavailable reason reporting, causal_live vs offline_zero_phase separation preserved.
- Existing Python SCG tests all pass without deletion/weakening.
- Existing Kotlin tests all pass; only added assertions/cases/fields where appropriate.
- Recorded timestamps remain unmodified; no interpolation/resampling/fabrication.
- Diagnostic export retains existing fields and adds effective-rate fields.

## 13. Findings Classification

### CONFIRMED

- Declared Android SCG nominal was hard-coded 50 Hz and was used as processing rate before this change.
- Hardware recording had actual ~124.65 Hz timestamps, all 6,468 intervals rejected by old 50 Hz tolerance, and filter rejected by 30 Hz >= 25 Hz Nyquist.
- Python and Kotlin had equivalent failure path before; filter config/digest was identical.

### IMPLEMENTED

- Deterministic robust effective-rate estimator in Python/Kotlin.
- Optional effective metadata field and validation/cross-check.
- Effective-rate segmentation with preserved missing/pause/gap/irregular semantics.
- Effective-rate Nyquist/filter validation; 50 Hz+30 Hz still rejects; ~124.6 Hz+30 Hz passes.
- Effective-rate propagation through session input conversion, preprocessing, quality, estimation, engine diagnostics, and exporter.
- Explicit rate-change/high-dispersion/insufficient/invalid statuses and reasons.
- Matching Python/Kotlin hardware-rate fixture and tests.

### TESTED

- 147 focused Python SCG tests passed.
- 528 total Python tests passed.
- 85 Android JVM tests passed.
- `assembleDebug` passed; `lintDebug` passed with 0 errors.
- Historical Phase 4B.2 archive replay in Python reached valid effective rate/segmentation/quality without forcing BPM.

### NOT YET VERIFIED

- No new physical-device SCG recording was collected after this implementation; hardware validation remains pending.
- No Android runtime UI/SAF export test was performed in this environment.
- Physiological validity/cardiac accuracy remains unestablished and is not claimed.
- Other devices/OEM effective-rate distributions remain uncharacterized.

### KNOWN LIMITATIONS

- Minimal contract rejects significant sustained rate changes explicitly rather than processing multiple rate segments independently; per-segment SOS design is deferred.
- Effective-rate stability blocks ignore a tail shorter than 16 non-gap intervals; very short recordings rely on dispersion/evidence checks and existing minimum-duration rejection.
- High-dispersion recordings still go through timestamp classification to produce existing explicit irregular-sampling outcomes rather than a separate early rejection path.
- Pause/resume interruption timestamp-domain alignment nuance in `MeasurementSession` remains a separate pre-existing concern for future review; it did not affect the analyzed recording (pause after last sample).
- Sensor metadata (`Sensor` vendor/range/minDelay) not added; only timestamp-derived effective rate is exposed.
- Recorded signal might still be dominated by movement/noise; successful sampling-rate/filter/segmentation does not validate physiological signal.

## 14. Hardware Validation Instructions (Next Recording)

1. Install the newly assembled debug APK on a physical device.
2. Start a Chest SCG session and record at least 30–60 seconds (stable chest contact, no forced assumptions about 50 Hz).
3. Stop the session and use **Export local session bundle (.zip)** to save a local bundle.
4. Inspect exported `diagnostic_report.json`:
   - `session.nominal_sampling_rate_hz` / `sampling_configuration.requested_sampling_rate_hz` (declared request provenance; expected 50 for current Android hint).
   - `sampling_configuration.effective_sampling_rate_hz` / `sampling_irregularity.boundary_statistics_from_preprocessing.effective_sampling_rate_hz` (actual measured effective rate).
   - `sampling_rate_validation_status`, `sampling_rate_stability_status`, `sampling_rate_validation_reason`, and `sampling_rate_estimator`.
   - `preprocessing.failure_reason`/`failure_detail` and `n_gap_boundaries`/`n_irregular_interval_boundaries`.
   - `preprocessing.segments` count and `n_processed_samples`.
   - `quality` stage fields and valid usable segments.
   - `estimation` stage candidate/interval diagnostics and final status/reason.
5. Verify:
   - filter no longer returns `unsupported_configuration` solely due to the old 50 Hz assumption when effective rate supports 30 Hz (needs effective rate > 60 Hz; at ~125 Hz Nyquist ~62.5 Hz);
   - preprocessing reaches quality assessment and produces valid base segments;
   - no fabricated samples/interpolation; timestamps preserved;
   - if no experimental estimate exists, treat explicit reason as valid outcome — do not force HR or weaken thresholds.
6. Record multiple stationary trials (documented phone orientation/chest position) to characterize effective-rate variability across sessions/devices. Do not treat a replay of the old Phase 4B.2 archive as new hardware validation.

## 15. Repository Integrity Before and After

### Before implementation

Root repository `C:\Vishranth\Projects\Cardion`:

```text
?? CARDION/
?? phase4b2_scg_analysis_a5278227/
?? phase4c1_sampling_rate_investigation/
```

Nested Android repository `CARDION/`:

```text
 M README.md
?? .gitignore
?? app/
?? build.gradle.kts
?? gradle.properties
?? gradle/
?? gradlew
?? gradlew.bat
?? settings.gradle.kts
```

### After implementation

Root repository:

```text
 M python/cardion_research/scg/__init__.py
 M python/cardion_research/scg/engine.py
 M python/cardion_research/scg/estimation.py
 M python/cardion_research/scg/inputs.py
 M python/cardion_research/scg/preprocessing.py
 M python/cardion_research/scg/quality.py
?? CARDION/
?? phase4b2_scg_analysis_a5278227/
?? phase4c1_sampling_rate_investigation/
?? python/cardion_research/scg/sampling_rate.py
?? python/tests/fixtures/
?? python/tests/test_scg_hardware_rate_fixture.py
?? python/tests/test_scg_sampling_rate.py
?? python/tests/test_scg_sampling_rate_integration.py
?? phase4c2_sampling_rate_implementation/
```

Nested Android repository status remains pre-existing uncommitted state (with modified/untracked implementation files inside `app/`; no staging/commit):

```text
 M README.md
?? .gitignore
?? app/
?? build.gradle.kts
?? gradle.properties
?? gradle/
?? gradlew
?? gradlew.bat
?? settings.gradle.kts
```

- No Git staging, commits, pushes, branches, or history changes.
- `research/`, `artifacts/`, `artifacts_pre_remediation/` untouched.
- Phase 4B.2 and Phase 4C.1 output directories untouched.
- No PPG files/configs/tests modified.
- No ML introduced.
- No clinical/physiological validity claims made.
- Phase 4D was not started.

**Awaiting explicit user approval before any next milestone.**
