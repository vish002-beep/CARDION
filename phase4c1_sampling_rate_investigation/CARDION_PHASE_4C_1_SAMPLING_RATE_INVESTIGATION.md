# CARDION Phase 4C.1 - SCG Sampling-Rate Contract Investigation

**Read-only investigation and implementation proposal. No code, configuration, tests, or protected files were modified.**

- Repository root: `C:\Vishranth\Projects\Cardion`
- Android repository: `C:\Vishranth\Projects\Cardion\CARDION`
- Prior hardware evidence: `cardion_scg_a5278227_diagnostics.zip`
- Archive SHA-256: `ba10d3e2496d13c6c6bab66d50efa386d77d08a63f581e38ff782c112cc42776`
- Phase 4B.2 analysis outputs (not modified): `C:\Vishranth\Projects\Cardion\phase4b2_scg_analysis_a5278227`

## 1. Executive Summary

The existing Android SCG pipeline has a single underlying contract defect with two visible consequences:

1. The Android acquisition/session layer declares a hard-coded nominal sampling rate of **50.0 Hz** based on the request hint `SensorManager.SENSOR_DELAY_GAME`.
2. The actual physical device delivered timestamps at **124.6527 Hz** mean rate (median instantaneous rate **124.5950 Hz**, median interval **8.026 ms**), with no missing, duplicate, or non-monotonic samples.
3. The SCG engine treats the declared 50 Hz metadata value as if it were the effective processing rate:
   - Filter design uses 50 Hz; Nyquist is 25 Hz, so the configured 30 Hz high cutoff is invalid and returns `unsupported_configuration`.
   - Timestamp segmentation compares ~8 ms physical intervals against a 20 ms nominal interval with ±25% tolerance; all 6,468 intervals are flagged irregular.
4. On this recording, filter design fails **before** base segmentation is executed, so `n_base_segments = 0` is an initial placeholder. If filter design were repaired without correcting the sampling-rate contract, segmentation would still fail with `irregular_sampling`.

The root cause is **not** a Kotlin/Python algorithmic mismatch: both implementations share the same configuration and both read the caller-supplied `nominal_sampling_rate_hz` as the processing rate. The defect is that the Android acquisition layer supplies a requested sensor-delay hint as if it were a validated effective sampling rate, and neither platform estimates or validates the effective rate from recorded timestamps before using it for segmentation, filter design, quality, and estimation.

The recommended minimal design is to treat recorded timestamps as the source of truth for **effective sampling rate**, keep the declared/requested nominal rate as provenance only, add a deterministic timestamp-derived sampling-rate estimator shared in behavior by Python and Kotlin, propagate a validated effective rate through `SCGMetadata` and preprocessing diagnostics, and use that rate for per-segment segmentation and Nyquist/filter validation. SCG/PPG architecture remains untouched; no filter cutoff, threshold, algorithm, or acquisition behavior change is recommended here.

## 2. Exact Files Inspected

### Android implementation

- `CARDION/app/src/main/kotlin/com/cardion/app/acquisition/sensor/SensorScgAcquirer.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/acquisition/camera/CameraPpgAcquirer.kt` (checked only to confirm independent PPG path)
- `CARDION/app/src/main/kotlin/com/cardion/app/ui/MainActivity.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/session/MeasurementSession.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/session/HistoryStore.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGInput.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEngine.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGPreprocessing.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGQuality.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEstimation.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/dsp/Filters.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/dsp/MathSupport.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/dsp/Peaks.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/config/SCGConfig.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/core/config/PPGConfig.kt` (checked for separation)
- `CARDION/app/src/main/kotlin/com/cardion/app/core/contracts/EngineContracts.kt`
- `CARDION/app/src/main/kotlin/com/cardion/app/export/DiagnosticExporter.kt`
- `CARDION/app/src/main/res/layout/screen_measure.xml` (checked for existing UI/export context)
- `CARDION/app/src/main/res/values/strings.xml` (checked for existing UI/export context)

### Android tests and fixtures

- `CARDION/app/src/test/kotlin/com/cardion/app/core/EngineParityTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/core/config/SCGConfigTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/core/config/PPGConfigTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/core/contracts/EngineContractsTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/core/dsp/FiltersTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/session/MeasurementSessionTest.kt`
- `CARDION/app/src/test/kotlin/com/cardion/app/export/DiagnosticExporterTest.kt`
- Synthetic fixture resources under `CARDION/app/src/test/resources/fixtures/`

### Python research reference

- `python/configs/phase2_scg.yaml`
- `python/cardion_research/scg/inputs.py`
- `python/cardion_research/scg/preprocessing.py`
- `python/cardion_research/scg/quality.py`
- `python/cardion_research/scg/estimation.py`
- `python/cardion_research/scg/engine.py`
- `python/cardion_research/scg/config.py`
- `python/cardion_research/dsp/filters.py`
- `python/tests/test_scg_config.py`
- `python/tests/test_scg_input.py`
- `python/tests/test_scg_preprocessing.py`
- `python/tests/test_scg_quality.py`
- `python/tests/test_scg_estimation.py`
- `python/tests/test_scg_engine.py`

### Hardware evidence and prior analysis (read-only context)

- `C:\Users\varni\Downloads\cardion_scg_a5278227_diagnostics.zip`
- `phase4b2_scg_analysis_a5278227/CARDION_PHASE_4B_2_RAW_SCG_ANALYSIS.md`
- `phase4b2_scg_analysis_a5278227/analysis_summary.json`

## 3. Existing Sampling-Rate Data Flow

Verified against the current repository (not just historical notes):

```text
SensorScgAcquirer
  NOMINAL_SAMPLING_RATE_HZ = 50.0
  registerListener(..., SensorManager.SENSOR_DELAY_GAME, Handler(mainLooper))
  onSensorChanged: timestampS = event.timestamp * 1e-9
        |
        v
MainActivity.startMeasurement()
  Modality.SCG -> SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ
  MeasurementSession(nominalSamplingRateHz = 50.0)
        |
        v
MeasurementSession
  stores nominalSamplingRateHz
  preserves recorded sensor timestamps
        |
        v
SessionSnapshot.toScgInput()
  SCGMetadata(
      nominalSamplingRateHz = snapshot.nominalSamplingRateHz,   // 50.0
      accelerationUnits = "m/s^2",
      sensorName = "android.accelerometer",
      platform = "android",
      sessionId = ...
  )
        |
        v
SCGEngine.process(data, nowS)
  inputDiagnostics uses metadata.nominalSamplingRateHz
        |
        v
preprocessScg(data, config)
  nominalFs = data.metadata.nominalSamplingRateHz              // 50.0
  nominalDt = 1.0 / nominalFs                                  // 0.02 s
  gapThreshold = max(3.0 * nominalDt, 0.05)                    // 0.06 s
  irregularBoundary = !gap &&
      abs(dt - nominalDt) > 0.25 * nominalDt                   // 5 ms tolerance
  designBandpassSos(nominalFs, 0.5, 30.0, 4)                   // FAILS: 30 >= 25
        |
        +--> on FilterDesignError:
             return UnavailableReason.UNSUPPORTED_CONFIGURATION
                    before baseSegments()
        |
        v
assessScgQuality(preprocessed, config)
  reads preprocessed.diagnostics["nominal_sampling_rate_hz"]    // 50.0
  if no segments: returns UNRATED with failure reason
        |
        v
estimateScg(preprocessed, quality, config, nowS)
  reads preprocessed.diagnostics["nominal_sampling_rate_hz"]    // 50.0
  computes refractory/distance in samples using nominalFs
  if no usable quality segments: returns unavailable
        |
        v
DiagnosticExporter
  exports snapshot.nominal_sampling_rate_hz (50.0)
  exports timestamp interval statistics (independently measured ~124.65 Hz)
  exports full engine diagnostics including preprocessing failure
```

### Exact code evidence

- `SensorScgAcquirer.kt`:
  - `getDefaultSensor(Sensor.TYPE_ACCELEROMETER)`
  - `SensorManager.SENSOR_DELAY_GAME`
  - `Handler(Looper.getMainLooper())`
  - `event.timestamp * 1e-9`
  - `const val NOMINAL_SAMPLING_RATE_HZ: Double = 50.0`
- `MainActivity.kt`:
  - `Modality.SCG -> SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ`
  - `MeasurementSession(nominalSamplingRateHz = nominalRate, ...)`
  - `SCGEngine(scgConfig).process(snap.toScgInput(), nowS)`
- `MeasurementSession.kt`:
  - `SessionSnapshot.nominalSamplingRateHz` is copied from `MeasurementSession.nominalSamplingRateHz`.
  - `SessionSnapshot.toScgInput()` passes it directly to `SCGMetadata.nominalSamplingRateHz`.
  - Pause interruptions are recorded via `nowMono` values in `pause`/`resume`/`stop`; see risks section for timestamp-base nuance.
- `SCGPreprocessing.kt`:
  - `val nominalFs = data.metadata.nominalSamplingRateHz`
  - `val nominalDt = 1.0 / nominalFs`
  - `gapThreshold` and `irregularBoundary` use `nominalDt`.
  - `designBandpassSos(nominalFs, ...)` is called **before** `baseSegments(...)`.
  - motion window, median sampling rate, and max interval deviation ratios use `nominalFs`/`nominalDt`.
- `Filters.kt`:
  - `validateBand` computes `nyquist = fsHz / 2.0` and rejects `highHz >= nyquist`.
- `SCGQuality.kt`:
  - reads `diagnosticsIn["nominal_sampling_rate_hz"]` as `nominalFs`.
  - uses it for spectral flatness frequency ranges.
- `SCGEstimation.kt`:
  - reads `preprocessed.diagnostics["nominal_sampling_rate_hz"]` as `nominalFs`.
  - uses it for detection sampling distance/refractory scaling.
- `SCGEngine.kt`:
  - input diagnostics expose `nominal_sampling_rate_hz` from metadata.
- `DiagnosticExporter.kt`:
  - exports `session.nominal_sampling_rate_hz` and snapshot-derived `timestamp_interval_statistics`.
  - It computes mean/median interval rate for reporting but does not feed that back into the engine.

### Python reference data flow

Verified in `python/cardion_research/scg/`:

- `inputs.py`: `SCGMetadata.nominal_sampling_rate_hz` must be finite positive; stored on input metadata.
- `preprocessing.py`:
  - `nominal_fs = float(data.metadata.nominal_sampling_rate_hz)`
  - `nominal_dt = 1.0 / nominal_fs`
  - computes gap/irregular boundaries against `nominal_dt`
  - calls `design_bandpass_sos(nominal_fs, ...)`
  - catches `FilterDesignError` and returns `UNSUPPORTED_CONFIGURATION` before `_base_segments`.
- `quality.py`:
  - reads `preprocessed.diagnostics["nominal_sampling_rate_hz"]`.
- `estimation.py`:
  - reads `preprocessed.diagnostics["nominal_sampling_rate_hz"]`.
- `engine.py`:
  - exposes metadata `nominal_sampling_rate_hz` in input diagnostics.
- `dsp/filters.py`:
  - `validate_band(fs_hz, low_hz, high_hz, order)` checks `high_hz >= fs_hz / 2.0`.

### Hardware evidence reconciliation

For the actual recording:

- Actual mean rate: **124.652703 Hz** (mean interval `0.008022289 s`).
- Actual median rate: **124.594972 Hz** (median interval `0.008026006 s`).
- Timestamp intervals: min `0.007995485 s`, max `0.008093057 s`, std `0.0000102455 s`; all strictly increasing; zero duplicates; zero non-monotonic intervals; zero missing fields.
- Declared metadata: `nominal_sampling_rate_hz = 50.0`.
- Filter: order 4, band 0.5–30.0 Hz, causal_live.
- At 50 Hz, Nyquist = 25 Hz; 30 Hz high cutoff is invalid → `unsupported_configuration`.
- At 50 Hz contract, expected interval 0.02 s, 25% tolerance = 0.005 s. Actual intervals deviate by ~0.0119–0.0120 s → all **6,468** boundaries flagged irregular.
- JSON reports `n_base_segments = 0` because filter design failed before segmentation execution; `n_irregular_interval_boundaries = 6468` was computed before filter design.
- The recording's pause starts after the last sample; no interval spans the pause, so pause handling did not cause this failure.

## 4. Confirmed Root Causes

### CONFIRMED

1. **Requested sensor delay is treated as effective sampling rate.**
   - `SensorScgAcquirer` requests `SENSOR_DELAY_GAME` and hard-codes `NOMINAL_SAMPLING_RATE_HZ = 50.0`.
   - No timestamp-derived effective rate is computed or used.
   - `MeasurementSession` → `SCGMetadata` → `SCGPreprocessing`, `SCGQuality`, and `SCGEstimation` all rely on that value.

2. **Nyquist incompatibility is deterministic for this configuration.**
   - `SCGConfig` default `band_high_hz = 30.0`.
   - `SCGPreprocessing` passes `nominalFs = 50.0` to `designBandpassSos`.
   - `validateBand` enforces `30.0 >= 25.0` rejection.
   - The exported failure reason and detail match the source path exactly.

3. **Timestamp segmentation has a latent deterministic failure behind the filter failure.**
   - All recorded intervals are ~8.0 ms; nominal expected 20 ms; tolerance is 20 ms ±25% = 15–25 ms.
   - Every interval is outside that tolerance and below the 60 ms gap threshold.
   - If filter design were bypassed, every sample boundary would be a segment split; all resulting one-sample segments fall below `min_segment_duration_s = 10.0`, yielding `irregular_sampling`/too-short rejection.
   - Changing only the filter parameter or only the tolerance would not repair the sampling-rate contract.

4. **Failure occurred before meaningful SCG processing.**
   - Input validation and timestamp diagnostics ran.
   - Filter design failed in preprocessing.
   - Base segmentation, flatline/clipping/motion checks, per-axis filtering, filtered magnitude, quality scoring, PCA, envelope extraction, peak detection, interval consistency, and BPM estimation did not receive valid segments.
   - `stages_completed` listing all high-level stages reflects the engine facade returning structured unavailable results after early exits, not successful internal execution.

5. **Python and Kotlin share the same sampling-rate assumption and the same failure under 50 Hz metadata.**
   - Both configs use 0.5–30 Hz, order 4.
   - Both use `metadata.nominal_sampling_rate_hz` as `nominal_fs`/`nominal_dt`.
   - Both validate Nyquist before constructing SOS coefficients.
   - Both return `unsupported_configuration` before base segmentation when the filter is invalid.
   - Existing SCG synthetic parity tests/fixtures use nominal **100 Hz** (valid for 30 Hz cutoff), so the Android 50 Hz contract mismatch was not covered by those tests.

6. **The diagnostic export already contains sufficient timestamp evidence to detect the discrepancy, but the engine does not consume it.**
   - `DiagnosticExporter` separately computes `timestamp_interval_statistics` mean/median interval and rates from snapshot timestamps; these show ~124.65 Hz.
   - The engine remains on the 50 Hz path.

## 5. Android Sensor Behavior Findings

### What `SENSOR_DELAY_GAME` guarantees and does not guarantee

- `SensorManager.SENSOR_DELAY_GAME` is a **requested sampling delay hint** (historically documented around ~20 ms / 50 Hz for game-like responsiveness).
- Android does **not** guarantee exact 50 Hz delivery from this constant:
  - the sensor HAL/device may deliver at a different rate
  - the sensor may apply batching or power/scheduling policy
  - actual rate can vary by device model, sensor hardware, and OS state
  - the app receives events with sensor timestamps; callback timing is not the same as sensor sample time
- Therefore `event.timestamp` intervals are the authoritative evidence of delivered sample timing. The current code only uses the `SENSOR_DELAY_GAME` request to set a static `NOMINAL_SAMPLING_RATE_HZ` constant and never measures actual delivery.

### Current acquisition details

- Sensor selection: default `Sensor.TYPE_ACCELEROMETER` via `getDefaultSensor`.
- Requested delay: `SENSOR_DELAY_GAME`.
- Listener handler: `Handler(Looper.getMainLooper())` — callbacks execute on the main looper.
- Timestamp conversion: `event.timestamp * 1e-9` (seconds, preserving the recorded monotonic event timestamp value).
- Missing markers: `event.accuracy == SENSOR_STATUS_UNRELIABLE` passed as `missing = true`.
- Registration: `registerListener(...)` returns boolean; failure reports `sensor_registration_failed`.
- Actual rate measurement: none in acquisition, session, or engine; only `DiagnosticExporter` computes descriptive timestamp interval statistics after the recording.
- Callback thread impact: sensor event timestamps reflect event generation time, not callback dispatch latency; however main-thread load could delay callback handling, batching, or event delivery under heavy UI work. This is not demonstrated as the cause of the current 124.65 Hz delivery and should not be assumed; callback timing/latency is not currently logged.
- Sensor metadata not captured in export:
  - sensor name, vendor, version, type/stringType
  - maximum range, resolution, power
  - `Sensor.getMinDelay()` and FIFO capabilities
  - requested delay/period value
  - event accuracy distribution
  - callback-thread timings
  - raw device/OEM sensor HAL behavior

## 6. Confirmed, Recommended, Hypothesis, Unknown

### CONFIRMED

- Current Android SCG nominal sampling rate is hard-coded to 50.0 Hz in `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ`.
- Actual timestamp-derived recording rate is 124.652703 Hz mean / 124.594972 Hz median; intervals are stable and strictly increasing.
- The configured 0.5–30 Hz filter cannot be designed at 50 Hz (`30 >= 25` Nyquist).
- All 6,468 recorded intervals are classified irregular by the current 50 Hz ±25% rule.
- Current pipeline fails at filter design before segmentation/filtering/PCA/peaks; if only filter design were fixed, segmentation would still fail.
- Python and Kotlin currently implement the same metadata-rate assumption and failure path; no implementation mismatch is responsible for this specific failure.
- Existing parity tests use 100 Hz SCG fixtures and do not exercise the 50 Hz/125 Hz mismatch.

### RECOMMENDED

- Treat recorded timestamps as the authoritative source for effective sampling rate; do not use `SensorManager.SENSOR_DELAY_GAME` as an effective-rate contract.
- Add a deterministic, robust sampling-rate estimator shared in behavior between Python and Kotlin.
- Keep declared/requested nominal rate as provenance/diagnostic metadata; add an explicit validated effective sampling-rate representation.
- Use effective interval/rate for timestamp segmentation thresholds and filter Nyquist validation; do not silently change cutoff or merely increase tolerance.
- Require sufficient rate evidence and stable rate before processing; explicitly report insufficient/invalid/unstable rates.
- Characterize rate per segment where relevant; do not apply one global rate across significant rate changes.
- Expose declared vs effective rates, evidence counts, dispersion, segment rates, and filter validation diagnostics in exports and engine diagnostics.
- Maintain Python parity through parallel reference updates and new parity fixtures when implementation is approved.
- Preserve current SCG/PPG separation; do not change PPG behavior, filters cutoffs, thresholds, or acquisition behavior in the minimal rate-contract fix.

### HYPOTHESIS

- The device's sensor HAL delivered ~125 Hz rather than ~50 Hz for `SENSOR_DELAY_GAME` due to device/OEM scheduling or sensor implementation; the exact HAL reason cannot be established from the archive because sensor metadata and HAL logs are absent.
- Main-looper callback delivery may affect event batching/timing under load; no evidence currently connects callback threading to the observed 124.65 Hz rate.
- Some recording segments may have stable local rates while others change; only one hardware recording has been analyzed so far; repeated recordings across devices/placements are needed.

### UNKNOWN

- Whether the 124.65 Hz delivery rate is stable across devices, OS versions, power states, screen states, or repeated sessions.
- The sensor's actual `getMinDelay()`, supported sampling periods, vendor/model, range/resolution, and whether the HAL can honor a requested rate closer to 50 Hz or another configured rate.
- Whether pause/resume interruption bounds always share the exact manually aligned timebase with sensor event timestamps on every device (see risks).
- Whether sampling rate can change during a session on real hardware; no multi-rate hardware recording has been collected yet.
- Whether any raw mechanical component is cardiac; this is outside the sampling-rate contract task and was not established in Phase 4B.2.

## 7. Sampling-Rate Estimation Recommendation

### Recommended estimator

Use a deterministic robust estimator over recorded timestamps, not a requested constant.

1. **Start from validated timestamps.**
   - `SCGInput` already requires finite strictly increasing timestamps; `MeasurementSession` rejects non-finite, duplicate (`<= last`), and non-monotonic arrivals and counts them as dropped.
   - Estimator must still defensively verify finite positive intervals; never repair, rewrite, interpolate, or synthesize timestamps.

2. **Select usable intervals.**
   - Consider each consecutive pair `(i, i+1)` with `dt = timestamp[i+1] - timestamp[i]`.
   - Exclude intervals touching a missing sample (`missing_mask[i] || missing_mask[i+1]`).
   - Exclude intervals that overlap an explicit interruption/pause interval. Interruption bounds must be aligned to the sample timebase before exclusion (currently a known risk; see risks).
   - Keep positive finite intervals only; duplicates/non-monotonic should already be absent/rejected by input validation.

3. **Estimate a robust center.**
   - Use the **median** of usable intervals: `dt_eff = median(usable_dt)`.
   - Why median rather than mean:
     - resistant to gaps, pauses, and isolated outlier intervals as long as less than half the intervals are outliers
     - on the real recording mean is 8.0223 ms and median is 8.0260 ms (both agree closely; median is the safer default)
     - provides stable typical interval for converting frequency to sample counts
   - Report mean, min, max, standard deviation, MAD/IQR and mean-derived rate as diagnostics; do not use mean as the processing default unless explicitly approved after evidence.

4. **Validate evidence sufficiency and dispersion.**
   - Require a minimum number of valid intervals (proposal: at least 3; short/insufficient timestamps must return an explicit insufficient-rate/unavailable result, never guess nominal 50 Hz).
   - Compute robust dispersion (MAD/median or IQR/median) and standard deviation/CV for diagnostics.
   - If valid interval count is too low, rate is non-finite/non-positive, or dispersion is inconsistent with a stable sampling clock, do not process as if valid; return explicit unavailable/unsupported result with reason detail.
   - Gaps/outliers must be identified relative to `dt_eff` using the existing config formulas (see segmentation), not by silently dropping arbitrary intervals after the fact.

5. **Detect rate changes.**
   - A single session-level median is not sufficient in general if sampling rate changes materially during a recording.
   - Characterize rate over time using robust local windows or contiguous sub-runs (e.g., block medians over sufficient consecutive valid intervals).
   - Compare block medians to detect sustained shifts beyond allowed stability/dispersion; distinguish small scheduling fluctuation (few intervals, small relative change) from a persistent rate change.
   - For the real recording, 5-second window mean rates ranged only 124.617–124.697 Hz (range 0.080 Hz, CV ~0.128%), so a single validated effective rate (124.65 Hz) is sufficient for this homogeneous recording.
   - For a recording with a significant rate change:
     - do **not** blindly apply one global rate;
     - split into segments with their own validated effective rates and segment-specific processing if approved, or
     - reject the affected segment/session explicitly if it cannot be characterized/processed coherently under the current contract.
   - The minimal safe policy is to support homogeneous segments with independently validated effective rates; reject/hold segments with unstable rate rather than silently forcing them through.

6. **Active recording / snapshots.**
   - The live ticker processes growing snapshots every 500 ms. The effective estimate may evolve slightly as samples arrive.
   - Diagnostics/results must expose the exact effective rate used for that processing result.
   - Do not assume a measured value from one session is universal for future sessions; recompute from recorded timestamps for each result/session.

## 8. Segmentation Design

### Preserve existing explicit semantics

- Duplicate timestamps and non-monotonic/non-finite timestamps remain invalid; session rejects them and counts dropped arrivals; do not reorder/repair.
- Missing samples remain explicitly masked; do not invent values; missing mask breaks valid spans and is excluded from rate estimation where appropriate.
- Pauses/resumed acquisition remain explicit interruption boundaries; do not filter/merge segments across pauses; timestamps are never interpolated/resampled across gaps.
- Genuine gaps continue to be detected and split; segments shorter than `min_segment_duration_s` continue to be rejected.
- Existing quality/estimation thresholds and interval consistency requirements remain unchanged.

### Proposed robust contract

1. **Input validation and masks**
   - Verify finite, strictly increasing timestamps; record duplicate/non-monotonic/non-finite counts if sourced from session/diagnostics.
   - Build valid mask from missing + interruptions. Apply explicit missing/interruption boundaries unconditionally.

2. **Obtain effective interval**
   - Estimate `dt_eff` robustly from usable intervals as above.
   - If insufficient/invalid evidence → explicit unavailable result; do not fall back to `1 / hard-coded 50`.

3. **Gap vs irregular classification using effective interval**
   - Use the existing config formulas with effective interval substituted for declared nominal interval:
     - `gap_threshold = max(gap_rel_factor * dt_eff, gap_abs_floor_s)`
     - interval is a gap if `dt > gap_threshold` (existing gap behavior preserved)
     - for non-gap intervals, irregular if `abs(dt - dt_eff) > max_interval_deviation_ratio * dt_eff`
   - This is not simply increasing tolerance: it keeps the same configured relative tolerance/absolute floor semantics but anchors them to the measured sampling cadence.
   - For the hardware recording at `dt_eff ≈ 0.008026 s`:
     - irregular tolerance ≈ `0.25 * 0.008026 = 0.002006 s` (2.006 ms)
     - observed deviations from `dt_eff` are ≪ 0.1 ms → zero irregular boundaries expected
     - gap threshold = `max(3 * 0.008026, 0.05) = 0.05 s`; all ~8 ms intervals are far below, zero gaps expected.

4. **Significant rate changes**
   - Before/alongside boundary splitting, detect sustained block-median rate shifts (see estimation section).
   - Treat a sustained rate change as a segmentation event: split at the rate change boundary; each resulting segment receives its own effective rate, provided both sides meet minimum duration/evidence and stability requirements.
   - If a rate change cannot be cleanly segmented (e.g., rapid oscillation, too few samples per stable region), reject the segment/session with explicit unavailable/unsupported/irregular reason rather than generating many one-sample irregular segments.
   - Do not label every post-change interval irregular based on a stale global rate; do not silently merge across rate changes.

5. **Segment execution**
   - Each retained contiguous segment carries its own `effective_sampling_rate_hz` / `effective_interval_s` and timestamp-derived metadata.
   - Within a segment, per-segment effective rate is used for filter design/validation and sample-count conversions (motion window, peak refractory/distance, quality spectral flatness).
   - For homogeneous recordings like the evidence archive, all segments/windows agree on ~124.65 Hz; one validated rate applies, but the contract remains segment-aware for future heterogeneous recordings.

6. **Pause/resumed acquisition**
   - Explicit pause interval forces a segment boundary in sample-timestamp domain.
   - Verify interruption bounds are converted to the same recorded timestamp timebase as samples before matching; otherwise pause boundaries could be missed/misplaced. This is an existing risk to address/verify separately; do not silently assume cross-timebase equality.
   - No cross-boundary intervals, filters, PCA, or peak intervals.

7. **Empty/short recordings**
   - No timestamps or too few valid intervals → insufficient sampling evidence/unavailable; do not fabricate rate.
   - Segments shorter than `min_segment_duration_s` remain skipped/rejected under existing policy.

## 9. Filter Validation Design

### Rules

- Validate filter configuration against the **validated effective sampling rate** (per segment/session as above), not the requested/declared nominal rate.
- Require sampling-rate evidence to be valid and stable enough for the segment before filter design. Insufficient/invalid/unstable rate should return an explicit unavailable result rather than attempting filter design with a guess.
- Apply existing Nyquist rule:
  - `nyquist_hz = effective_sampling_rate_hz / 2`
  - require `0 < band_low_hz < band_high_hz < nyquist_hz`
  - if invalid, return `UNSUPPORTED_CONFIGURATION` with diagnostic detail including declared nominal rate, effective rate, Nyquist, and configured cutoffs.
- Do **not** automatically change the 30 Hz cutoff.
- Do **not** silently lower filter cutoffs.
- Do **not** force processing when the configuration is invalid or sampling evidence is insufficient.
- In the evidence recording:
  - effective rate ~124.6527 Hz → Nyquist ~62.326 Hz → configured 30 Hz high cutoff is valid; filter design can proceed once effective rate is used.
  - If a future recording truly has effective rate ≤60 Hz with high cutoff 30 Hz, it must still fail with `unsupported_configuration`; the contract must not hide true incompatibility.

### Per-segment handling

- If segmentation produces multiple segments with different validated effective rates:
  - validate/design filter SOS using each segment's effective rate (minimal change because `designBandpassSos` already accepts `fsHz` and applies one filter per segment; do not cross segment boundaries), or
  - if minimal implementation chooses a single session-validated rate only, require all segment rates to agree within the approved stability bound and otherwise reject with explicit `unsupported_configuration`/unstable-rate reason.
- If a segment rate fails Nyquist/validity, report that segment/config as unsupported; do not fall back to 50 Hz or another segment's rate.

### Downstream frequency/sample-count consumers

When effective rate is introduced, ensure all consumers use the same validated segment/session effective rate:

- `preprocessScg`: gap/irregular thresholds, motion window in samples (`windowS * fs_eff`), median rate deviation calculations, filter design, diagnostics.
- `SCGQuality`: spectral flatness Welch frequency axis and Nyquist clamp (`min(bandHighHz, fs_eff/2 * 0.99)`).
- `SCGEstimation`: adaptive detector smoothing/refractory sample spacing (`minIntervalS * fs_eff`) and diagnostics.
- Do not use one declared rate in one stage and effective rate in another; that would create a new parity/behavior inconsistency.

## 10. Android Sensor Behavior and Diagnostic Metadata

### Requested vs delivered

- `SENSOR_DELAY_GAME` remains a request hint only.
- The code must not use `SensorScgAcquirer.NOMINAL_SAMPLING_RATE_HZ` as the processing sampling rate. It may remain as declared/requested provenance (rename/document semantics when implementation is approved).
- Effective rate must be derived from recorded timestamps.

### Sensor metadata capture (diagnostic recommendation)

Current export lacks sensor metadata. Future implementation may optionally capture read-only `Sensor` properties at acquisition start (without changing acquisition behavior):
- `name`, `vendor`, `version`, `type`, `stringType`, `isWakeUpSensor`
- `maximumRange`, `resolution`, `power`, `minDelay`
- requested delay identifier/period requested
- accuracy counts and callback timing (if measured carefully)

This is diagnostic enrichment, not required to fix the sampling-rate contract; adding it should not change registration behavior or sensor configuration without approval.

### Callback threading

- Current listener uses `Handler(Looper.getMainLooper())`.
- Sensor timestamp intervals are the authoritative sample clock; main-thread callback dispatch can affect delivery/batching under load and should be investigated only with actual timing/callback diagnostics.
- Do not claim OEM/HAL cause solely from one recording; currently the observed effective rate is confirmed, the reason for HAL delivering it is unproven.
- Any move to a dedicated acquisition `HandlerThread` would be an acquisition-behavior change requiring separate approval and validation; not part of minimal sampling-rate contract fix unless evidence shows main-thread callback loss/jitter.

## 11. Metadata Propagation Design

Minimal proposed metadata contract:

1. **Declared/requested rate provenance**
   - Existing `SCGMetadata.nominalSamplingRateHz` (`nominal_sampling_rate_hz`) is retained with clarified semantics: the caller's declared/requested nominal rate (Android: `SENSOR_DELAY_GAME` ~50 Hz hint; Python reference: caller metadata). It must not be treated as timestamp-derived effective rate.
   - `SCGEngine` input diagnostics and exporter should label it clearly as `declared_nominal_sampling_rate_hz` (or preserve existing key plus add `nominal_sampling_rate_source`/`effective_sampling_rate_hz`) to avoid ambiguity; exact JSON key naming needs approval/parity update.

2. **Effective sampling rate metadata**
   - Add an optional validated field to `SCGMetadata`, e.g. `effectiveSamplingRateHz` / `effective_sampling_rate_hz` (default `null`/`None` for backward compatibility).
   - Android `SessionSnapshot.toScgInput()` populates it using the shared timestamp estimator over recorded timestamps/missing/interruption masks when valid; if insufficient/invalid, leave null and let preprocessing return explicit rate-evidence diagnostics rather than inventing a value.
   - Python reference `SCGMetadata` gains the same optional field; callers/tests may omit it (estimator runs in preprocessing) or supply it.
   - Validation: optional value must be finite positive if present; `preprocessScg` computes the timestamp-derived estimate itself as authoritative and cross-checks supplied metadata against it within a documented tolerance; disagreement should produce explicit invalid/unsupported diagnostic rather than trusting mismatched metadata.
   - `SCGInput` keeps recorded timestamps as the source of truth; metadata never replaces raw timestamps.

3. **Propagation through Android**

```text
SensorScgAcquirer (recorded event timestamps; requested hint kept as provenance)
    -> MeasurementSession (preserves timestamps, missing masks, interruptions)
    -> SessionSnapshot.toScgInput() (uses shared SCG rate estimator;
       fills optional effective metadata and keeps declared nominal)
    -> SCGInput / SCGMetadata
    -> preprocessScg:
         compute/validate per-session/per-segment effective rate,
         use effective interval for segmentation + filter design,
         emit declared and effective rate diagnostics
    -> SCGQuality / SCGEstimation:
         read validated effective rate (or per-segment rates)
    -> SCGEngine / EngineResult diagnostics
    -> DiagnosticExporter JSON (declared nominal, effective rate, rate
       evidence/dispersion, segment rates, filter validation detail)
```

4. **Diagnostics fields to expose**

- declared/requested nominal sampling rate (provenance)
- effective sampling rate Hz and interval s
- rate estimate method/status (`valid`, `insufficient_evidence`, `invalid`, `unstable`/`rate_change`)
- usable interval count / total interval count
- interval mean, median, min, max, std, robust dispersion (MAD/IQR/CV)
- outlier/gap/duplicate/non-monotonic/missing counts (where available)
- per-segment effective rate and stability result
- filter validation: input effective fs, Nyquist, low/high cutoff, validation status/detail
- exact rate used for quality/estimation calculations

5. **PPG separation**

- Keep PPG metadata/processing independent. Do not change `CameraPpgAcquirer.NOMINAL_SAMPLING_RATE_HZ`, `PPGInput`, `PPGConfig`, or PPG preprocessing in this work. The estimator/propagation should be SCG-specific unless a separately approved PPG investigation requires analogous rate handling later.

## 12. Python/Kotlin Parity Requirements

Python remains the research reference; Kotlin independently implements the same behavior.

### Required equivalent behavior

- Same effective-rate estimation algorithm:
  - valid interval selection rules (missing/interruption/outlier handling)
  - median as center estimate; same robust dispersion math
  - minimum evidence policy
  - rate-change/window stability policy
  - same deterministic output fields and status/reason semantics
- Same segmentation order and boundary rules:
  - missing/interruption boundaries first/explicit
  - gap threshold `max(gap_rel_factor * effective_interval, gap_abs_floor_s)`
  - irregular threshold `max_interval_deviation_ratio * effective_interval`
  - rate-change segmentation/rejection policy
  - no cross-gap/cross-pause processing
- Same filter validation behavior:
  - Nyquist check using validated effective rate
  - `UNSUPPORTED_CONFIGURATION` behavior and diagnostic detail (formatting may be normalized/tested semantically)
  - no cutoff auto-adjustment
- Same configuration defaults/digest:
  - `phase2_scg.yaml` values and SHA-256 digest remain unchanged unless a separately approved config change occurs.
  - No YAML edits in minimal rate-contract work.
- Same diagnostics structure/keys for declared vs effective rates, rate evidence, segment rates, and filter validation.
- Same input validation behavior for optional effective metadata (finite positive; mismatch policy).
- Same input timestamp preservation and no-resampling rule.

### Parity tests / fixtures to add when approved

- Update Python reference and parity fixture generator first (Python is reference), regenerate expected outputs/fixtures deterministically, then port/verify Kotlin.
- Existing 100 Hz uniform SCG fixtures should continue to produce equivalent results if effective estimator yields 100 Hz; verify golden config digests remain unchanged.
- Add paired fixtures:
  - ~124.6527 Hz uniform timestamp recording (including real recording-derived statistics pattern; not necessarily raw patient data if privacy is a concern—synthetic timestamps/signal with same timing pattern is acceptable for parity test; never replace hardware evidence in analysis)
  - 50 Hz uniform timestamps + 30 Hz cutoff → still `unsupported_configuration`
  - jitter within tolerance, isolated outlier interval, genuine gap
  - missing sample mask, explicit pause/resume interruption
  - alternating/irregular timestamps
  - rate change within one recording (125→100 Hz or similar)
  - too few samples / insufficient rate evidence / duplicate/nonmonotonic input rejection
- Parity assertions should compare status/reason, effective rate interval estimate (within documented numeric tolerance), segment count/boundaries, filter validation outcome, and key diagnostic values; not merely BPM availability.

## 13. Proposed Minimal Implementation Scope (Future Approval Only)

Do **not** implement now. Proposed minimal Phase 4C.2 scope:

1. Add a deterministic SCG-only sampling-rate estimator with unit tests.
2. Extend `SCGMetadata` with optional effective sampling rate (`effective_sampling_rate_hz`) while preserving declared nominal rate semantics as provenance; keep default null for backward compatibility.
3. In Android `SessionSnapshot.toScgInput()` populate effective metadata from recorded timestamps when valid; in preprocessing recompute/validate from input timestamps as authoritative.
4. Update `preprocessScg` to use validated effective rate/interval for timestamp boundary diagnostics, segmentation, gap/irregular classification, filter design/validation, motion window conversion, and diagnostics.
5. Update `SCGQuality`/`SCGEstimation` to consume the validated effective rate(s) from preprocessing diagnostics (per segment if segmented rates differ; otherwise one validated session rate).
6. Add explicit diagnostics and exporter fields for declared nominal vs effective rate, evidence/stability, segment rates, and filter validation; keep existing timestamp statistics.
7. Mirror exact estimator/segmentation/filter-validation/parity behavior in Python reference and update parity fixtures/tests.
8. Keep filter cutoff (30 Hz), algorithm thresholds, DSP filter implementation, PPG pipeline, UI, and acquisition request behavior unchanged.
9. If real hardware testing shows rate changes/OEM variation, consider per-segment SOS design only within approved policy; otherwise reject rate-unstable recordings explicitly rather than guessing.

Explicit non-goals for minimal work:

- No resampling/interpolation of timestamps or samples.
- No filter cutoff change, no threshold weakening, no forced BPM output.
- No acquisition callback/thread change without separate evidence/approval.
- No ML, no new dependencies, no UI redesign.
- No claim of physiological validity.

## 14. Exact Files Expected to Change in a Future Approved Implementation

### Android (expected/minimal)

- **New:** `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGSamplingRate.kt`
  - Pure deterministic effective-rate estimator and result/status/evidence data.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGInput.kt`
  - Add optional effective sampling-rate metadata field/validation; clarify nominal/declared semantics; update input metadata diagnostics if needed.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGPreprocessing.kt`
  - Run/validate estimator; replace `nominalFs`/`nominalDt` processing usage with validated effective rate/interval; segment/rate-change handling; per-segment effective metadata; filter validation/design; diagnostics `nominal` vs `effective`.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGQuality.kt`
  - Consume effective rate (or per-segment rate) from preprocessing diagnostics for spectral flatness; no threshold changes.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEstimation.kt`
  - Consume effective rate (or per-segment rate) for sampling-distance/refractory calculations and diagnostics; no BPM/interval threshold changes.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/scg/SCGEngine.kt`
  - Expose declared vs effective rate and rate validation diagnostics consistently; no processing algorithm change.
- `CARDION/app/src/main/kotlin/com/cardion/app/session/MeasurementSession.kt`
  - Populate `SCGMetadata` effective rate in `toScgInput()` using shared estimator (or provide snapshot timestamp evidence consistently); preserve PPG conversion unchanged.
- `CARDION/app/src/main/kotlin/com/cardion/app/export/DiagnosticExporter.kt`
  - Add/clarify declared vs effective rate, estimator evidence/stability/segment rates/filter validation in JSON; keep raw timestamp diagnostics; no raw export changes.
- Tests:
  - **New:** `CARDION/app/src/test/kotlin/com/cardion/app/core/scg/SCGSamplingRateTest.kt`
  - Update `CARDION/app/src/test/kotlin/com/cardion/app/core/EngineParityTest.kt`
  - Update `CARDION/app/src/test/kotlin/com/cardion/app/session/MeasurementSessionTest.kt`
  - Update `CARDION/app/src/test/kotlin/com/cardion/app/export/DiagnosticExporterTest.kt`
  - Update `CARDION/app/src/test/kotlin/com/cardion/app/core/dsp/FiltersTest.kt` (effective-rate Nyquist cases)
  - Update fixtures under `CARDION/app/src/test/resources/fixtures/` as needed after Python reference regeneration.

### Android files not expected to require functional change

- `CARDION/app/src/main/kotlin/com/cardion/app/acquisition/sensor/SensorScgAcquirer.kt` — no acquisition behavior change; only comment/naming clarity may be considered separately. Sensor metadata capture is optional diagnostics enrichment and needs its own scope.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/dsp/Filters.kt` — `validateBand`/`designBandpassSos` already accept a sampling rate; no algorithm/cutoff change expected.
- `CARDION/app/src/main/kotlin/com/cardion/app/core/config/SCGConfig.kt` and `python/configs/phase2_scg.yaml` — defaults/cutoffs/digest unchanged in minimal work.
- `CARDION/app/src/main/kotlin/com/cardion/app/ui/MainActivity.kt` and XML/resources — no required UI change; if user-facing sampling rate diagnostics are added later, that is a separate UI scope.
- PPG files (`CameraPpgAcquirer`, `PPGPreprocessing`, `PPGQuality`, `PPGEstimation`, `PPGConfig`, `PPGInput`) — preserve unchanged.

### Python reference (expected/minimal)

- **New:** `python/cardion_research/scg/sampling_rate.py`
  - Reference estimator matching Kotlin behavior exactly.
- `python/cardion_research/scg/inputs.py`
  - Optional `effective_sampling_rate_hz` metadata field/validation and clarified nominal semantics.
- `python/cardion_research/scg/preprocessing.py`
  - Estimator integration, effective-rate segmentation/gap/irregular thresholds, per-segment handling, filter validation/design, diagnostics.
- `python/cardion_research/scg/quality.py`
  - Effective-rate consumption for spectral calculations.
- `python/cardion_research/scg/estimation.py`
  - Effective-rate consumption for sample-distance/refractory calculations.
- `python/cardion_research/scg/engine.py`
  - Diagnostics propagation for declared/effective rate/evidence.
- Tests:
  - **New:** `python/tests/test_scg_sampling_rate.py`
  - Update `python/tests/test_scg_preprocessing.py`
  - Update `python/tests/test_scg_engine.py`
  - Update `python/tests/test_scg_input.py`
  - Update `python/tests/test_scg_quality.py` / `test_scg_estimation.py` where effective rate affects expectations
  - Update fixture generator/expected fixtures for new rate cases; verify existing 100 Hz fixtures remain equivalent unless intentionally updated.

### Git/protected

- No changes to `research/`, `artifacts/`, `artifacts_pre_remediation/`, existing Phase 4B.2 outputs, or Git history.

## 15. Required Unit and Integration Tests (Future Approved Implementation)

### Estimator unit tests (Python and Kotlin)

- Uniform 124.6527 Hz timestamps → effective rate ≈ 124.6527 Hz, stable/valid, expected interval statistics.
- Uniform 50 Hz timestamps → effective 50 Hz.
- Median robustness with isolated gaps/outliers; verify mean vs median diagnostics and median selection.
- Missing sample mask excludes adjacent intervals and preserves missing diagnostics.
- Explicit pause interruption excludes cross-pause interval and preserves pause boundary.
- Duplicate and non-monotonic timestamps rejected/defensively handled (input/session counters).
- Too few samples/valid intervals → explicit insufficient evidence, no fallback to 50 Hz.
- Non-finite/zero/negative intervals → explicit invalid/error.
- Small scheduling jitter within tolerance vs genuine gaps beyond gap threshold.
- Sustained rate change (e.g., 125→100 Hz) detected/segmented or explicitly rejected according to policy.
- Short recording/insufficient evidence behavior.

### Segmentation/filter tests

- Replay exact hardware timestamp pattern (~6,469 samples, 124.65 Hz) with SCG config:
  - effective rate ~124.65 Hz
  - Nyquist ~62.3 Hz -> filter design succeeds; no irregular boundaries; one ~51.9 s valid segment when data valid.
  - verify timestamp values unchanged and no fabricated samples.
- 50 Hz uniform timestamps with default 30 Hz cutoff still returns `unsupported_configuration`, not forced processing.
- Just-below/at/above Nyquist boundaries using effective fs.
- Gap split and `GAP_OR_INTERRUPTION`/short-segment behavior preserved.
- Missing mask and pause/resume no cross-boundary processing.
- Rate-change recording: verify explicit split/rejection policy and no single-global-rate misuse.
- Filter coefficient continuity: existing `FiltersTest` coefficients for valid rates unchanged; no cutoff change.

### Parity tests

- Python-generated fixtures for all estimator/segmentation cases above; Kotlin `EngineParityTest` compares status, reason, effective rate/interval, segments, filter validation, and key diagnostics.
- Config digest/default tests remain unchanged (no YAML/digest change).
- Existing 100 Hz synthetic SCG fixtures continue to pass; verify new effective rate derivation matches old behavior for uniform 100 Hz inputs.
- Diagnostic exporter test verifies JSON includes declared nominal vs effective rate, evidence stats, segment rates, and failure detail for unsupported cases.
- Session conversion test verifies `SessionSnapshot.toScgInput()` preserves timestamps and carries effective rate metadata without altering PPG conversion.

### Integration/HIL (when hardware available)

- Capture physical SCG session with diagnostic export; verify effective rate from timestamps matches engine-reported rate; verify no filter `unsupported_configuration` for valid rate; verify diagnostics show segmentation/quality/candidates; do not treat BPM availability as proof of physiological validity.
- Optional repeat recordings across device/orientation/power state to characterize effective-rate distribution.

## 16. Risks and Unresolved Questions

- **Rate stability thresholds need evidence-based calibration.** No multi-rate hardware recordings exist yet; choosing block/window size and stability rejection bounds is a policy decision requiring tests and approval. Avoid overfitting to the single 124.65 Hz device.
- **Short/live session estimation.** Early snapshots may have too few intervals; need explicit insufficient-rate behavior and ensure UI does not show misleading errors before minimum evidence; live estimates may change slightly as samples accrue. Diagnostics must record exact rate used.
- **Metadata compatibility.** Adding optional effective field requires serialization/input contract tests in both Python and Kotlin; existing callers/tests that supply only nominal rate should remain valid (preprocessing derives effective rate from timestamps). Strict mismatch cross-check policy could reject external callers if too rigid; define tolerance clearly.
- **Per-segment rates vs single filter design.** If rates change within a recording, reusing one SOS across segments is scientifically unsafe; per-segment SOS design adds implementation complexity. Minimal safe option is reject/flag unstable/multi-rate sessions until per-segment processing is approved and tested. Do not silently mix.
- **Pause/resume interruption timebase.** `MeasurementSession` currently stores pause interruption bounds using monotonic `nowMono` while sample timestamps come from `SensorEvent.timestamp`; on devices where these differ in origin/timebase, interruption boundaries could misalign with sample timestamps, affecting rate estimation/segmentation. This did not affect the supplied recording (pause after last sample), but should be verified/fixed in a future approved scope without changing acquisition behavior.
- **Android sensor HAL variability.** The reason this device delivers ~124.65 Hz for `SENSOR_DELAY_GAME` is unknown; sensor metadata/HAL logs absent. No claim of OEM responsibility without evidence.
- **Callback thread.** Main-looper delivery may affect callback timing under load but sensor event timestamps remain event time; moving to a background handler is an acquisition-behavior change and is out of minimal scope without evidence.
- **Python parity workload.** Estimator/segmentation/filter/diagnostics changes must be mirrored in Python reference and fixtures; any divergence in missing/interruption/rate-change edge cases would break parity. Update reference and fixtures in paired approved implementation.
- **No physiological conclusion.** Sampling-rate correction may allow pipeline to execute, but raw signal valid physiological SCG/HR remains unestablished (Phase 4B.2). Do not tune thresholds to force BPM after contract fix.
- **No implementation yet.** All proposed changes are design-only; no hardware or software validation of the proposed contract has occurred.

## 17. Completion Status

Read-only investigation and design proposal complete. No Kotlin, Python, YAML, XML/UI, tests, DSP, thresholds, filters, acquisition behavior, protected directories, or Git state were modified. Phase 4C.2 was not started. Await explicit user approval before implementation.
