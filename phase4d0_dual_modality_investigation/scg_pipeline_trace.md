# SCG Pipeline Forensic Trace (Task 2)

**Modality:** Chest Seismocardiography (SCG)  
**Status:** `CONFIRMED` in code + historical replay of Phase 4B.2 recording `a5278227`; physical cardiac recovery on resting chest recordings `NOT YET VERIFIED`.

---

## 1. End-to-End Stage Trace

| # | Stage | Source Location | Exact Behavior & Status |
|---|---|---|---|
| 1 | **Acquisition** | `SensorScgAcquirer.kt:22-86` | `Sensor.TYPE_ACCELEROMETER`, `SENSOR_DELAY_GAME` (`Handler(Looper.getMainLooper())`), `timestampS = event.timestamp * 1e-9`, `missing = (accuracy == SENSOR_STATUS_UNRELIABLE)`. Declares `NOMINAL_SAMPLING_RATE_HZ = 50.0` (provenance only). **Status:** `IMPLEMENTED`, `CONFIRMED` working on `a5278227` (~124.65 Hz, 0 missing, 0 dropped). |
| 2 | **Session Accumulation** | `MeasurementSession.kt:86-142` | `addScg` rejects non-finite/non-monotonic/duplicate timestamps (`droppedSamples++`), sets `clockOffsetS` from first sample (`timestampS - startMonotonicS`), stores raw `x, y, z` verbatim. **Status:** `IMPLEMENTED`, `TESTED`. |
| 3 | **Input & Effective Rate** | `MainActivity.kt:633`, `MeasurementSession.kt:259-288`, `SCGSamplingRate.kt:136-371` | `SessionSnapshot.toScgInput(scgConfig)` runs `estimateScgSamplingRate`: midhinge `(P25 + P75)/2` over non-gap, non-missing, non-interrupted intervals; sets `SCGMetadata.effectiveSamplingRateHz` when `status == "valid"`. On `a5278227`: `124.59496 Hz` (`valid`/`stable`). **Status:** `IMPLEMENTED`, `TESTED` (Phase 4C.2). |
| 4 | **Segmentation** | `SCGPreprocessing.kt:211-389` | Computes `effectiveDt = 1 / effectiveFs`, `gapThreshold = max(3.0 * effectiveDt, 0.05)`, `irregularBoundary = !gap && |dt - effectiveDt| > 0.25 * effectiveDt`. Splits at missing, interrupted, gap, and irregular boundaries. Rejects `rate_change` (`> 20%` block shift) and Nyquist violations (`30.0 >= effectiveFs/2`). On `a5278227`: 0 gap, 0 irregular boundaries, 1 continuous `51.888 s` base segment. **Status:** `IMPLEMENTED`, `TESTED`. |
| 5 | **Motion Proxy (DEFECT `P1-SCG-1`)** | `SCGPreprocessing.kt:65-91, 444-472` | Computes `magnitude = sqrt(x^2 + y^2 + z^2)` **without subtracting gravity**, rolling RMS over `0.5 s`, `baseline = median(rms)` (~`9.67 m/s^2`), `threshold = 3.0 * baseline` (~`29.0 m/s^2`). Because physical bursts up to `21.26 m/s^2` (`4.91 m/s^2` dynamic RMS) stay below `~29 m/s^2`, **0 motion samples are rejected** (`n_motion_rejected = 0` on `a5278227`). **Status:** `CONFIRMED` failure point. |
| 6 | **Bandpass Filtering (DEFECT `P1-SCG-2`)** | `SCGPreprocessing.kt:364-376, 493-507`, `Filters.kt:50-290` | Designs 4th-order Butterworth `0.5–30.0 Hz` SOS using `effectiveFs`. Calls `applySos(runRawAxis, sos, zeroPhase = false)` in `causal_live` mode **without subtracting `runRaw[0]`** (unlike `PPGPreprocessing.kt:411-412`). With static gravity (`~9.5 m/s^2` on Z) and zero initial biquad state (`z1=0, z2=0`), sample 0 introduces a large causal step transient. **Status:** `CONFIRMED` defect. |
| 7 | **Quality Assessment** | `SCGQuality.kt:35-246` | Computes `artifactScore` from `clippedFraction`, `motion_fraction_in_base` (`0.0`), `max_interval_deviation_ratio`, and `flatlineAxes`, multiplied by `noiseScore` from Welch spectral flatness of `segment.magnitude` in `0.5–30.0 Hz`. Does **not** check cardiac periodicity or SNR. On `a5278227`: `quality = GOOD`, `score = 0.9949875`. **Status:** `CONFIRMED` reason why quality appears without BPM. |
| 8 | **PCA & Envelope Peak Detection (DEFECT `P1-SCG-3`)** | `SCGEstimation.kt:75-122, 223-233`, `Peaks.kt:163-194`, `MathSupport.kt:241-266` | `principalComponent(segment)` computes global covariance PCA over the entire segment. `detectPeaksAdaptive` computes Hilbert analytic envelope (`smoothingS = 0.10 s`), normalizes by global `scale = percentile(env, 95.0)`, and calls `findPeaks(distance = round(0.30 * effectiveFs), height = 0.30, prominence = 0.10)` (`peakK = 1.0`). Unrejected handling transients/startup transient inflate `p95` and pull PCA toward motion, suppressing resting cardiac peaks. **Status:** `CONFIRMED` (replayed on `a5278227`: only **12 candidates** in `51.888 s`). |
| 9 | **Interval Constraints & Consistency (DEFECT `P1-SCG-4`)** | `SCGEstimation.kt:145-146, 264-352` | Forms consecutive within-segment intervals `times[i+1] - times[i]`. Requires `n_intervals >= 3`, `0` intervals `< 0.30 s - 1e-9` (`maxBpm=200`), `0` intervals `> 1.50 s + 1e-9` (`minBpm=40`), `CV = std/mean <= 0.20`, `bpm in [40, 200]`, and `nowS - lastTimestamp <= 5.0 s`. **Zero outlier tolerance:** on `a5278227`, 11 intervals across `51.888 s` (~4.7 s mean) fail `tooLong > 0` / bounds -> `UnavailableReason.NO_CONSISTENT_ESTIMATE`. **Status:** `CONFIRMED`. |
| 10 | **Result & UI** | `SCGEngine.kt:60-87`, `MainActivity.kt:810-863` | `EngineResult.unavailable(MODALITY.SCG, CAUSAL_LIVE, NO_CONSISTENT_ESTIMATE, QualityCategory.GOOD, 0.9949875, ...)`. UI renders `estimateValue = "—"`, `estimateDetail = "No consistent peak-interval pattern was found. [no_consistent_estimate]"`, and `qualityCategory = "Good"`, `qualityValue = "0.99"`. **Status:** `CONFIRMED`. |

---

## 2. Configured SCG Parameters (`SCGConfig.kt:254-289`, `phase2_scg.yaml`)

- `processingMode`: `causal_live`
- `filters`: `order = 4`, `bandLowHz = 0.5`, `bandHighHz = 30.0`
- `timing`: `gapRelFactor = 3.0`, `gapAbsFloorS = 0.05`, `minSegmentDurationS = 10.0`, `maxIntervalDeviationRatio = 0.25`
- `missingData`: `maxMissingFraction = 0.10`, `maxContiguousMissingS = 0.50`
- `motion`: `windowS = 0.5`, `factor = 3.0`
- `quality`: `flatlineStd = 1e-6`, `maxClippedFraction = 0.001`, `maxMotionFraction = 0.25`, `minQualityScore = 0.35`, `fairMinScore = 0.55`, `goodMinScore = 0.75`, `noiseFlatnessThreshold = 0.55`, `noiseFlatnessCeiling = 0.85`
- `estimation`: `minBpm = 40.0`, `maxBpm = 200.0`, `minIntervalCount = 3`, `maxIntervalCv = 0.20`, `staleAfterS = 5.0`, `smoothingS = 0.10`, `peakK = 1.0`

---

## 3. Historical Evidence vs Unknowns

- **CONFIRMED on `a5278227` (`phase4b2_scg_analysis_a5278227/analysis_summary.json` & `phase4c2_sampling_rate_implementation`):**
  - 6,469 samples, `51.888 s`, `124.595 Hz` effective rate (`valid`/`stable`), 0 gaps, 0 irregular boundaries, 1 continuous segment.
  - Gravity mean vector `(1.268, 1.180, 9.257)` m/s², magnitude median `9.671 m/s^2`, `mag_max = 21.259 m/s^2`.
  - 5 s window vector dynamic RMS: `4.577 m/s^2` (`0–5 s`), `0.103–0.151 m/s^2` (`20–35 s`), `1.531 m/s^2` (`45–50 s`), `4.908 m/s^2` (`50–51.89 s`).
  - Phase 4C.2 Python replay: `quality = good (0.9949875)`, estimation `no_consistent_estimate` with `12 candidates / 11 intervals`.
- **NOT YET VERIFIED (`HYPOTHESIS`):**
  - Whether the quiet `21–31 s` window of `a5278227` (or a fresh resting chest recording) contains periodic cardiac SCG pulses with sufficient SNR once gravity-subtracted motion rejection and windowed/local normalization are applied.
  - Whether `refractoryS = 0.30 s` and `smoothingS = 0.10 s` merge or split AO/S1 and AC/S2 on real chest SCG waveforms (an AO–AC systolic interval of `0.31–0.36 s` exceeds `0.30 s` and could cause double-peak intervals and `CV > 0.20`).
