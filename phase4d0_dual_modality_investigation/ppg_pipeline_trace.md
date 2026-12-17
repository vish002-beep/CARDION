# PPG Pipeline Forensic Trace (Task 3)

**Modality:** Fingertip Camera2 Photoplethysmography (PPG)  
**Status:** Code defects `CONFIRMED` in source; exact device failure sub-reason `HYPOTHESIS` / `NOT YET VERIFIED` because zero real PPG hardware recordings exist in the repository.

---

## 1. End-to-End Stage Trace

| # | Stage | Source Location | Exact Behavior & Status |
|---|---|---|---|
| 1 | **Acquisition** | `CameraPpgAcquirer.kt:48-66, 162-250, 290-332` | Selects rear camera with `FLASH_INFO_AVAILABLE == true`, `YUV_420_888` size closest to `320x240`, `ImageReader(..., maxImages = 2)`. CaptureRequest sets `TEMPLATE_PREVIEW`, `CONTROL_MODE_AUTO`, `FLASH_MODE_TORCH`. **Does NOT set `CONTROL_AE_TARGET_FPS_RANGE`**, `CONTROL_AE_LOCK`, or `CONTROL_AWB_LOCK`. Extracts central 50%×50% **8-bit Y (luma)** plane mean (`step = 2` if `width >= 320`) at `image.timestamp * 1e-9`. Declares `NOMINAL_SAMPLING_RATE_HZ = 30.0`. **Status:** `IMPLEMENTED`, never validated on real device data in repo (`NOT YET VERIFIED`). |
| 2 | **Session Accumulation** | `MeasurementSession.kt:113-165` | `addPpg` rejects non-finite/non-monotonic/duplicate timestamps (`droppedSamples++`), computes `clockOffsetS` from first frame (`timestampS - startMonotonicS`), stores `signal` verbatim. **Bug (`P0-3`):** `pause`/`resume` record `PPGInterruption` using `monotonicNowS()` rather than `sampleClockNow(nowMono)`. **Status:** `IMPLEMENTED`, `TESTED` (except offset-clock pause). |
| 3 | **Input Conversion** | `MainActivity.kt:634`, `MeasurementSession.kt:290-303` | `SessionSnapshot.toPpgInput()` passes `nominalSamplingRateHz = 30.0` directly into `PPGMetadata`. **No effective sampling-rate estimation exists for PPG** (unlike SCG). **Status:** `CONFIRMED` gap (`P1-PPG-1`). |
| 4 | **Segmentation & Sampling-Rate Contract (DEFECT `P1-PPG-1`)** | `PPGPreprocessing.kt:203-294` | Computes `nominalDt = 1.0 / nominalFs` (`0.033333 s` at 30 Hz), `gapThreshold = max(3.0 * nominalDt, 0.10) = 0.10 s`, and `irregularBoundary = !gap && |dt - nominalDt| > 0.25 * nominalDt` (`dt` outside `[25.0, 41.67] ms`, i.e. `[24, 40] Hz`). Designs 4th-order `0.5–4.0 Hz` Butterworth SOS at `nominalFs = 30.0`. *Consequence:* If camera runs `< 24 Hz` (e.g. 15–20 fps under AE) or `> 40 Hz` (60 fps), all intervals are flagged irregular (`IRREGULAR_SAMPLING`, `UNRATED`). If camera stays in `24–40 Hz` for `>= 10 s`, preprocessing succeeds. **Status:** `CONFIRMED`. |
| 5 | **Artifact & Filtering** | `PPGPreprocessing.kt:330-453` | Checks `rawStd < 1.0e-9` (`FLATLINE`), rail runs `>= 4` identical min/max samples exceeding `2%` (`SATURATION`), and causal trailing RMS of `|diff|` vs `3.0 * median(rms)` over `1.0 s`. Anchors each run via `anchored[i] = rawSignal[i] - rawSignal[0]` and runs causal `applySos`. **Status:** `IMPLEMENTED`. |
| 6 | **Quality Assessment (DEFECT `P2-PPG-1` / `P0-1`)** | `PPGQuality.kt:35-243` | Uses `nominalFs` (`30.0 Hz`) for `spectralFlatness`. Combines clipping (`0.25`), artifact (`0.25`), irregularity (`0.15`), and bandpass spectral flatness (`0.50..0.80`). **Does NOT check optical pulsatility (AC/DC ratio), periodicity, or candidate peaks.** Note: `flatline_std = 1e-9` is orders of magnitude below 8-bit luma noise, and causal `0.5–4.0 Hz` bandpass filtering shapes noise spectra inside the passband, allowing non-pulsatile signals to score `FAIR`/`GOOD` (or `UNUSABLE` with a numeric score still rendered by UI). **Status:** `CONFIRMED`. |
| 7 | **Peak Detection (DEFECT `P1-PPG-2`)** | `PPGEstimation.kt:34-86, 184` | Mean-centers filtered `segment.signal`, computes global `skewness` over the whole segment (`polarity = "auto"` flips sign if `skewness < 0`), computes global `scale = p95 - p5`, `heightThreshold = median + 0.20 * scale`, `prominenceThreshold = 0.25 * scale`, and `distanceSamples = round(0.30 * nominalFs)`. **Risks:** (a) `distanceSamples` uses static `30.0 Hz` even if actual FPS differs; (b) global `p95 - p5` and `skewness` are skewed by initial finger placement drift or bursts; (c) dicrotic/diastolic peaks `> 0.30 s` after systolic peak can be detected as extra peaks. **Status:** `CONFIRMED`. |
| 8 | **Interval Consistency & Staleness (DEFECT `P1-PPG-2`)** | `PPGEstimation.kt:224-324` | Requires `n_intervals >= 3`, `tooShort == 0` (`< 0.30 s`), `tooLong == 0` (`> 1.50 s`), `CV <= 0.20`, `bpm in [40, 200]`, and `nowS - lastTimestamp <= 5.0 s`. **Zero outlier tolerance:** a single missed beat, finger slip, or dicrotic false peak anywhere in the cumulative recording forces `UnavailableReason.NO_CONSISTENT_ESTIMATE`. **Status:** `CONFIRMED`. |
| 9 | **Result & UI** | `PPGEngine.kt:62-86`, `MainActivity.kt:810-863` | Returns `EngineResult.unavailable(..., qualityCategory, qualityScore, reasonCode)` and UI displays `"—"` with `[reason_code]` alongside `"Signal quality: Good/Fair/Poor/Unusable (score)"`. **Status:** `CONFIRMED`. |

---

## 2. Configured PPG Parameters (`PPGConfig.kt:276-313`, `phase2_ppg.yaml`)

- `processingMode`: `causal_live`
- `filters`: `order = 4`, `bandLowHz = 0.5`, `bandHighHz = 4.0`
- `timing`: `gapRelFactor = 3.0`, `gapAbsFloorS = 0.10`, `minSegmentDurationS = 10.0`, `maxIntervalDeviationRatio = 0.25`
- `missingData`: `maxMissingFraction = 0.10`, `maxContiguousMissingS = 0.50`
- `artifact`: `windowS = 1.0`, `factor = 3.0`
- `quality`: `flatlineStd = 1.0e-9`, `maxClippedFraction = 0.02`, `minClippedRunSamples = 4`, `maxArtifactFraction = 0.25`, `minQualityScore = 0.35`, `fairMinScore = 0.55`, `goodMinScore = 0.75`, `noiseFlatnessThreshold = 0.50`, `noiseFlatnessCeiling = 0.80`
- `estimation`: `minBpm = 40.0`, `maxBpm = 200.0`, `minIntervalCount = 3`, `maxIntervalCv = 0.20`, `staleAfterS = 5.0`, `minProminenceRatio = 0.25`, `minHeightRatio = 0.20`, `polarity = "auto"`

---

## 3. Why PPG Can Report Signal Quality Yet Produce No BPM

Because no real PPG hardware export exists in the workspace, we distinguish the confirmed code pathways:

1. **Pathway 1 (`CONFIRMED` code mechanism, physical frequency `HYPOTHESIS`):** Camera delivers ~24–30 fps for `>= 10 s` -> `PPGPreprocessing` succeeds -> `PPGQuality` scores `GOOD`/`FAIR`/`POOR` (no pulsatility check!) -> `PPGEstimation` returns `NO_CONSISTENT_ESTIMATE` due to any combination of:
   - non-pulsatile / AE-attenuated / noisy Y-luma signal producing random or sparse peaks (`n_intervals < 3`, `tooLong > 0`, or `CV > 0.20`),
   - early finger-placement drift inflating `p95 - p5` or corrupting initial intervals in the cumulative full-session snapshot,
   - dicrotic/diastolic notch detection (`> 0.30 s` after systolic peak) creating alternating short/long intervals (`CV > 0.20`),
   - or `ESTIMATE_STALE` if peaks ceased in the last `5.0 s`.
2. **Pathway 2 (`CONFIRMED` code mechanism):** `PPGPreprocessing` produces segments, `PPGQuality` rejects all segments (`NOISE`, `SIGNAL_QUALITY`, `MOTION_ARTIFACT`, or `MISSING_SAMPLES`), returning `QualityCategory.UNUSABLE` with a **non-null `qualityScore`**. `MainActivity.renderQuality` still displays `"Unusable"` and `"0.xx"` while BPM shows `"—"`.
3. **Note on `IRREGULAR_SAMPLING` (`CONFIRMED`):** If Camera2 runs at 15 fps, 20 fps, 60 fps, or variable AE FPS outside `[24, 40] Hz`, `PPGPreprocessing` rejects with `IRREGULAR_SAMPLING` and `QualityCategory.UNRATED` (`qualityValue = "—"`). Thus, when the user observes a numeric/category quality score on PPG, the recording did pass segmentation (`n_processed_segments >= 1`), narrowing the immediate runtime cause to Pathway 1 or Pathway 2 — to be resolved definitively by inspecting one real PPG diagnostic `.zip` export.
