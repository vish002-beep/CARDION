# CARDION — Phase 2 PPG Signal Engine Architecture and Interface

**Status:** Phase 2 PPG work complete: separate input/configuration contracts,
timestamp-aware preprocessing and optical artifact handling, heuristic quality
assessment, experimental direct-waveform estimation, public engine facade,
synthetic benchmark, and independent tests are implemented.  
**Scope:** experimental, non-medical research software only.  
**Modality:** PPG (photoplethysmography), single-channel optical intensity. This
pipeline is independent of SCG; see `PHASE_2_SCG_ENGINE.md`.

> CARDION is an experimental research project, not a medical device. No output
> is a diagnosis, treatment recommendation, validated pulse/heartbeat detection,
> blood-pressure estimate, or clinical measurement.

## 1. Purpose and boundaries

The PPG pipeline shares only the modality-neutral `EngineResult` contract and
generic DSP/spectral helpers with SCG. It has its own input metadata and units,
configuration sections and digest, optical-specific preprocessing/artifact
rules, quality penalties and gates, direct waveform peak detector/polarity
policy, validation, diagnostics, and synthetic benchmark. SCG accelerometer
motion assumptions, PCA-axis envelope detection, filter bands, and thresholds
are not reused for PPG.

Design rules carried through the pipeline:

1. Preserve recorded timestamps exactly; never assume uniform sampling when
   timestamps exist.
2. Treat timestamp gaps, irregular-interval boundaries, missing slots, and
   explicit sensor interruptions explicitly; never interpolate or bridge them.
3. Keep input validation, preprocessing/artifact handling, quality assessment,
   and estimation logically separate.
4. Separate causal live-compatible processing from offline zero-phase research
   processing in config, stage results, and final result.
5. Every result is either an explicitly experimental estimate with heuristic
   quality and diagnostics, or explicitly unavailable with a reason code.
6. No blood-pressure estimation, clinical validation, Android/UI work, network
   dependency, or ML. Optional ML remains gated on suitable approved labelled
   data, which is not present in this workspace.

## 2. Public modules

```text
python/cardion_research/
├── engine_contracts.py       # shared modality-neutral EngineResult/enums
└── ppg/
    ├── __init__.py           # public exports
    ├── inputs.py             # PPGInput, PPGMetadata, PPGInterruption, PPGInputError
    ├── config.py             # PPGConfig dataclasses, YAML loader, config digest
    ├── preprocessing.py      # timestamp-aware segmentation, rail/artifact handling, filtering
    ├── quality.py            # heuristic PPG quality score/category and global gates
    ├── estimation.py         # direct filtered-waveform peaks, polarity, experimental rate
    ├── engine.py             # PPGEngine public orchestration facade -> EngineResult
    └── benchmark.py          # deterministic synthetic PPG benchmark and CLI

python/configs/
└── phase2_ppg.yaml           # explicit exploratory PPG configuration

python/tests/
├── test_ppg_input.py         # validation and preservation tests
├── test_ppg_config.py        # loader, digest, invalid/duplicate config tests
├── test_ppg_preprocessing.py # segmentation, saturation, artifact, filtering tests
├── test_ppg_quality.py       # heuristic quality/gate tests
├── test_ppg_estimation.py    # synthetic estimation/polarity/staleness tests
├── test_ppg_engine.py        # facade/contract integration tests
└── test_phase2_benchmarks.py # SCG and PPG synthetic benchmark-runner tests

documentation/
├── PHASE_2_SCG_ENGINE.md     # independent SCG pipeline record
└── PHASE_2_PPG_ENGINE.md     # this architecture/interface record
```

Public call shape:

```python
config = load_ppg_config(path, processing_mode="causal_live")  # or "offline_zero_phase"
result: EngineResult = PPGEngine(config).process(ppg_input, now_s=None)
```

The synthetic benchmark is invoked with `run_ppg_synthetic_benchmark(config)` or
`python -m cardion_research.ppg.benchmark`.

## 3. PPG input contract (`cardion_research.ppg.inputs`)

### 3.1 Signal and metadata

- `signal` is a single scalar optical-intensity time series, shape `(n,)`.
  Declared units must be explicitly `"counts"` (arbitrary sensor counts) or
  `"normalized"` (dimensionless normalized optical intensity); no unit is
  assumed implicitly.
- `PPGMetadata` requires `signal_units` and finite positive
  `nominal_sampling_rate_hz`; optional non-empty strings are `channel` (for
  example `"green"`/`"red"`), `sensor_name`, `platform`, `session_id`,
  `recording_id`, `subject_id`, and `notes`. The channel is caller metadata,
  never inferred or selected by the container.
- `timestamps_s` has shape `(n,)`, is finite and strictly increasing, and keeps
  its supplied clock origin and actual spacing. Irregular spacing and gaps are
  valid input and are not resampled/regularized.
- Empty input (`n = 0`) and single-sample input (zero span) are structurally
  valid; all-missing input is also structurally valid. The engine decides
  unavailability with an explicit reason.
- All arrays are copied to `float64`/`bool`, exposed read-only, and the caller's
  original arrays are never mutated.

### 3.2 Validation and errors

Invalid input raises `PPGInputError` (a `ValueError`) with a stable `.code`:

| Code | Meaning |
|---|---|
| `invalid_metadata` | Bad metadata type, unsupported units, non-positive/non-finite nominal rate, or invalid optional string. |
| `invalid_timestamps` | Timestamps not a real 1-D numeric array. |
| `non_finite_timestamps` | Any timestamp is NaN/infinite. |
| `non_monotonic_timestamps` | Timestamps decrease. |
| `duplicate_timestamps` | Two samples share one timestamp. |
| `invalid_signal_shape` | Signal is not a real 1-D numeric array. |
| `shape_mismatch` | Signal length differs from timestamps length. |
| `non_finite_signal` | Non-finite signal value outside `missing_mask`. |
| `invalid_missing_mask` | Mask is not a shape-`(n,)` boolean array. |
| `invalid_interruption` | Invalid bounds/reason, wrong type, or interruptions not ordered/non-overlapping. |

### 3.3 Missing samples and interruptions

- `missing_mask` is optional shape-`(n,)` boolean; `True` marks a missing/unusable
  sample slot. It normalizes to all-`False` when omitted.
- Masked slots remain in place with values preserved unchanged; masked values
  may be finite or non-finite and are never filled or interpolated. Non-finite
  values outside the mask are rejected.
- `PPGInterruption(start_time_s, stop_time_s, reason)` records a closed explicit
  interruption interval on the same seconds clock as timestamps. Bounds must be
  finite with `stop_time_s > start_time_s`, `reason` non-empty, and intervals
  ordered/non-overlapping. Interruptions are metadata, never data to fill.

## 4. Result contract (`cardion_research.engine_contracts`)

The shared modality-neutral result contract is `EngineResult`, with stable JSON
field names (`schema_version="1.0"`):

`schema_version`, `modality` (`"ppg"`), `processing_mode` (`"causal_live"` or
`"offline_zero_phase"`), `experimental_only` (always `true`),
`estimate_status` (`"experimental_estimate"` or `"unavailable"`),
`heart_rate_bpm` (finite positive experimental estimate or `null`),
`quality_category` (`good`/`fair`/`poor`/`unusable`/`unrated`), `quality_score`
(unitless `[0, 1]`, higher better; `null` exactly when `unrated`),
`measurement_timestamp_s` (recorded timestamp or `null`; never synthesized from
a sample index), `analyzed_duration_s`, `analyzed_sample_count`, `reason_code`,
and `diagnostics` (JSON-serializable string-key mapping).

Invariants: estimates require finite positive positive `heart_rate_bpm`, finite
`measurement_timestamp_s`, rated quality with score in `[0, 1]`, positive
analyzed duration/samples, and no reason code. Unavailable results require
`heart_rate_bpm=None` and a non-`None` reason code. The contract has no
blood-pressure field or clinical classification. Stable reason values include
`insufficient_data`, `missing_samples`, `irregular_sampling`,
`gap_or_interruption`, `saturation`, `flatline`, `noise`, `motion_artifact`,
`signal_quality`, `no_consistent_estimate`, `estimate_stale`,
`unsupported_configuration`, and `processing_error`.

## 5. PPG configuration (`phase2_ppg.yaml` / `load_ppg_config`)

Every value is an explicitly documented **exploratory PPG heuristic**, not a
validated criterion; none is tuned on labelled PPG data because no local PPG
reference dataset/labels exist. The loader rejects missing/invalid sections,
unknown keys, duplicate YAML keys, wrong types, and invalid ranges with
`PPGConfigError`. The resolved mode and every field enter a SHA-256 config
digest recorded in every result. Allowed ignored documentation keys are
`rationale`, `notes`, `description`, and `comment`.

| Section | Fields (YAML defaults) | Purpose |
|---|---|---|
| `processing` | `mode: causal_live` | Explicit live causal vs offline zero-phase mode; loader accepts explicit override. |
| `filters` | `order: 4`, `band_low_hz: 0.5`, `band_high_hz: 4.0` | PPG-specific optical band-pass design per retained gap-free run; validated against declared nominal rate in preprocessing. |
| `timing` | `gap_rel_factor: 3.0`, `gap_abs_floor_s: 0.10`, `min_segment_duration_s: 10.0`, `max_interval_deviation_ratio: 0.25` | Gap threshold `max(gap_rel_factor / nominal_fs, gap_abs_floor_s)`, irregular-interval split tolerance, minimum eligible duration. Actual times come from recorded timestamps. |
| `missing_data` | `max_missing_fraction: 0.10`, `max_contiguous_missing_s: 0.50` | Explicit global missing-data limits recorded by preprocessing and enforced by quality. |
| `artifact` | `window_s: 1.0`, `factor: 3.0` | Exploratory optical artifact proxy: causal trailing rolling RMS of absolute first difference vs segment median. |
| `quality` | `flatline_std: 1e-9`, `max_clipped_fraction: 0.02`, `min_clipped_run_samples: 4`, `max_artifact_fraction: 0.25`, `min_quality_score: 0.35`, `fair_min_score: 0.55`, `good_min_score: 0.75`, `noise_flatness_threshold: 0.50`, `noise_flatness_ceiling: 0.80` | Preprocessing flatline/rail-saturation fields, global artifact-rejection gate, score category bands, and spectral-flatness noise score thresholds. |
| `estimation` | `min_bpm: 40.0`, `max_bpm: 200.0`, `min_interval_count: 3`, `max_interval_cv: 0.20`, `stale_after_s: 5.0`, `min_prominence_ratio: 0.25`, `min_height_ratio: 0.20`, `polarity: auto` | Experimental rate bounds/evidence/consistency/stale timeout and direct waveform peak thresholds/polarity policy (`auto`/`positive`/`negative`). |

## 6. Stage architecture

Processing order is `input_validation -> preprocessing -> quality_assessment ->
estimation -> result_contract`. Each stage has explicit typed inputs/outputs
and is independently testable; no stage fills missing samples or carries filter
state across a gap/interruption.

### 6.1 Preprocessing and optical artifact handling

Interface:

```python
result: PPGPreprocessResult = preprocess_ppg(data: PPGInput, config: PPGConfig)
```

`PPGPreprocessResult` records `processing_mode`, `config_digest`, retained
`segments`, `skipped_segments`, `diagnostics`, and
`failure_reason`/`failure_detail`. `failure_reason` is `None` exactly when at
least one retained segment exists; otherwise a stable `UnavailableReason` and
non-empty detail explain unavailability. Each `PPGPreprocessedSegment` stores
half-open original indices (`start_sample`, `stop_sample`), original recorded
`timestamps_s`, single filtered `signal`, recorded-span `duration_s`,
`filter_mode`, and read-only `measurements`. `PPGSkippedSegment` stores indices,
reason, duration, and reason-specific diagnostics. All arrays are read-only and
input data is never mutated.

Rules:

1. **Validity and segmentation.** Samples inside `missing_mask` or inside any
   closed explicit interruption are invalid; valid spans split at invalid
   samples, gap boundaries (`dt > gap_threshold`), irregular-interval
   boundaries (`|dt - nominal_dt| > max_interval_deviation_ratio * nominal_dt`),
   and interruption boundaries between otherwise valid adjacent samples.
   Recorded timestamps determine all durations/order.
2. **Minimum duration.** Base candidates shorter than `min_segment_duration_s`
   are skipped as `too_short` with span/duration retained.
3. **Flatline.** Candidate raw `std < quality.flatline_std` is skipped as
   `flatline` with measured std/threshold.
4. **Rail saturation.** Identical-value runs at the candidate's observed
   minimum or maximum rail of length at least `min_clipped_run_samples` count as
   rail-clipped samples. If clipped count is nonzero and clipped fraction
   exceeds `quality.max_clipped_fraction`, the candidate is skipped as
   `saturation`. Ordinary rounded optical pulse peaks shorter than the run
   requirement are not counted.
5. **Optical artifact proxy.** A causal trailing rolling RMS of the absolute
   first difference (first value prepended to difference, window length
   `round(window_s * nominal_fs)` capped to candidate length) is compared with
   `artifact.factor * median(rms)`; samples above threshold are rejected. The
   remaining below-threshold runs are treated as independent candidates; each
   must meet `min_segment_duration_s` or is skipped as
   `too_short_after_artifact_rejection`. If no run remains, the base candidate
   is skipped as `artifact`. Artifact rejection never bridges the rejected
   region. The signal `failure_reason` is `motion_artifact` when no
   artifact-free eligible run remains.
6. **Filtering.** Each retained run subtracts its own first recorded sample
   (baseline/DC anchor, no synthesized values), then is band-pass filtered
   independently using a Butterworth SOS design at the declared nominal rate.
   In `causal_live`, only causal filtering is used. In `offline_zero_phase`,
   zero-phase filtering is used within the run; short signals fall back to
   causal filtering and the run reports
   `filter_mode="causal_fallback_short_signal"`. State/samples are never shared
   across runs, gaps, missing spans, or interruptions.
7. **Diagnostics.** Preprocessing records input/valid/missing/interrupted counts
   and fractions, missing run samples/span and whether configured limits were
   exceeded, gap/irregular/interruption boundary counts and gap threshold,
   artifact-rejected counts/fraction, processed/skipped segment and sample
   counts, processed duration sum, skip reason counts, and per-run measurements
   (sample count, median sampling rate, maximum interval deviation ratio, raw
   std/flatline threshold, clipping measurements, artifact fraction/threshold/
   window/factor, filter mode, baseline anchor). Diagnostic measurement
   availability does not imply clinical validity.

Explicit no-segment reasons: `insufficient_data` (empty or no eligible span),
`missing_samples` (all input marked missing or no valid samples remain after
excluding missing/interrupted), `gap_or_interruption` (gaps/interruptions prevent
minimum duration, or all non-missing samples are interrupted),
`irregular_sampling` (irregular boundaries prevent minimum duration),
`flatline`, `saturation`, `motion_artifact` (artifact rejection removed all
eligible runs), and `unsupported_configuration` (filter design fails for the
declared nominal rate). The function validates input/config types.

### 6.2 Heuristic quality assessment

Interface:

```python
quality: PPGQualityResult = assess_ppg_quality(preprocessed: PPGPreprocessResult, config: PPGConfig)
```

The function validates types and processing-mode consistency, reads the
preprocessing nominal sampling-rate diagnostic, is deterministic and side-effect
free, and does not modify samples. Each preprocessed segment receives a
0-based-indexed `PPGSegmentQuality` with unitless score in `[0, 1]`, category,
optional rejection reason, and metrics.

Per-segment score:

- `artifact_score = max(0, 1 - clipping_penalty - artifact_penalty - irregularity_penalty)`
  where:
  - `clipping_penalty = 0.25 * clip(clipped_fraction / max_clipped_fraction, 0, 1)`;
    clipped fraction is treated as zero if preprocessing `clipped_count <
    min_clipped_run_samples`;
  - `artifact_penalty = 0.25 * clip(artifact_fraction_in_base /
    max_artifact_fraction, 0, 1)`;
  - `irregularity_penalty = 0.15 * clip(max_interval_deviation_ratio /
    timing.max_interval_deviation_ratio, 0, 1)`.
- `noise_score` uses Welch spectral flatness (geometric/arithmetic mean of
  positive PSD bins in the PPG filter band) of the mean-centered filtered
  signal: 1.0 at/below `noise_flatness_threshold`, linearly down to 0.0 at/above
  `noise_flatness_ceiling`; if flatness is unavailable (too few samples/bins or
  degenerate signal), `noise_score=1.0` with
  `noise_flatness_available=False`.
- `quality_score = clip(artifact_score * noise_score, 0, 1)`.
- Category bands from config defaults: `good` >= 0.75, `fair` >= 0.55, `poor`
  >= 0.35, otherwise `unusable`. An unusable segment's rejection reason is
  `noise` if noise loss is at least artifact loss and positive, else
  `signal_quality`.

Result-level global gates from preprocessing diagnostics:

- `missing_fraction_exceeded` or `contiguous_missing_span_exceeded` →
  `global_missing_rejection`, reason `missing_samples`;
- `artifact_rejected_fraction > quality.max_artifact_fraction` →
  `global_artifact_rejection`, reason `motion_artifact` (missing gate wins if
  both trigger).

A triggering gate withholds all segments (`usable_segment_indices=()`,
aggregate category `unusable`) while retaining a transparent duration-weighted
quality score and reason. With no preprocessed segments, quality is `unrated`,
`quality_score=None`, and preprocessing's failure reason is copied. With usable
segments, aggregate score is duration-weighted over usable segments only
(`reason_code=None`), analyzed duration/sample counts sum only usable segments,
and aggregate category is not `unusable`. Diagnostics expose thresholds, gate
flags, artifact fraction, per-segment quality/metrics, usable/rejected indices,
and copied preprocessing diagnostics. This is synthetic-only heuristic
verification, not pulse-presence or clinical grading.

### 6.3 Experimental direct-waveform estimation

Interface:

```python
estimate: PPGEstimationResult = estimate_ppg(
    preprocessed: PPGPreprocessResult,
    quality: PPGQualityResult,
    config: PPGConfig,
    *,
    now_s: float | None = None,
)
```

The stage validates types, processing-mode consistency across preprocessing,
quality and config, finite non-bool `now_s` if provided, and preprocessing
nominal sampling-rate diagnostics. Only quality-usable segments participate,
sorted by original start sample.

For each usable segment:

1. Mean-center the filtered single-channel optical signal.
2. Determine polarity: `positive` uses sign `+1`; `negative` uses `-1`; `auto`
   uses the segment's own skewness (`mean((centered/std)^3)` when `std > 0`) with
   `+1` if skewness >= 0 else `-1`, then multiplies the centered signal by the
   sign. The setting, chosen sign, skewness, and robust amplitude span are
   recorded per segment.
3. Compute robust amplitude span `scale = p95 - p5` of the centered/oriented
   signal. When scale is finite positive and at least 3 samples exist, detect
   peaks with `scipy.signal.find_peaks` using:
   - `distance = max(1, round((60 / max_bpm) * nominal_fs))` samples
     (refractory based on configured fastest accepted rate and nominal rate),
   - `prominence = min_prominence_ratio * scale`,
   - `height = median(oriented_signal) + min_height_ratio * scale`.
4. Convert detected peak sample indices to candidate times using the segment's
   **recorded** `timestamps_s` (never index/nominal rate substitution).

Intervals are formed only between consecutive candidates within the same
segment; no interval ever crosses a gap, missing span, or interruption
(`n_cross_gap_intervals=0`). An experimental estimate is produced only if:

- total candidate intervals >= `min_interval_count`;
- all intervals are finite and positive;
- every interval is within `[60/max_bpm, 60/min_bpm]` (with tiny numeric
  tolerance);
- interval coefficient of variation `std/mean` is finite and `<= max_interval_cv`;
- candidate rate `60 / median_interval` lies within `[min_bpm, max_bpm]`;
- when `now_s` is supplied, `age = now_s - last_candidate_timestamp` does not
  exceed `stale_after_s`.

Otherwise the result is `unavailable`, `heart_rate_bpm=None`, with reason
`no_consistent_estimate` (or `estimate_stale` for stale live values, or the
upstream quality/unrated/preprocessing reason when no quality-usable segment
exists) and an `unavailable_detail`. `measurement_timestamp_s` is the last
candidate's recorded timestamp, or `null` when no estimate/candidate is
available; analyzed duration/sample counts cover usable segments (or are zero
when none are usable). `experimental_only` is always `True`. Diagnostics expose
candidate times per segment, detector description, polarity/skewness/scale/
thresholds/distance, interval counts/mean/median/CV/bounds/out-of-range counts,
stale evaluation/age/flags, and quality/upstream reason. This is not validated
pulse detection or clinical measurement.

### 6.4 Public engine facade

```python
engine = PPGEngine(config)
result: EngineResult = engine.process(data: PPGInput, *, now_s: float | None = None)
```

`PPGEngine(config)` validates config type and exposes `.config`. `.process`
validates input type and finite non-bool `now_s`, runs preprocessing, quality,
and estimation in order, and returns the shared `EngineResult` with
`modality="ppg"`. Unexpected exceptions are caught defensively and returned as
`unavailable` with `reason_code=processing_error`, error type/message, stages
completed, and config/input diagnostics. Results include stage order/completed
stages, config digest, mode, experimental marker, input diagnostics (counts,
span, units, channel, metadata IDs/notes, interruptions), preprocessing
segments/skips/diagnostics, quality diagnostics, and estimation diagnostics.
Estimate status, heart rate, quality category/score, recorded measurement
timestamp, analyzed duration/samples, and reason code are mapped from the
estimation stage under the shared contract invariants.

### 6.5 Synthetic benchmark

`run_ppg_synthetic_benchmark(config)` (CLI `python -m
cardion_research.ppg.benchmark`) runs 10 deterministic constructed optical-signal
cases and returns JSON-serializable software outcomes/timings explicitly marked
`clinical_accuracy_evaluated=False`, `labels_available=False`, and synthetic-only
/no-clinical-accuracy wording. Constructed pulse generator parameters are not
labelled reference measurements.

Cases: clean regular 72 bpm, inverted polarity 72 bpm, timestamp-gap two
segments, explicit interruption, clean waveform plus optical artifact burst,
white noise, flatline, rail saturation, missing burst, and short recording. On
the default config (synthetic observations only, not accuracy evidence): clean/
inverted/gapped/interrupted/artifact cases produce experimental estimates near
the constructed rate with recorded quality categories (artifact burst lowers
quality score without global rejection); white noise yields `noise`/unusable;
flatline yields `flatline`/unrated; rail saturation yields `saturation`/unrated;
missing burst exceeds configured global missing limits and yields
`missing_samples`/unusable; short recording yields `insufficient_data`/unrated.
Runtime values are single-run observational wall-clock numbers, not
determinism claims.

## 7. Kotlin integration notes

- Mirror plain nullable data classes/records and string enum values exactly as
  documented in the shared result contract.
- Preserve recorded sensor timestamps in seconds, explicit boolean missing
  masks, explicit channel/units metadata, and interruption intervals; do not
  synthesize uniform sample times or fill missing optical samples.
- Keep `processingMode` in config and result; use `causal_live` for streaming
  and do not implicitly fall back to offline zero-phase filtering.
- Mirror `experimentalOnly=true`, quality category/score, unavailable reason
  codes, and structured diagnostics rather than showing a bare estimated number.
- Keep PPG configuration and thresholds separate from SCG; do not copy SCG
  accelerometer motion or PCA-peak parameters into the optical pipeline.
- Mirror segment boundaries/indices/timestamps and filter mode diagnostics for
  traceability; no blood-pressure or diagnostic field exists.

## 8. Test coverage

Independent PPG tests use synthetic arrays only and cover valid inputs, empty
and single-sample inputs, missing slots/all-missing, monotonic/gap/irregular
timestamps, explicit interruptions, flatline, rail saturation, ordinary pulse
peaks not misclassified as rail clipping, motion/artifact bursts/all-artifact,
noise, short/minimum-duration boundaries, invalid metadata/config (including
duplicate YAML keys and unsupported bands), processing-mode separation,
processing-mode diagnostic mismatch validation, read-only array/result
invariants, JSON serialization, polarity auto/forced, gapped/interrupted
segments never forming cross-gap intervals, insufficient/inconsistent/out-of-
bounds interval handling, stale `now_s` gating, defensive engine error
handling, and benchmark report shape/types.

## 9. Limitations and status

- All PPG verification is synthetic/constructed software testing. No local PPG
  dataset or reference pulse labels exist; real-data accuracy, pulse-detection
  validity, and clinical utility are unestablished and not claimed.
- Thresholds and penalty weights are exploratory heuristics, not tuned criteria.
- The single-channel input cannot distinguish cardiac optical pulsation from
  ambient light, perfusion changes, contact-pressure artifacts, or sensor
  noise by itself. The artifact proxy (trailing RMS of absolute first difference
  relative to the segment median) can miss slow/sustained motion, fail when the
  whole segment is contaminated, or react to sharp genuine transients; rail
  clipping counts only exact extreme-value runs and can miss gradual clipping.
- Per-run first-sample anchoring removes a constant DC baseline but is not a
  full detrending method; causal filtering retains startup transients and no
  edge trimming is performed. Recorded timestamps drive segmentation and
  intervals, and irregular intervals beyond tolerance split segments rather than
  being resampled; no interpolation is used.
- Peak detection uses a single filtered waveform, skewness-based polarity
  heuristics, percentile amplitude scaling, and a fixed nominal-sample
  refractory. Dicrotic notches, harmonics, noise, or inverted/distorted
  morphology can cause false/missed candidates; automatic polarity can be wrong
  if skewness does not reflect true pulse polarity. Candidate interval CV and
  median rate rules are simple consistency heuristics, not arrhythmia-aware
  analysis, and reject evidence aggressively when any interval is out of bounds.
- Quality scoring can withhold otherwise usable data via global missing/artifact
  gates, and spectral flatness may be unavailable for short/degenerate segments;
  it does not validate pulse presence. Staleness is checked only when the caller
  supplies `now_s`.
- No blood-pressure estimation, medical validation, Android UI/dependency
  changes, network requirement, or ML was added. Phase 1 and protected
  research/artefact paths were not modified.

## 10. Completion status

The independent PPG pipeline (input/config contracts, preprocessing/artifact
handling, quality, experimental estimation, public facade, synthetic benchmark,
tests, and documentation) is implemented and verified with synthetic data only.
Future work remains gated on appropriate approved labelled PPG data and
validation; until then the DSP baseline is retained and no clinical or accuracy
claims are made.
