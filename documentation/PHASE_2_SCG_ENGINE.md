# CARDION — Phase 2 SCG Engine Architecture and Interface

**Status:** Phase 2 SCG work (Tasks 2–6) complete: input/result contracts, explicit configuration, preprocessing and artifact handling, heuristic quality assessment, experimental estimation, public engine facade, and synthetic benchmark are implemented and tested.  
**Scope:** experimental, non-medical research software only.  
**Modality:** SCG (seismocardiography). PPG is documented separately in `PHASE_2_PPG_ENGINE.md` and remains an independent pipeline.

> CARDION is an experimental research project, not a medical device. No output
> is a diagnosis, treatment recommendation, validated heartbeat detection, or
> clinical measurement.

## 1. Purpose and boundaries

The SCG pipeline is kept separate from PPG. Shared code is limited to the
modality-neutral result contract (`engine_contracts.py`) and generic numeric,
filter, and spectral utilities. SCG-specific filter bands, motion thresholds,
candidate-detection rules, and consistency checks are never applied to PPG.

Design rules:

1. Preserve recorded timestamps exactly; never assume uniform sampling when
   timestamps exist.
2. Treat gaps, missing samples, and sensor interruptions explicitly; never
   interpolate across a gap or join discontinuous recordings.
3. Keep acquisition/input validation, preprocessing, quality assessment, and
   estimation logically separate.
4. Distinguish causal, live-compatible processing from offline zero-phase
   research processing in configuration and results.
5. Every result is either an explicitly experimental estimate with quality and
   diagnostics, or explicitly unavailable with a reason code.
6. No blood-pressure estimation, Android UI/SDK work, network requirement, or
   ML in Phase 2.

## 2. Public modules

```text
python/cardion_research/
├── engine_contracts.py       # modality-neutral EngineResult, enums, serialization contract
└── scg/
    ├── __init__.py           # public exports
    ├── inputs.py             # SCGInput, SCGMetadata, SensorInterruption, validation errors
    ├── config.py             # SCGConfig dataclasses, YAML loader, config digest
    ├── preprocessing.py      # timestamp-aware segmentation, artifact handling, filtering
    ├── quality.py            # heuristic quality score/category, rejection reasons, global gates
    ├── estimation.py         # candidate-event detection, consistency checks, experimental rate
    ├── engine.py             # SCGEngine public orchestration facade -> EngineResult
    └── benchmark.py          # deterministic synthetic benchmark and CLI

python/configs/
└── phase2_scg.yaml           # explicit exploratory SCG configuration

python/tests/
├── test_engine_contracts.py  # shared result-contract invariant/serialization tests
├── test_scg_input.py         # input validation and preservation tests
├── test_scg_config.py        # loader, digest, and invalid-config tests
├── test_scg_preprocessing.py # Task 3 synthetic preprocessing/artifact tests
├── test_scg_quality.py       # Task 4 synthetic quality/gate tests
├── test_scg_estimation.py    # Task 5 synthetic estimation/staleness tests
├── test_scg_engine.py        # Task 6 facade/contract integration tests
└── test_phase2_benchmarks.py # SCG and PPG synthetic benchmark-runner tests

documentation/
├── PHASE_2_SCG_ENGINE.md     # this architecture/interface record
└── PHASE_2_PPG_ENGINE.md     # independent PPG pipeline record
```

Public call shape:

```python
config = load_scg_config(path, processing_mode="causal_live")  # or "offline_zero_phase"
result: EngineResult = SCGEngine(config).process(scg_input, now_s=None)
```

The synthetic benchmark is invoked with
`run_scg_synthetic_benchmark(config)` or `python -m
cardion_research.scg.benchmark`.

## 3. SCG input contract (`cardion_research.scg.inputs`)

### 3.1 Units and coordinates

- `x`, `y`, `z` are linear acceleration axes in the unit declared by
  `SCGMetadata.acceleration_units`: either `"m/s^2"` or `"g"`.
- No unit is assumed implicitly; the caller must declare it.
- The contract does not rotate, calibrate, or select axes and does not assert
  that an axis is aligned with a cardiac vector.
- If units are uncertain (as with an undocumented upstream dataset), that
  uncertainty must remain in metadata notes/diagnostics rather than being
  represented as a verified measurement.

### 3.2 Validation

`SCGInput` copies its arrays, converts them to `float64` (axes and timestamps)
or `bool` (mask), and exposes them as read-only arrays. Validation failures
raise `SCGInputError` with a stable machine-readable `.code`:

| Code | Meaning |
|---|---|
| `invalid_metadata` | Missing/invalid metadata, unsupported units, non-positive or non-finite nominal rate, empty optional string, or wrong metadata type. |
| `invalid_timestamps` | Timestamps are not a real 1-D numeric array. |
| `non_finite_timestamps` | Any timestamp is NaN or infinite. |
| `non_monotonic_timestamps` | Timestamps decrease. |
| `duplicate_timestamps` | Two samples share a timestamp. |
| `invalid_signal_shape` | Axis is not a real 1-D numeric array. |
| `shape_mismatch` | An axis length differs from the timestamp length. |
| `non_finite_signal` | A non-finite axis value is present where `missing_mask` is `False`. |
| `invalid_missing_mask` | Mask is not a 1-D boolean array of length `n`. |
| `invalid_interruption` | Interruption bounds/reason invalid, or intervals are unsorted/overlapping. |
| `invalid_channel` | Unknown axis requested from `SCGInput.axis()`. |

No implicit magnitude or derived axis is synthesized by the input contract.

### 3.3 Timestamps, gaps, and empty input

- `timestamps_s` has shape `(n,)`, is finite and strictly increasing, and keeps
  its supplied clock origin and actual spacing. Irregular spacing and large
  discontinuities are valid input and are not resampled or regularized by this
  container.
- Empty arrays (`n = 0`) are structurally valid. A one-sample input is
  structurally valid and has `time_span_s == 0.0`.
- `time_span_s` is always last minus first recorded timestamp, never
  `(n - 1) / nominal_rate`.

### 3.4 Missing samples

- `missing_mask` is an optional shape-`(n,)` boolean array; `True` marks a
  missing/unusable sample slot. It is normalized to an all-`False` array when
  omitted.
- Masked slots remain in place; values there may be finite garbage or
  non-finite placeholders and are preserved unchanged. The input contract never
  fills or interpolates them.
- Non-finite values are rejected outside the mask, forcing missing data to be
  explicit.
- All-missing input is structurally accepted; preprocessing/quality stages
  return unavailable with an explicit reason.

### 3.5 Sensor interruptions

`SensorInterruption(start_time_s, stop_time_s, reason)` records an explicit
interruption interval on the same seconds clock as the input timestamps.
Bounds must be finite with `stop_time_s > start_time_s`, `reason` must be
non-empty, and interruptions must be supplied in ordered, non-overlapping
order. Preprocessing processes only gap-free, interruption-free segments and
never bridges an interruption.

## 4. Result contract (`cardion_research.engine_contracts`)

`EngineResult` is shared by SCG and PPG and has explicit fields for modality,
processing mode, estimate status, experimental heart rate, heuristic quality,
measurement timestamp, analyzed duration/samples, reason code, diagnostics,
schema version, and the mandatory `experimental_only=True` marker.

### 4.1 Stable field names and serialization

`EngineResult.to_dict()` emits the following fields with string enum values:

| Field | Type / meaning |
|---|---|
| `schema_version` | Result contract version, currently `"1.0"`. |
| `modality` | `"scg"` or `"ppg"`. |
| `processing_mode` | `"causal_live"` or `"offline_zero_phase"`. |
| `experimental_only` | Always `True`; cannot be set to `False`. |
| `estimate_status` | `"experimental_estimate"` or `"unavailable"`. |
| `heart_rate_bpm` | Finite positive experimental estimate in beats/min, or `null`. Never a validated/clinical measurement. |
| `quality_category` | `"good"`, `"fair"`, `"poor"`, `"unusable"`, or `"unrated"`. |
| `quality_score` | Unitless heuristic score in `[0, 1]`, larger is better; present exactly when category is not `"unrated"`. |
| `measurement_timestamp_s` | Recorded measurement timestamp on the input clock, or `null`; never synthesized from a sample index. |
| `analyzed_duration_s` | Sum of elapsed recorded-timestamp spans of analyzed gap-free segments, seconds. |
| `analyzed_sample_count` | Number of analyzed samples. |
| `reason_code` | Stable unavailable reason or `null`; required for unavailable and forbidden for an estimate. |
| `diagnostics` | JSON-serializable mapping with string keys containing stage measurements/notes. |

### 4.2 Invariants

- `experimental_only` is always `True`.
- An `experimental_estimate` requires a finite positive `heart_rate_bpm`, a
  finite `measurement_timestamp_s`, a rated quality category with a score in
  `[0, 1]`, positive analyzed duration and sample count, and `reason_code=None`.
- An `unavailable` result has `heart_rate_bpm=None` and a non-`None`
  `reason_code`. Its quality may be rated or unrated; unrated requires
  `quality_score=None` and a score is forbidden when unrated.
- `diagnostics` are copied into a read-only top-level mapping and serialized
  with enum values and numeric array/scalar conversions.
- The contract contains no blood-pressure field and no clinical classification
  field.

### 4.3 Unavailable reason codes

Stable values: `invalid_input`, `insufficient_data`, `missing_samples`,
`irregular_sampling`, `gap_or_interruption`, `saturation`, `flatline`,
`noise`, `motion_artifact`, `signal_quality`, `no_consistent_estimate`,
`estimate_stale`, `unsupported_configuration`, and `processing_error`.

## 5. Processing-mode separation

`ProcessingMode` is explicit in both configuration and result:

- **`causal_live`**: live-compatible; only causal operations are permitted, and
  zero-phase filtering must not be used. Any short-signal causal fallback is
  reported, not silently substituted.
- **`offline_zero_phase`**: offline research mode; zero-phase filtering is
  allowed within a gap-free segment, but never across a gap/interruption.

The YAML defaults to `causal_live`, and the loader accepts an explicit
`processing_mode` override. The resolved mode is part of the configuration
digest and is copied into every stage/result so causal and offline outputs
cannot be confused.

## 6. SCG configuration contract

`python/configs/phase2_scg.yaml` is loaded by `load_scg_config()`. Unknown keys,
missing sections/fields, duplicate YAML keys, and invalid values raise
`SCGConfigError`. Every resolved field is included in a stable SHA-256 digest.

| Section | Fields | Unit / range | Stage purpose |
|---|---|---|---|
| `processing` | `mode` | `causal_live` or `offline_zero_phase` | Distinguishes live-compatible from offline research processing. |
| `filters` | `order`, `band_low_hz`, `band_high_hz` | integer >= 1; Hz; high > low > 0 | SCG band-pass design used per independent segment; validated against the input nominal sampling rate in preprocessing. |
| `timing` | `gap_rel_factor`, `gap_abs_floor_s`, `min_segment_duration_s`, `max_interval_deviation_ratio` | positive; seconds; ratio in `(0, 1)` | Declares timestamp discontinuities, irregular-interval split boundaries, and minimum eligible segment duration. Actual intervals come from recorded timestamps. |
| `missing_data` | `max_missing_fraction`, `max_contiguous_missing_s` | fraction in `[0, 1]`; seconds >= 0 | Explicit missing-data limits recorded by preprocessing and enforced as quality's global missing-data gate. |
| `motion` | `window_s`, `factor` | seconds; positive | Exploratory accelerometer-only rolling-RMS motion proxy used to reject motion-dominated regions during preprocessing. |
| `quality` | `flatline_std`, `max_clipped_fraction`, `max_motion_fraction`, `min_quality_score`, `fair_min_score`, `good_min_score`, `noise_flatness_threshold`, `noise_flatness_ceiling` | positive; fractions/scores in `[0, 1]`; threshold <= ceiling | Preprocessing artifact fields (`flatline_std`, `max_clipped_fraction`); quality artifact penalties (`max_motion_fraction` and preprocessing clipping/motion/flatline measurements); score category bands; spectral-flatness noise score thresholds. |
| `estimation` | `min_bpm`, `max_bpm`, `min_interval_count`, `max_interval_cv`, `stale_after_s`, `smoothing_s`, `peak_k` | positive BPM; count; CV; seconds; seconds; positive | Experimental candidate-rate range, evidence/consistency limits, live stale timeout, and adaptive envelope-peak detector parameters. |

All values in the YAML are documented there as **exploratory heuristics**, not
validated criteria. They are not tuned against labelled SCG recordings because
no reference annotations are available in this workspace. Changing any field
changes the digest.

## 7. Stage architecture

Processing follows this order:

1. **Input validation** (`SCGInput`): explicit structure, units, mask, and
   interruption metadata.
2. **Preprocessing** (`scg/preprocessing.py`): split at recorded timestamp
   discontinuities, irregular-interval boundaries, missing slots, and explicit
   interruptions; never bridge segments; reject flatline/saturation candidates;
   filter each retained gap-free run according to the explicit
   `ProcessingMode`; emit artifact/diagnostic measurements.
3. **Quality assessment** (`scg/quality.py`): combine transparent signal and
   artifact expressions into a heuristic category/score and rejection reasons;
   apply global missing-data/motion gates. Quality does not assert presence of
   a heartbeat and does not itself produce a heart rate.
4. **Experimental estimation** (`scg/estimation.py`): detect candidate
   envelope events on PCA-dominant filtered motion, form within-segment
   intervals only, check evidence/consistency/range/staleness, and return
   `unavailable` with a reason whenever evidence is lacking.
5. **Public engine facade** (`scg/engine.py`): validate config/input, run the
   stages in order with recorded config digest, and return one `EngineResult`
   with stage diagnostics.

### 7.1 Preprocessing and artifact handling

Interface:

```python
result: SCGPreprocessResult = preprocess_scg(data: SCGInput, config: SCGConfig)
```

`SCGPreprocessResult` contains `processing_mode`, `config_digest`, retained
`segments`, `skipped_segments`, top-level `diagnostics`, and
`failure_reason`/`failure_detail`. `failure_reason` is `None` exactly when at
least one retained segment exists; when no segment is retained, a stable
`UnavailableReason` and non-empty detail explain why.

Each `SCGPreprocessedSegment` holds half-open original sample indices
(`start_sample`, `stop_sample`), the original recorded `timestamps_s`, filtered
`x`/`y`/`z` axes, `magnitude` (Euclidean norm of the filtered axes, not a
separately filtered raw magnitude), recorded `duration_s`, `filter_mode`, and
read-only `measurements`. All arrays are copied and marked read-only; the input
is never mutated.

Segmentation and artifact rules:

1. Samples are valid only when not marked in `missing_mask` and not inside any
   closed explicit `SensorInterruption` interval. Invalid samples are excluded,
   never filled, interpolated, or resampled.
2. Valid spans split into independent base segments at invalid samples, at
   timestamp intervals exceeding
   `max(gap_rel_factor / nominal_sampling_rate_hz, gap_abs_floor_s)`, at
   intervals deviating from the nominal interval by more than
   `max_interval_deviation_ratio`, and at interruption intervals between two
   otherwise valid adjacent samples. Durations and ordering always use recorded
   timestamps.
3. Base segments shorter than `timing.min_segment_duration_s` are skipped with
   reason `too_short`; their spans and recorded durations are retained in
   `skipped_segments`.
4. A candidate whose three axes all have standard deviation below
   `quality.flatline_std` is skipped as `flatline`. A single or two-axis
   flatline is retained and reported via `flatline_axes`.
5. A candidate with worst-axis clipping fraction above
   `quality.max_clipped_fraction` (and at least three samples at the extreme) is
   skipped as `saturation`.
6. Motion rejection uses the exploratory accelerometer-only rolling-RMS proxy
   in `qc.motion` on the candidate's raw samples, with
   `window_s = min(motion.window_s, (n_base - 1) / nominal_sampling_rate_hz)` and
   threshold `motion.factor * median(rms)`. Samples above threshold are rejected
   and the remaining runs are treated as independent candidates; each must meet
   `min_segment_duration_s` or is skipped as `too_short_after_artifact_rejection`.
   If no run remains, the candidate is skipped as `motion_artifact`.
7. Each retained run is filtered independently on its recorded span. In
   `causal_live`, only causal SOS Butterworth filtering is used. In
   `offline_zero_phase`, zero-phase filtering is used when the signal is long
   enough, with any short-signal causal fallback explicitly reported per segment
   as `causal_fallback_short_signal`. Filter state is never carried across a gap,
   boundary, missing span, or interruption.

Missing-data accounting records `missing_fraction`,
`max_missing_run_samples`, `max_missing_run_span_s`, and the booleans
`missing_fraction_exceeded` and `contiguous_missing_span_exceeded` against the
`missing_data` configuration. Preprocessing does not reject for those global
limits; quality assessment does. No interpolation is ever performed.

Explicit no-segment reasons from preprocessing: `insufficient_data` (empty
input or no contiguous valid span long enough), `missing_samples` (all samples
marked missing), `irregular_sampling` (irregular boundaries prevent a candidate
reaching minimum duration), `gap_or_interruption` (gaps or explicit
interruptions prevent a candidate reaching minimum duration, or all valid
samples are interrupted), `flatline`, `saturation`, and `motion_artifact`, plus
`unsupported_configuration` when the configured filter band cannot be designed
for the declared nominal sampling rate. Diagnostics report input counts,
missing/interruption fractions, gap/irregular/interruption boundary counts,
motion rejection counts/fraction, processed/skipped segment and sample counts,
processed duration sum, and per-reason skip counts.

### 7.2 Quality assessment (heuristic, synthetic-only verification)

Interface:

```python
quality: SCGQualityResult = assess_scg_quality(preprocessed: SCGPreprocessResult, config: SCGConfig)
```

The stage validates the type and processing-mode match of its inputs, is
deterministic and side-effect free, mutates no samples, and exposes per-segment
`SCGSegmentQuality` entries keyed by 0-based `segment_index`.

For each preprocessed segment, the heuristic score is

`quality_score = artifact_score * noise_score`, clipped to `[0, 1]`:

- `artifact_score = max(0, 1 - clipping_penalty - motion_penalty - irregularity_penalty - flatline_penalty)`
  where:
  - `clipping_penalty = 0.25 * clip(clipped_fraction / max_clipped_fraction, 0, 1)`;
    clipped fraction is treated as zero when preprocessing `clipped_count < 3`;
  - `motion_penalty = 0.25 * clip(motion_fraction_in_base / max_motion_fraction, 0, 1)`;
  - `irregularity_penalty = 0.15 * clip(max_interval_deviation_ratio / timing.max_interval_deviation_ratio, 0, 1)`;
  - `flatline_penalty = 0.30 * clip(number_of_flatline_axes / 3, 0, 1)`.
- `noise_score` derives from Welch spectral flatness (geometric mean /
  arithmetic mean of positive PSD bins in the filter band) of the filtered
  segment `magnitude`: 1.0 at/below `noise_flatness_threshold`, linearly
  decreasing to 0.0 at/above `noise_flatness_ceiling`. When flatness cannot be
  computed (e.g. too few samples/bins), `noise_score` is 1.0 and
  `noise_flatness_available` is `False`.

Category bands (exploratory defaults): `good` >= 0.75, `fair` >= 0.55,
`poor` >= 0.35, otherwise `unusable`. Per-segment unusable rejection reasons
are `noise` when the noise loss dominates nonzero artifact loss, otherwise
`signal_quality` (or `noise` when only noise causes loss).

Two result-level global gates are evaluated from preprocessing diagnostics:

- missing-data gate: either `missing_fraction_exceeded` or
  `contiguous_missing_span_exceeded` → `global_missing_rejection` and reason
  `missing_samples`;
- motion gate: `motion_rejected_fraction > quality.max_motion_fraction` →
  `global_motion_rejection` and reason `motion_artifact` (missing gate takes
  precedence if both trigger).

When a global gate triggers, all segments are withheld
(`usable_segment_indices=()`, aggregate category `unusable`) even if
per-segment scores are high; aggregate `quality_score` is still computed as the
duration-weighted score over preprocessed segments and reported with the
reason. If no segment is retained by preprocessing, quality is `unrated`,
`quality_score=None`, and the preprocessing failure reason is copied. When
usable segments exist, aggregate score is duration-weighted over only those
segments, `reason_code=None`, and analyzed duration/sample counts sum only
usable segments. Diagnostics expose thresholds, global gate flags, per-segment
quality entries/metrics, usable/rejected indices, and copied preprocessing
diagnostics. Synthetic-only verification does not validate heartbeat presence
or clinical quality.

### 7.3 Experimental estimation (Task 5)

Interface:

```python
estimate: SCGEstimationResult = estimate_scg(
    preprocessed: SCGPreprocessResult,
    quality: SCGQualityResult,
    config: SCGConfig,
    *,
    now_s: float | None = None,
)
```

The stage validates input types, processing-mode consistency, finite `now_s`
(if given), and preprocessing nominal sampling-rate diagnostics. It computes a
per-segment PCA projection of the filtered axes onto the dominant-variance
direction (no fixed anatomical axis; `explained_variance_ratio` recorded) and
runs `dsp.peaks.detect_peaks_adaptive` with `smoothing_s` and `peak_k` from
configuration and `refractory_s = 60 / max_bpm`. Candidate times come from
recorded segment timestamps (`time_axis_s=segment.timestamps_s`).

Intervals are formed only between consecutive candidate events within the same
usable gap-free segment; `n_cross_gap_intervals` is always 0. An estimate is
returned only when all of the following hold:

- at least `min_interval_count` intervals exist;
- every interval is within `[60/max_bpm, 60/min_bpm]` (with tiny numeric
  tolerance);
- interval coefficient of variation `std/mean` is finite and `<= max_interval_cv`;
- candidate rate `60 / median_interval` lies within `[min_bpm, max_bpm]`;
- when `now_s` is supplied, `age = now_s - last_candidate_timestamp` does not
  exceed `stale_after_s` (otherwise reason `estimate_stale`).

If no quality-usable segments exist, the quality reason is propagated with no
timestamp and zero analyzed counts; if upstream quality is unrated,
`quality_score=None` and reason copied. Insufficient intervals, non-finite/
non-positive intervals, out-of-range intervals/rate, or inconsistent spacing
return `unavailable` with `no_consistent_estimate` and diagnostics detail.
`measurement_timestamp_s` is the last candidate timestamp on the input clock.
`experimental_only` is always `True`. Diagnostics include candidate times,
detector/adaptive threshold, explained variance, interval counts/statistics,
bounds, staleness fields, and `unavailable_detail`. This is not validated
heartbeat detection or a clinical measurement.

### 7.4 Public engine facade and synthetic benchmark (Task 6)

```python
engine = SCGEngine(config)
result: EngineResult = engine.process(data: SCGInput, *, now_s: float | None = None)
```

`SCGEngine` validates config/input types, rejects non-finite/bool `now_s`, runs
`input_validation -> preprocessing -> quality_assessment -> estimation ->
result_contract`, and returns the shared `EngineResult` (`modality="scg"`).
Unexpected exceptions are caught defensively and returned as an `unavailable`
result with `reason_code=processing_error`, error type/message, stages
completed, and config/input diagnostics. Result diagnostics include schema
version, modality, config digest, processing mode, stage order/completed
stages, experimental marker, input diagnostics (units, counts, IDs, notes,
interruptions), preprocessing segment/skip diagnostics, quality diagnostics,
and estimation diagnostics. Experimental estimates map estimate status,
heart rate, quality category/score, recorded measurement timestamp, analyzed
duration/samples, and reason code exactly from estimation.

`scg/benchmark.py` runs a deterministic synthetic 8-case benchmark and emits a
JSON-serializable report explicitly marked `clinical_accuracy_evaluated=False`,
`labels_available=False`, and synthetic-only/no-clinical-accuracy wording. The
cases cover clean regular 72 bpm, timestamp-gap two segments, explicit
interruption, white noise (`noise`), flatline (`flatline`), rail saturation
(`saturation`), missing burst (`missing_samples`), and short recording
(`insufficient_data`). Timings are single-run observational wall-clock values,
not deterministic claims. The runner can be invoked via CLI.

## 8. Kotlin integration notes

The contract is designed to be mirrored later without adding Android code:

- Use plain data classes/records with nullable fields for optional values.
- Mirror string enum values exactly; do not reorder or rename ordinal values.
- Preserve recorded sensor timestamps in seconds and retain a boolean missing
  mask plus interruption list; do not synthesize uniform sample times.
- Expose `processingMode` in the engine API and result so live causal processing
  cannot be confused with offline zero-phase analysis.
- Keep quality category, score, status, reason code, diagnostics, and
  `experimentalOnly=true` in the UI/data contract.
- Use `causal_live` for on-device streaming; do not implicitly fall back to
  offline filtering.
- Mirror segmentation at missing/interruption/gap/irregular-interval boundaries,
  reject rather than interpolate artifacts, and preserve original segment
  indices/timestamps in diagnostics.

## 9. Limitations and status

- Phase 2 SCG tasks are implemented and verified with synthetic/constructed
  arrays only. No labelled SCG reference annotations are available in the
  workspace, so real-data accuracy and heartbeat-detection validity are not
  established.
- Configuration thresholds are exploratory and untuned. The motion proxy is a
  coarse accelerometer-only heuristic without gyroscope or independent noise
  reference: it can miss sustained/uniform motion and can misclassify unusually
  large signal excursions. It is not a validated artifact classifier.
- Filtering uses coefficients designed for the declared nominal sampling rate
  and never resamples/interpolates. Recorded timestamps drive segmentation,
  duration, and measurements; intervals deviating excessively from nominal
  become segment boundaries, with per-segment median rate and maximum deviation
  reported. No separate detrending is applied beyond band-pass, and segment
  edges are not trimmed, so causal startup transients remain.
- Quality scoring is a transparent heuristic combination of artifact penalties
  and spectral flatness; the global gates can withhold otherwise clean-looking
  segments; neither guarantees signal validity. `noise_flatness_available=False`
  indicates the spectral proxy could not be computed.
- Experimental estimation uses adaptive envelope peaks on PCA-dominant filtered
  motion and simple median-interval/CV rules. It can lock onto non-cardiac
  periodic components, miss beats, or reject valid recordings; it does not model
  arrhythmia, posture, or subject-specific physiology. It is not a diagnostic
  or validated measurement.
- Staleness is only evaluated when the caller supplies `now_s`; omitting it
  means no staleness check. Runtime values in the benchmark are observational.
- Existing Phase 3 pipeline, manifests, artefacts, preserved snapshot, research
  repositories, and `CARDION/` were not modified by Phase 2 SCG work.
- No new dependencies, network access, Android UI/SDK code, or ML were added.

## 10. Completion status

Task 4 (quality), Task 5 (experimental estimation), and Task 6 (engine facade
and synthetic benchmark) are complete and covered by focused and full-suite
tests. The SCG pipeline is ready for future Kotlin integration work under the
separate PPG contract and the same shared result schema.
