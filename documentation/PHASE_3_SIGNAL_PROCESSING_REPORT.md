# CARDION — Phase 3: Signal-Processing Research Report

**Status:** complete; Phase 1 remediation applied and artefacts regenerated; awaiting explicit approval before any further phase.
**Scope:** first reproducible Python signal-processing pipeline over the MSCardio
smartphone seismocardiography dataset, plus tests and this report.
**Position:** experimental, non-medical research. Nothing in this report is a
diagnosis, a clinical measurement, or a validated heartbeat detection.
**Revision note:** all numbers below were re-derived from the post-remediation
artefacts produced by the full pipeline run recorded in `artifacts/logs/`. The
remediation changes, tests and verification evidence are summarised in
`documentation/PHASE_3_REMEDIATION.md`.

---

## 1. Summary

A reproducible pipeline now exists that reads the MSCardio dataset read-only,
measures recording quality, applies a fixed catalogue of DSP variants, and
benchmarks their behaviour. It processed all 502 recording folders in the
dataset without modifying a single byte of it. Processing is timestamp-aware:
recordings are split at timestamp discontinuities into contiguous segments,
each segment is filtered and detected independently, peak times come from the
recorded `seconds_elapsed` clock, motion selection/filtering/detection runs
independently within each gap-free segment, and benchmark rows persist the V6
motion-rejection diagnostics.

The single most important result is a negative one:

> The 16 pipeline variants disagree so strongly with each other on the same
> recording that **the choice of pipeline dominates the output**. Across the 235
> recordings that completed all 16 runs, the median spread between the lowest
> and highest candidate-peak rate produced by different variants on the *same*
> recording is **84.7 candidate peaks per minute** (95th percentile 124.5,
> maximum 146.0). Across all 488 recordings with at least one successful run,
> the median spread is 86.8 (95th percentile 123.0, maximum 146.0).

There is no reference labelling in MSCardio — no ECG, PPG, beat annotations or
blood pressure. Consequently:

* no accuracy, sensitivity, specificity or error metric is reported anywhere in
  this report, because none can be computed;
* every detection is called a **candidate peak**;
* every rate is a **candidate peak rate per minute**, never a heart rate or BPM;
* no variant is declared best, and no parameter is declared optimal.

What the phase does deliver is a measured, auditable description of the corpus
and a set of building blocks that are correct as *software* (verified by 204
synthetic-signal tests) and reproducible (verified by hashing the dataset tree
before and after the pipeline, with `verify` now fatal on mismatch and writing
its own metadata).

---

## 2. What was built

```
C:\Vishranth\Projects\Cardion\
├── .gitignore                              new
├── python\                                 new
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── requirements-lock.txt
│   ├── README.md
│   ├── configs\
│   │   ├── base.yaml                       dataset discovery, session rule
│   │   ├── qc.yaml                         QC thresholds + written rationale
│   │   └── dsp_variants.yaml               DSP parameters + 16-run grid
│   ├── cardion_research\
│   │   ├── config.py                       typed config, digest
│   │   ├── pipeline.py                     stage orchestration
│   │   ├── cli.py, __main__.py             `python -m cardion_research ...`
│   │   ├── runmeta.py                      execution metadata capture
│   │   ├── io\                             discovery, strict CSV reader,
│   │   │                                   metadata, hashing, manifest
│   │   ├── qc\                             timestamps, amplitude stats,
│   │   │                                   motion profile, flag layer
│   │   ├── dsp\                            detrend, SOS filters, wavelet,
│   │   │                                   resample, motion rejection,
│   │   │                                   candidate peaks, spectral
│   │   ├── analysis\                       per-recording runs, benchmark,
│   │   │                                   summary tables
│   │   └── plots\                          dataset and signal figures
│   └── tests\                              204 tests, synthetic signals only
├── artifacts\                              new, git-ignored, fully regenerable
│   ├── manifests\  qc\  benchmark\  plots\  logs\
├── artifacts_pre_remediation\              preserved pre-remediation snapshot (not regenerated)
└── documentation\
    ├── PHASE_3_SIGNAL_PROCESSING_REPORT.md  this file
    ├── PHASE_3_AUDIT.md                    independent pre-remediation audit
    ├── PHASE_3_REMEDIATION.md              Phase 1 remediation record
    └── figures\                             13 curated figures
```

Nothing in `CARDION/`, `research/` or the dataset was modified. The dataset tree
hash is verified unchanged at the end of every full run (§ 9.3).

---

## 3. The dataset as received

| Property | Value |
|---|---|
| Dataset root | `research/MSCardio/MSCardio` |
| Files / directories | 1,604 files, 610 directories (934,570,890 bytes ≈ 891.3 MiB) |
| Participants (subject directories) | 108 |
| Recording folders | 502 |
| `scg.csv` present | 495 |
| `uncalibrated_scg.csv` present | 500 |
| `recording_metadata.json` present | 502 |
| `general_metadata.json` present | 107 of 108 subject directories (covers 501 of 502 recordings) |
| Parsed successfully | 495 of 495 present files; 0 parse errors, 0 hash failures |
| Unexpected entries in the tree | 0 |

Column layout is exactly `time,seconds_elapsed,x,y,z`. `time` is a nanosecond
epoch (~1.71–1.73 × 10¹⁸); `seconds_elapsed` starts between 0.013 s and 0.256 s,
not at zero, and is consistent with the differences of `time` in every file.

**Units are not documented by the dataset.** The value `|a| ≈ 9.73` in
`uncalibrated_scg.csv` (median over 500 files; p05 8.71, p95 9.85) is consistent
with m/s², and all figures label the axis “assumed m/s²” for that reason. This
remains an assumption, not a fact.

`scg.csv` is already gravity-removed; `uncalibrated_scg.csv` retains it. The
processing that produced `scg.csv` is undocumented, so its filtering state is
unknown.

### 3.1 Derived sampling rate

Measured from timestamps, three independent estimators (median interval,
regression slope, per-window rate). Median interval is used as the working rate.

| Statistic | fs (Hz) |
|---|---|
| min | 73.49 |
| 5th percentile | 99.44 |
| median | 99.95 |
| 95th percentile | 108.16 |
| max | 398.47 |

The distribution has one very tight mode and one scattered group: 463 iOS
recordings span 99.24–100.72 Hz, while 31 Android recordings span 73.49–398.47 Hz
with shorter recordings. Platform and device breakdown is in
`artifacts/qc/device.csv` (32 distinct device models).

### 3.2 Duration and sample count

| Statistic | Duration (s) |
|---|---|
| min | 2.91 |
| 5th percentile | 48.80 |
| median | 99.96 |
| max | 134.32 |

**473 of 495 recordings contain exactly 9,999 samples.** A sample count that
recurs in 95.6% of files is a recording cap, not a natural end. It is flagged
`TRUNCATED_AT_CAP` (severity *info*) on every such recording. The consequence is
that most recordings are *right-censored*: they end because the app stopped
recording, not because the participant stopped.

### 3.3 Participant and session structure

MSCardio provides no session identifier. A session cluster is derived by us:
recordings from the same participant starting within 1,800 s of one another are
treated as one session. This yields 461 session clusters for 502 recordings;
70 participants have more than one cluster. This is an inference and is stored
as such (`session_id`), so it can be replaced if the dataset later supplies a
real identifier.

---

## 4. Quality control

Design rule: **measurements are stored separately from interpretations.**
Every number a flag is computed from is written to the manifest, so a threshold
can be revised without re-reading 891 MB of CSV. Thresholds live in
`configs/qc.yaml` with a written rationale for each; none is a validated
criterion.

### 4.1 Dispositions

| Disposition | Recordings | Share |
|---|---|---|
| `analyzed` | 481 | 95.8% |
| `analyzed_with_flags` | 7 | 1.4% |
| `excluded` | 14 | 2.8% |
| **total** | **502** | **100%** |

No recording was excluded silently. Every exclusion carries a machine-readable
reason in `artifacts/qc/exclusions.csv`.

### 4.2 Exclusions (14)

| Reason | Count | Recordings |
|---|---|---|
| `MISSING_PRIMARY_FILE` | 7 | `Subject_0023/Recording_003`, `_004`; `Subject_0039/Recording_001`–`005` |
| `TOO_SHORT_TO_ANALYZE` (< 10 s) | 7 | `Subject_0001/Recording_002`, `_006`; `Subject_0015/Recording_002`; `Subject_0022/Recording_002`; `Subject_0077/Recording_001`; `Subject_0088/Recording_001`; `Subject_0103/Recording_002` |

The seven missing-file folders all contain `recording_metadata.json` and
`uncalibrated_scg.csv`, but no `scg.csv`. They are a property of the dataset, not
of this pipeline.

### 4.3 Flags across all 502 recordings

![Quality flags](figures/flag_counts.png)

| Flag | Severity | Recordings | Forces exclusion |
|---|---|---|---|
| `MISSING_PRIMARY_FILE` | critical | 7 | yes |
| `TOO_SHORT_TO_ANALYZE` | critical | 7 | yes |
| `SHORT_RECORDING` | major | 11 | no |
| `GAP_DETECTED` | major | 3 | no |
| `DUPLICATED_SAMPLES` | major | 1 | no |
| `RATE_UNSTABLE` | major | 1 | no |
| `HIGH_JITTER` | minor | 3 | no |
| `MISSING_RAW_FILE` | minor | 2 | no |
| `RATE_MISMATCH_SLOPE` | minor | 1 | no |
| `MISSING_GENERAL_METADATA` | minor | 1 | no |
| `TRUNCATED_AT_CAP` | info | 473 | no |

No recording was flagged for non-monotonic timestamps or duplicate timestamps;
none contained a fully flat axis.

### 4.4 The four recordings worth looking at individually

**`Subject_0092/Recording_002` — a 6.077 s dropout.**
Inter-sample intervals are 10 ms (median) except at t = 29.74 s, where 6.077 s of
data is missing. Two other recordings trip the gap rule, but at 86 ms
(`Subject_0021/Recording_003`) and 64 ms (`Subject_0034/Recording_002`) they are
delivery hiccups rather than dropouts. `Subject_0092/Recording_002` is the only
one with a real absence, and the only one flagged `RATE_UNSTABLE`
(windowed-rate CV 0.185) and `RATE_MISMATCH_SLOPE`; its interval jitter CV is
5.75, against a corpus median of 5.0 × 10⁻⁵ — five orders of magnitude higher.
The timestamps are perfectly regular on either side of the gap. The benchmark
pipeline splits this recording at the discontinuity into two segments
(`0:2989` and `2989:9999`), processes each segment independently and forms no
cross-gap intervals; peak times use the recorded `seconds_elapsed` clock. The
analysed duration for this recording is 99.51 s (the 105.58 s total span less
the 6.077 s dropout). V6 additionally selects a shorter motion-free segment.

![Gap evidence](figures/gap_evidence.png)

**`Subject_0072/Recording_001` — nominal 398.5 Hz, actual 199 Hz.**
Exactly 50.0% of consecutive sample pairs are float-equal after CSV parse, in
strict alternation (each value is delivered twice). The timestamps advance at
~398 Hz but the content rate is ~199 Hz. Any filter design that trusts the
nominal rate here would set its Nyquist 2× too high.

![Duplicated samples](figures/duplicated_samples.png)

**`Subject_0034/Recording_001` and `_002` — no uncalibrated file.** Only the
processed `scg.csv` survives, so gravity direction and orientation cannot be
checked for these two recordings.

**`Subject_0087/Recording_001` — no `general_metadata.json`.** This is the only
recording with no platform or device information, and it is the single “unknown
platform” row in § 7.4.

### 4.5 A defect found and fixed during this phase

The first version of the windowed-rate estimator treated the trailing partial
window as a full 10 s window. For a 100.6 s recording the final window holds
0.6 s of data; dividing its 60 samples by 10 s produced a fabricated 6 Hz window
rate and a CV of 0.295 for a perfectly regular recording. On real data this
would have flagged almost the entire corpus as `RATE_UNSTABLE`.

The estimator now uses only windows whose duration equals the nominal window.
The corrected corpus distribution is:

| Statistic | `fs_window_cv` |
|---|---|
| median | 0.00042 |
| 95th percentile | 0.00050 |
| max | 0.185 (`Subject_0092/Recording_002`, the gap) |
| recordings above the 0.05 threshold | 1 |

A regression test (`test_trailing_partial_window_does_not_fake_rate_instability`)
now reproduces the original failure case. This is recorded because the bug
would have been invisible in aggregate output — it inflates a QC flag, it does
not crash.

---

## 5. Processing design

### 5.1 Filters

Butterworth, 4th order, **second-order sections** (`sosfilt` / `sosfiltfilt`).
This is mandatory rather than stylistic: at 100 Hz sampling with a 0.5 Hz lower
cutoff, a direct-form transfer function is numerically ill-conditioned and can
fail silently.

| Band | Use |
|---|---|
| 0.5–30 Hz | primary “wide” band: baseline drift through SCG morphology |
| 1–40 Hz | alternative wide band, tests sensitivity to the lower cutoff |
| 20–50 Hz | narrow “morphology” band; **cannot run at 100 Hz sampling** |

`apply_sos` reports which mode was actually used. Short recordings that cannot
support zero-phase padding fall back to causal filtering and say so
(`causal_fallback_short_signal`) instead of quietly returning a different result.

### 5.2 Candidate peaks

Two detectors, both operating on the smoothed analytic envelope:

* **adaptive** — envelope normalised by its own 95th percentile; `scipy.find_peaks`
  with a 0.30 s refractory distance (caps the detectable rate at 200/min), a
  height of `0.30·k` and a prominence of `0.10·k`.
* **template** — one global median beat template built from the adaptive
  detections, matched by absolute correlation (`|correlate(x, template)|`)
  scaled by local RMS across the trace (not a running template and not a
  variance-normalised cross-correlation).

When a timestamp axis is supplied, peak times and intervals are taken from the
recorded `seconds_elapsed` timestamps rather than sample index divided by the
median sampling rate. At a detected timestamp discontinuity the recording is
split into contiguous segments; motion selection, filtering and detection are
performed independently on each segment, and peak intervals are formed only
within segments. Missing, non-finite, non-monotonic or duplicate timestamps are
rejected explicitly with a recorded skip reason rather than interpolated.

`k` is a single sensitivity knob swept over {0.5, 1.0, 1.5}. The sweep is
reported as a *range*, never as an optimum, because there is no ground truth to
optimise against.

### 5.3 Wavelet denoising

db4, level 5 (capped to the level the signal length supports), soft
thresholding, universal threshold `σ√(2 ln n)` with σ from the finest-scale
detail coefficients via MAD. Kept as an offline comparison variant only:
wavelet thresholding can alter beat morphology and fiducial timing, and this
phase has no reference signal against which to verify that it does not.

### 5.4 Motion handling

No gyroscope is available, so motion cannot be separated from cardiac vibration
by sensing modality. The proxy is the rolling (0.5 s) RMS of |a| against the
recording's own median RMS, with a factor of 3. V6 **rejects** the motion-prone
samples independently within each gap-free timestamp segment and analyses the
longest clean contiguous segment (minimum 10 s) rather than attempting adaptive
cancellation – without an independent noise reference, cancellation can remove
the cardiac signal along with the motion. Benchmark rows persist the V6
diagnostics (`rejected_fraction`, `n_valid_segments`, `segment_start_sample`,
`segment_stop_sample`) instead of discarding them; the resulting trade-off is
reported in § 7.2.

### 5.5 Resampling

The API refuses to upsample, because upsampling cannot create information and
would only hide the sampling-rate limit. Downsampling is anti-aliased polyphase
(`resample_poly`). No variant in the grid resamples; recordings are analysed at
their native rate.

### 5.6 Thresholds and their rationale

Full text is in `configs/qc.yaml`; the operative values are:

| Parameter | Value | Rationale (abbreviated) |
|---|---|---|
| gap rule | `dt > max(3 × median_dt, 50 ms)` | 3× median catches a single missing sample; the 50 ms floor stops ordinary delivery jitter being called a gap |
| rate instability | window CV > 0.05, 10 s windows | conservative starting point; observed distribution is reported so it can be revised from data |
| jitter flag | interval CV > 0.10 | reported, never used for exclusion |
| duplicated samples | > 30% of consecutive sample pairs float-equal after CSV parse | a device repeating every sample reports ~2× the true content rate |
| cap | 9,999 samples | observed recurring value in this corpus |
| short / unanalyzable | < 30 s / < 10 s | below 10 s any window statistic is dominated by a handful of cycles |
| flatline | axis σ < 1e-6, or identical run > 10% | sensor dropout |
| clipping | ≥ 0.1% of samples at a repeating extreme, ≥ 3 samples | saturation shows as many samples sharing one extreme |
| coarse quantisation | smallest step > 0.05 | report-only |

The event count, not only the fraction, is required for clipping because exactly
one sample per axis always sits at the extreme — a fraction of `1/n` is
unavoidable.

---

## 6. Benchmark design

One row per (recording × run). Each run is a **configuration row**, not a code
path, so adding a pipeline does not touch the experiment logic.

| Run | Preprocessing | Channel | Detector |
|---|---|---|---|
| `V0_raw@mag` | none | magnitude | adaptive |
| `V1_detrend@mag` | linear detrend | magnitude | adaptive |
| `V2_bandpass@mag` | 0.5–30 Hz | magnitude | adaptive |
| `V3_morph@mag` | 20–50 Hz | magnitude | adaptive |
| `V4_altband@mag` | 1–40 Hz | magnitude | adaptive |
| `V5_wavelet@mag` | 0.5–30 Hz + db4 denoise | magnitude | adaptive |
| `V6_motion@mag` | 0.5–30 Hz + motion rejection | magnitude | adaptive |
| `V7_template@mag` | 0.5–30 Hz | magnitude | template |
| `V0_raw@{x,y,z}` | none | each axis | adaptive |
| `V2_bandpass@{x,y,z}` | 0.5–30 Hz | each axis | adaptive |
| `V2_bandpass@mag_k0.5` | 0.5–30 Hz | magnitude | adaptive, k = 0.5 |
| `V2_bandpass@mag_k1.5` | 0.5–30 Hz | magnitude | adaptive, k = 1.5 |

488 analyzable recordings × 16 runs = **7,808 evaluations**; 7,549 produced
output, 259 were skipped with a recorded reason. The 488 analyzable recordings
include the 7 `analyzed_with_flags` recordings as well as the 481 `analyzed`
ones; 14 recordings are excluded before benchmarking. Benchmark rows now also
persist the V6 columns `rejected_fraction`, `n_valid_segments`,
`segment_start_sample` and `segment_stop_sample` (33 columns in total).

In the regenerated run, summed per-run processing time (excluding CSV parsing)
was 91.2 s, with a median of 8.5–17.0 ms per recording per run depending on the
variant. These timings are machine- and run-specific and are excluded from
determinism claims.

---

## 7. Results

### 7.1 Coverage

| Run | Outputs | Skipped | Coverage |
|---|---|---|---|
| `V0_raw@mag` | 488 | 0 | 100.0% |
| `V0_raw@{x,y,z}` | 488 each | 0 | 100.0% |
| `V1_detrend@mag` | 488 | 0 | 100.0% |
| `V2_bandpass@mag` | 488 | 0 | 100.0% |
| `V2_bandpass@{x,y,z}` | 488 each | 0 | 100.0% |
| `V2_bandpass@mag_k0.5` | 488 | 0 | 100.0% |
| `V2_bandpass@mag_k1.5` | 488 | 0 | 100.0% |
| `V3_morph@mag` | 236 | 252 | **48.4%** |
| `V4_altband@mag` | 482 | 6 | 98.8% |
| `V5_wavelet@mag` | 488 | 0 | 100.0% |
| `V6_motion@mag` | 487 | 1 | 99.8% |
| `V7_template@mag` | 488 | 0 | 100.0% |

Skip reasons, by category:

| Category | Runs | Recordings |
|---|---|---|
| `filter_design` (band reaches Nyquist) | 258 | 252 |
| `no_motion_free_segment` | 1 | 1 |

**`V3` coverage is an artefact of a threshold, not a property of the data.**
Its 50 Hz upper cutoff is only legal where the derived sampling rate exceeds
100 Hz. Of the 495 recordings with a primary signal, 239 measure above 100 Hz,
255 below 100 Hz and 1 at exactly 100.00 Hz (at which V3 is skipped because
50 Hz equals Nyquist); **52 recordings lie between 99.9 and 100.1 Hz**, where
the run/skip decision is settled by a 0.1% difference in a rate estimate. The
guard is correct — the filter must never be designed above Nyquist — but the
benchmark statistic it produces is arbitrary. This is recorded as an open
question (§ 10).

### 7.2 Candidate peak behaviour

![Candidate peak rate by variant](figures/candidate_rate_by_run.png)

Candidate rate is defined as **`n_candidate_peaks × 60 / analyzed_duration_s`**,
where `analyzed_duration_s` is the sum of the elapsed timestamp spans of the
analysed segment(s), excluding timestamp gaps (not the first-to-last peak span
and not total recording duration when gaps are present). The full definition is
recorded in `dsp/peaks.py::PeakResult.candidate_rate_per_min` and is the rate
reported throughout this report.

| Run | Median candidate peaks/min | 5th–95th pct | Median interval CV | Median runtime |
|---|---|---|---|---|
| `V0_raw@mag` | 40.0 | 8.4–127.8 | 1.68 | 9.2 ms |
| `V1_detrend@mag` | 60.7 | 9.0–129.0 | 0.79 | 9.8 ms |
| `V2_bandpass@mag` | 104.6 | 13.4–132.7 | 0.36 | 13.5 ms |
| `V3_morph@mag` | 116.4 | 23.6–136.7 | 0.35 | 13.2 ms |
| `V4_altband@mag` | 104.7 | 14.5–132.0 | 0.37 | 13.4 ms |
| `V5_wavelet@mag` | 84.9 | 11.6–123.3 | 0.40 | 14.7 ms |
| `V6_motion@mag` | 119.7 | 95.6–137.1 | 0.33 | 16.0 ms |
| `V7_template@mag` | 104.5 | 72.5–132.8 | 0.39 | 17.0 ms |
| `V0_raw@x` | 87.4 | 13.2–124.8 | 0.40 | 8.5 ms |
| `V0_raw@y` | 93.3 | 16.8–129.1 | 0.39 | 8.5 ms |
| `V0_raw@z` | 107.7 | 17.4–136.4 | 0.35 | 8.5 ms |
| `V2_bandpass@x` | 88.5 | 12.6–126.4 | 0.39 | 13.2 ms |
| `V2_bandpass@y` | 91.4 | 14.4–127.5 | 0.39 | 13.1 ms |
| `V2_bandpass@z` | 107.5 | 17.8–136.1 | 0.36 | 13.2 ms |
| `V2_bandpass@mag_k0.5` | 120.0 | 25.1–137.8 | 0.33 | 13.5 ms |
| `V2_bandpass@mag_k1.5` | 82.3 | 10.2–126.0 | 0.40 | 13.4 ms |

![Preprocessing chain with candidate peaks](figures/preprocessing_chain.png)

![Three preprocessing chains on the same window](figures/variant_comparison.png)

**V6 motion-rejection diagnostics (now persisted in benchmark rows).** Across
the 487 successful V6 runs, the fraction of samples classified as motion
(`rejected_fraction`) has median 0.039 (p05 0.000, p95 0.140, max 0.369). The
fraction of samples actually retained for analysis (`n_samples_analyzed /
n_samples`, which reflects selecting only the longest clean contiguous segment)
has median 93.6% (p05 37.9%; 121 of 487 runs retain <75%; 64 of 487 retain
100%). V6 found one valid segment in 360 runs, two in 82, three in 37, four in
7 and five in 1; one recording had no valid segment and was skipped with reason
`no_motion_free_segment` (its row records `rejected_fraction = 0.249`,
`n_valid_segments = 0`). Thus the V6 coverage gain in regularity comes at a
measurable sample-retention cost, and the rejection mask fraction alone
understates that cost when several valid segments are discarded.

Interpretation, stated carefully (these are hypotheses about mechanism, not
measurements of cardiac activity):

* **Raw magnitude is the least stable input.** An interval CV of 1.68 means the
  “intervals” between candidates are almost unrelated to one another. Band-pass
  filtering reduces this to ≈0.36, but 0.36 is still far from a regular rhythm.
* **The magnitude channel and the individual axes are not interchangeable.**
  Raw magnitude yields 40.0/min, raw z yields 107.7/min on the same recordings.
  Nothing in the dataset says which representation is meaningful.
* **Wavelet denoising lowers the count** (104.6 → 84.9) without changing the CV
  materially. That is consistent with it removing narrow peaks, but this cannot
  be distinguished from it removing signal.
* **A stricter threshold does not converge on anything.** Raising `k` from 0.5 to
  1.5 lowers the median from 120.0 to 82.3/min while the spread across
  recordings widens at the low end (5th percentile 25.1 → 10.2/min). If a
  single true rate existed, tightening the threshold should discard noise
  around a stable answer; instead it discards candidates across the whole range.

### 7.3 Why “looks plausible” is not evidence

A tempting but invalid use of this table is to pick the variant whose median
sits near a resting heart rate. Measured against a descriptive window of
40–180 candidate peaks per minute:

| Run | Share of recordings inside 40–180/min |
|---|---|
| `V6_motion@mag` | 100.0% |
| `V7_template@mag` | 99.6% |
| `V2_bandpass@mag_k0.5` | 92.2% |
| `V2_bandpass@mag` | 78.7% |
| `V2_bandpass@mag_k1.5` | 68.9% |
| `V0_raw@mag` | 50.0% |

This ranking is an artefact of the window. `k = 0.5` shifts the whole
distribution upward (median 120.0/min, against 82.3/min at `k = 1.5`), so more
recordings land inside any fixed window. `V6` scores 100% because its
distribution is unusually narrow – its 5th percentile (95.6/min) already sits
inside the window. That narrowing is consistent with analysing only
motion-free segments and discarding the rest: across the 487 successful V6
runs, only a median 93.6% of samples (p05 37.9%) survived selection, 121 runs
retained <75%, and 64 retained 100%. It is a selection effect, not evidence of
correctness. Neither fact says anything about correctness. **Selecting a
pipeline on this criterion would be circular reasoning**, and it is recorded
here only so the temptation is documented and refused.

### 7.4 Platform differences

`V2_bandpass@mag`, median candidate rate per minute:

| Stored platform | Recordings | Median | 5th–95th pct | Median fs |
|---|---|---|---|---|
| `ios` | 457 | 105.7 | 13.1–132.8 | 99.9 Hz |
| `android` | 30 | 84.1 | 17.5–124.8 | 204.9 Hz |
| unknown (missing metadata) | 1 | 19.9 | – | 207.5 Hz |

The platform values are stored lowercase in the manifest; the one unknown row
is `Subject_0087/Recording_001`, which lacks `general_metadata.json`.
`android` recordings are shorter (median 48.8 s vs 100.0 s) and sampled higher.
The candidate-rate difference is confounded by both, and by the small `android`
sample (12 participants). No causal claim is made.

### 7.5 Run consistency: the main finding

![Every variant on the worst-case recording](figures/run_spread_example.png)

* 235 recordings completed all 16 runs.
* Across those runs, the **median spread** between the lowest and highest
  candidate rate on the same recording is **84.7/min** (p95 124.5, max 146.0).
  Across all 488 recordings with at least one successful run, the median spread
  is **86.8/min** (p95 123.0, max 146.0). `run_consistency.csv` now contains all
  488 recordings with at least one successful run (235 with all 16 runs), with
  no top-200 truncation.
* Worst case: `Subject_0082/Recording_006`, shown above – 15.6 candidate peaks/min
  under `V0_raw@mag` and 161.7/min under `V6_motion@mag`, a factor of 10.4. Also
  `Subject_0082/Recording_007` (6.6 vs 152.0/min, `V0_raw@mag` vs
  `V7_template@mag`, a factor of 23.0) and `Subject_0062/Recording_002`
  (13.1 vs 114.9/min).
* `V0_raw@mag` and `V2_bandpass@mag` rank the recordings similarly
  (Spearman ρ = 0.632, n = 488) but their absolute rates differ by a median of
  7.2/min, with individual disagreements far larger.

A method whose output depends more on the preprocessing choice than on the
recording cannot yet be used to characterise recordings. That is the honest
reading of this table, and it is the reason Phase 4 needs a reference signal
before any detector is tuned.

### 7.6 Spectral behaviour

![Power spectral density](figures/spectrum_comparison.png)

* Median dominant frequency in the 0.5–30 Hz band is **1.0003 Hz** for
  `V2_bandpass@mag` – i.e. the strongest periodicity sits at ≈60 cycles/min.
* Median cardiac-band (0.8–2.0 Hz) share of 0.5–30 Hz power is **0.204** for
  `V2` and **0.201** for `V0`. The band-pass barely changes this ratio, which
  means most of the energy in 0.5–30 Hz is already outside 0.8–2.0 Hz – before
  and after filtering.
* `V3_morph` (20–50 Hz) has a cardiac-band ratio of ≈1.3 × 10⁻¹⁴. This is the
  expected consequence of filtering the band out, and it is a useful negative
  control: any pipeline that reported cardiac-band power after this filter would
  be misreporting.

A 1 Hz spectral peak is consistent with a heartbeat, with a device artefact, or
with periodic motion. Without labels these cannot be separated, and this report
does not pick one.

### 7.7 Causal versus zero-phase filtering

![Causal versus zero-phase](figures/causal_vs_zero_phase.png)

Zero-phase filtering is only available offline; a real-time implementation on a
phone must filter causally. Measured on `Subject_0017/Recording_003`
(74.4 Hz), causal filtering shifts *detected candidate peak* times by a
**median of +26.9 ms (IQR 40.3 ms, n = 209 matched peaks)** relative to
zero-phase filtering of the same signal. Candidate peaks are matched within
0.25 s, less than the 0.30 s refractory period, so a match cannot bind to an
adjacent candidate peak; 10.0% of the matched causal peaks are earlier than
their zero-phase counterpart.

This is smaller than the 300 ms refractory period, but it is not zero, and it
varies between beats. Any Phase 4 work that compares offline analysis with
on-device output, or that reports fiducial timing, must account for it. Note
that a broadband cross-correlation of the two traces reports ≈0 lag: the delay
is concentrated near the 0.5–1 Hz band edge, and high-frequency content – which
dominates the correlation – barely shifts.

### 7.8 Reference figures for the corpus

![Sampling rate distribution](figures/sampling_rate_distribution.png)
![Duration distribution](figures/duration_distribution.png)
![Sample count distribution](figures/sample_count_distribution.png)
![Disposition](figures/disposition_counts.png)

---

## 8. What these results do not show

1. **They do not show that any peak is a heartbeat.** There is no reference
   labelling of any kind in MSCardio. Every peak is a candidate.
2. **They do not show that any variant is better.** No accuracy metric exists,
   and every table in § 7 is a description of behaviour, not of correctness.
3. **They do not establish the units.** m/s² is an assumption supported by the
   gravity magnitude, not by dataset documentation.
4. **They do not characterise the participants.** Demographics exist in
   `general_metadata.json` with inconsistent height/weight units; they were read
   for the participant table only and are not used as covariates or reported
   individually.
5. **They do not apply to wrist-worn devices.** Chest SCG and wrist work remain
   separate; nothing here transfers automatically.
6. **They do not validate the motion proxy.** No gyroscope exists in this
   dataset, so “motion” is a rolling-RMS heuristic, and V6's higher apparent
   regularity may equally be a selection effect. The persisted V6 diagnostics
   show that its longest-clean-segment rule retains a median 93.6% of samples
   (p05 37.9%), keeps <75% in 121 of 487 runs and 100% in 64; they make the
   retention trade-off auditable but do not validate the proxy.
7. **They are not stable across preprocessing choices,** which is the point of
   § 7.5.

Out of scope and not attempted: blood-pressure estimation, any supervised model
training, heartbeat validation claims, Android application code, wrist signal
analysis.

---

## 9. Reproducibility

### 9.1 Environment

| Item | Value |
|---|---|
| Python | CPython 3.14.5 (win32, AMD64) |
| numpy | 2.4.4 |
| scipy | 1.17.1 |
| pandas | 3.0.3 |
| matplotlib | 3.10.9 |
| pyarrow | 24.0.0 |
| PyYAML | 6.0.3 |
| PyWavelets | 1.10.0 (its `pywt.__version__` string reports 1.8.0; the installed distribution metadata and lock file say 1.10.0) |
| pytest | 9.2.0 |
| Configuration digest | `cf9fc12429de97ce…` (full SHA-256 in every run metadata file) |

The resolved environment used for the stored artefacts is recorded in
`python/requirements-lock.txt` (generated with `pip freeze`). It pins exact
versions but contains no hashes, and it was generated on CPython 3.14.5 /
Windows (`win_amd64`). `pyproject.toml` declares `requires-python = ">=3.11"`;
compatibility has only been exercised on the recorded interpreter and platform,
not across every Python >=3.11 environment.

### 9.2 Commands

```powershell
cd C:\Vishranth\Projects\Cardion\python
..\.venv\Scripts\python.exe -m cardion_research manifest
..\.venv\Scripts\python.exe -m cardion_research qc
..\.venv\Scripts\python.exe -m cardion_research benchmark
..\.venv\Scripts\python.exe -m cardion_research plots
..\.venv\Scripts\python.exe -m cardion_research verify
# or all of the above:
..\.venv\Scripts\python.exe -m cardion_research all
```

Every stage command (`manifest`, `qc`, `benchmark`, `plots`, `verify`) writes
`artifacts/logs/<stage>_run_metadata.json` containing the interpreter, platform,
package versions, full resolved configuration and its digest, the manifest
digest, output paths and – for the manifest stage – the dataset tree signature
before and after. `all` invokes those stages in order, so each stage still
writes its own metadata file. The CLI maps configuration errors to exit code 2,
a missing dataset to 3, and `PipelineError` to 4; successful commands exit 0.

`verify` re-hashes the dataset read-only and compares it with the digest stored
by the manifest stage, then writes `artifacts/logs/verify_run_metadata.json`
(`verification_outcome`, recorded/current digests, file, directory and byte
counts, hash method and any error). It exits 0 only when the digests match. On
a mismatch, or when no manifest metadata exists, it writes a failed/error
metadata file first and raises `PipelineError` (CLI exit code 4); it never
edits the manifest or the dataset.

### 9.3 Dataset integrity

The dataset is hashed before and after the manifest stage (SHA-256 over every
file's relative path, size and content). If those two signatures differ the
manifest stage **aborts** rather than continuing. `verify` independently
re-hashes the tree against the recorded manifest signature and is now fatal on
mismatch (exit code 4).

| Field | Value |
|---|---|
| Files | 1,604 |
| Directories | 610 |
| Bytes | 934,570,890 |
| Tree digest | `de77a8054542555cd535665e7d48110b965d308ac019b0466e7b699fd60dc7ce` |
| Unchanged after all stages | **yes** (`verify` re-hashed the tree; exit 0) |

The regenerated `verify` run recorded `verification_outcome = "passed"`,
`unchanged = true` and `digest_matches = true`, with both recorded and current
digests equal to `de77a8054542555cd535665e7d48110b965d308ac019b0466e7b699fd60dc7ce`,
and wrote `artifacts/logs/verify_run_metadata.json`. The preserved
`artifacts_pre_remediation/` snapshot was not overwritten or regenerated; its
tree digest remains
`0e7c2e7732f21782e7961cbc7426b0c3ce23616b143dc43302fdab1b9d5d7785`
(59 files, 6 directories, 6,821,341 bytes).

Per-file SHA-256 for all 495 `scg.csv` and 500 `uncalibrated_scg.csv` files is
stored in `artifacts/manifests/recordings.parquet`.

### 9.4 Determinism

* Discovery is sorted; the manifest is sorted by `recording_key`.
* No randomness is used anywhere in the pipeline.
* Filters, detectors and statistics are deterministic functions of their inputs.
* Rebuilding the manifest twice produces byte-identical frames and an identical
  manifest digest (asserted in `test_reproducibility.py`).
* Changing a QC threshold changes the config digest and the flags, but **not**
  the stored measurements (asserted by
  `test_manifest_measurements_are_threshold_independent`).
* Determinism claims cover counts, candidate rates, interval statistics,
  spectral aggregates and the manifest/QC/benchmark tables. `runtime_ms` is
  explicitly **excluded** because timings depend on machine, load and run
  order. The stored post-remediation `all` run records dataset digest
  `de77a805…`, manifest digest `2a01c231…`, 488 analyzable recordings, 7,549
  successful evaluations and a `V2_bandpass@mag` median candidate rate of
  104.6/min. Its observed timings (91.2 s summed across successful runs;
  medians 8.5–17.0 ms per evaluation) are reported as single-run measurements,
  not as reproducible constants.

---

## 10. Open questions for Phase 4 (decisions needed)

1. **Reference signal.** Nothing in this phase can be validated without one.
   Options are (a) acquire a small paired ECG/PPG set, (b) use an existing
   labelled SCG dataset under a compatible licence, or (c) accept that only
   *internal consistency* can be measured. This decides whether Phase 4 can
   report accuracy at all.
2. **`V3` band definition.** A fixed 20–50 Hz band sits exactly on the Nyquist
   boundary for half the corpus. Phase 4 should either define bands as fractions
   of Nyquist or restrict the variant to recordings with adequate rate, and say
   which.
3. **Truncation.** 95.6% of files (473 of 495) end at a 9,999-sample cap. Should
   Phase 4 treat the cap as a censoring point in any statistic it computes?
4. **Causal filtering on device.** The measured 26.9 ms median shift (IQR
   40.3 ms, n = 209 matched candidate peaks) between causal and zero-phase
   filtering must be resolved before offline results are compared with
   on-device output.
5. **Duplicated samples.** `Subject_0072/Recording_001` delivers every sample
   twice. Should such recordings be re-decimated to their content rate before
   analysis, and if so, by what rule? The current benchmark still analyses it at
   the nominal 398.47 Hz rate rather than its ~199 Hz content rate.
6. **Repository decision.** The project root is now an initialised Git
   repository (`master`) with `.gitignore` ignoring `artifacts/`,
   `artifacts_pre_remediation/`, `research/` and `.venv/`, but it has no commits
   yet and all workspace files are untracked; `CARDION/` remains its own
   repository. No commit was made during remediation, so the work is
   reproducible from files but not yet from root history. An initial commit (or
   moving the code) still requires a human decision.
7. **Phase 1 and Phase 2 documents.** `documentation/PHASE_1_REPOSITORY_AUDIT.md`
   and `documentation/PHASE_2_RESEARCH_ARCHITECTURE.md` still do not exist on
   disk; that material exists only in conversation. The remediation record now
   exists as `documentation/PHASE_3_REMEDIATION.md`. If the earlier material is
   meant to be part of the project record, it must be written.

---

## 11. Tests

204 tests, 63.2 s, 0 failures, 0 errors, 0 skipped. Machine-readable record:
`artifacts/logs/pytest_junit.xml` (tests=204, failures=0, errors=0,
skipped=0); console capture in `artifacts/logs/pytest_console.log`.

| Area | What is asserted |
|---|---|
| Config | three-file load, digest stability and sensitivity, unknown keys rejected, run lookup |
| Ingestion | strict parsing, BOM handling, missing columns, non-finite values, non-epoch timestamps, empty files |
| Timestamps | rate estimators, drift detection, gap rule, jitter floor, segment splitting, partial-window regression |
| Amplitude | quantisation step, duplicate runs, clipping fraction, flatline detection, gravity recovery |
| Flags | every threshold boundary, severity ordering, “no exclusion without a reason”, every flag documented |
| Filters | stability, pass/stop gain, zero-phase peak preservation, causal lag > 0, short-signal fallback, biquad recurrence matches `sosfilt` |
| Wavelet | noise reduction, length preservation, level capping, constant-signal no-op |
| Resampling | upsampling refused, anti-aliasing effective, rate validation |
| Peaks | planted-rate recovery, refractory cap, `k` monotonicity, no `heart_rate`/`bpm` attribute, envelope properties |
| Motion | burst detection, segment bounds, minimum-length filtering |
| Manifest | every folder represented, exclusions recorded with reasons, sessions clustered, dtypes, round-trip, digest stability, dataset unmodified |
| Timestamp processing & rates | independent gap segmentation, no cross-gap motion selection/filtering or intervals, recorded-clock peak times, analysed-minute rate definition, invalid-timestamp skips |
| Analysis | variant execution, Nyquist skip reason, empty-result summaries, persisted V6 benchmark diagnostics (including skipped rows), complete 488-row `run_consistency.csv` |
| Pipeline orchestration | verify success metadata, fatal mismatch and manifest preservation, missing manifest, mid-run dataset change, all-stage outputs, benchmark reread failure, unknown variant |
| CLI | `all` command, verify exit 0, mismatch exit 4, invalid command exit 2, missing configs/invalid config exit 2, missing dataset exit 3, missing manifest exit 4 |
| Plots | widest-spread exemplar chosen from the data, skipped runs ignored, recordings with missing runs excluded, empty input still produces a figure |
| Reproducibility | hashing, tree signatures, byte-identical rebuilds, threshold independence |

These tests use synthetic signals only. They verify that the software behaves as
specified. **They are not evidence of detection performance on real data** and
none of them is presented as such.

---

## 12. Artefacts

| Path | Contents |
|---|---|
| `artifacts/manifests/recordings.parquet` / `.csv` | 502 rows, 63 columns, per-file hashes |
| `artifacts/manifests/subjects.parquet` / `.csv` | participant table (kept out of this report) |
| `artifacts/qc/*.csv` | dispositions, flags, platform, device, missing files, exclusion ledger, distributions |
| `artifacts/benchmark/benchmark_runs.parquet` / `.csv` | 7,808 evaluations, 33 columns including V6 diagnostic fields |
| `artifacts/benchmark/variant.csv` | per-run summary |
| `artifacts/benchmark/skip_reasons.csv` | every skip with its reason |
| `artifacts/benchmark/run_consistency.csv` | complete 488-row per-recording spread across runs (no top-200 cap) |
| `artifacts/plots/` | 16 figures |
| `artifacts/plots/exemplar_selection.json` | which recording was used for each signal figure, and why |
| `artifacts/logs/` | per-stage `*_run_metadata.json` (including `verify_run_metadata.json`) plus console logs and pytest JUnit/console records |
| `documentation/figures/` | 13 curated figures referenced above |

Exemplar recordings are chosen programmatically from the manifest, not
hard-coded: largest gap, highest duplicated-sample fraction, longest clean
recording, slowest sampling. The selection is written to
`artifacts/plots/exemplar_selection.json`:

```json
{
  "largest_gap": "Subject_0092/Recording_002",
  "longest_clean": "Subject_0017/Recording_003",
  "most_duplicated_samples": "Subject_0072/Recording_001",
  "slowest_sampling": "Subject_0015/Recording_001"
}
```

---

## 13. Conclusion

Phase 3 produced a working, tested, reproducible research harness and a measured
description of the MSCardio corpus. It also produced a clear warning: **with 16
reasonable preprocessing choices, the candidate rate changes by a median of 84.7
candidate peaks per minute on the same recording across complete runs (95th
percentile 124.5, worst 146.0).** No amount of plotting or tuning resolves that.
Only a reference signal can.

The pipeline is ready for a labelled dataset. It is not ready to claim a
heartbeat.

The Phase 1 remediation is complete and stops here. The next phase is not
started and requires explicit human approval; the reference-signal decision in
§ 10.1 remains open.
