# CARDION – Phase 3 Remediation Record

**Date:** 2026-12-15
**Phase:** Phase 1 – Research Pipeline Remediation
**Status:** complete and verified. The next phase (Phase 2) has **not** been
started and awaits explicit human approval.
**Scope:** experimental, non-medical research only. No blood-pressure work,
model training, Android/Kotlin code, wrist processing, new sensors, UI, cloud
service, or new medical claims was added.

The remediation addressed every finding in `documentation/PHASE_3_AUDIT.md` on
top of the existing reproducible Python signal-processing pipeline. The
original pre-remediation artefacts remain preserved unchanged in
`artifacts_pre_remediation/`. The dataset under `research/MSCardio/MSCardio`
was treated as read-only and was not modified.

---

## 1. Issues fixed

| Audit issue | Correction implemented | Evidence / regression check |
|---|---|---|
| **A1** headline spread used the top-200 rows instead of the stated population | The report now states the spread for the stated complete-16-run population (235 recordings: median **84.7/min**, p95 **124.5**, max **146.0**) and separately for all 488 recordings with ≥1 successful run (median **86.8/min**, p95 **123.0**, max **146.0**). The worst-case recording is now reported correctly as `Subject_0082/Recording_006` (15.6 to 161.7/min). `run_consistency.csv` is no longer `.head(200)` and contains all **488** rows. | `analysis/summaries.py`; `tests/test_analysis.py::test_run_consistency_csv_is_not_truncated`; regenerated `artifacts/benchmark/run_consistency.csv` |
| **B1** runtime numbers were stale | Report timings were refreshed from the regenerated benchmark: **91.2 s** summed per-run processing time (successful runs) and medians **8.5–17.0 ms** per evaluation. The report now explicitly states that runtime is machine-/run-dependent and excludes `runtime_ms` from determinism claims. | Regenerated `artifacts/benchmark/benchmark_runs.parquet`; report §6, §7.2, §9.4 |
| **C1** duplicated-sample metric was called “triples” | Corrected everywhere to consecutive sample **pairs** that are float-equal after CSV parse. `Subject_0072/Recording_001` has fraction **0.5** with the differ/same alternation pattern, consistent with each value delivered twice. | `configs/qc.yaml`; `qc/signal.py`; report §4.4 and §5.6 |
| **D1** DSP ignored recorded timestamps and filtered through gaps | Added timestamp-aware validation and gap segmentation. Recordings are split where `dt > max(qc.gap_rel_factor / fs_hz, qc.gap_abs_floor_s)`. Motion selection, preprocessing/filtering and detection now run independently on each gap-free segment. Peak times/intervals use the recorded `seconds_elapsed` axis, no interval is formed across a gap, and analysed duration is the sum of segment timestamp spans. Missing, non-finite, non-monotonic or duplicate timestamps are skipped with recorded reasons. | `analysis/recording.py`; `dsp/peaks.py`; `tests/test_timestamp_processing.py`; report §4.4, §5.2, §7.2 |
| **E1** `verify` did not enforce anything and wrote no artefact | `stage_verify` now re-hashes the dataset read-only, writes `artifacts/logs/verify_run_metadata.json` with outcome/digests/counts/hash method/error, exits 0 only on match, and on mismatch writes `verification_outcome="failed"` then raises `PipelineError` (CLI exit 4). A missing manifest writes `verification_outcome="error"` then fails. Manifest and dataset are never edited by `verify`. | `pipeline.py`; `tests/test_pipeline.py`; `tests/test_cli.py`; current metadata has `verification_outcome="passed"` |
| **F1** V6 diagnostics were computed and discarded | Added `rejected_fraction`, `n_valid_segments`, `segment_start_sample` and `segment_stop_sample` to the benchmark schema (33 columns). Skipped V6 rows retain rejection diagnostics where computed. `qc=config.qc` is passed into `run_single`. Report now describes the measured rejection/retention trade-off. | `analysis/benchmark.py`; `tests/test_analysis.py::test_benchmark_persists_v6_diagnostics`, `test_benchmark_preserves_skipped_v6_diagnostics` |
| **G1** orchestration and CLI were untested | Added tests for all stage orchestration paths, run-metadata writes, fatal verification mismatch, missing manifest, mid-run dataset change, benchmark re-read failure, unknown variant, and CLI exit codes/commands. | `tests/test_pipeline.py` (7 tests); `tests/test_cli.py` (8 tests); `tests/test_timestamp_processing.py` (6 tests) |
| **H1** sampling-rate wording around 100 Hz | Corrected counts: **239** > 100 Hz, **255** < 100 Hz, **1** exactly 100.00 Hz; 52 recordings lie in 99.9–100.1 Hz. V3 has 236 successful and 252 Nyquist-skipped runs. | Report §7.1; regenerated manifest/benchmark |
| **H2** truncation percentage | Corrected to **473/495 = 95.6%** at the 9,999-sample cap. | Report §10.3 and manifest |
| **H3** template detector description | Corrected to one global median template built from adaptive seeds, matched by `|correlate(x, template)|` scaled by local RMS; not a running template and not variance-normalised cross-correlation. | `dsp/peaks.py`; report §5.2 |
| **H4** “refracted” typo | Corrected to **refractory** in detector docs/report. | `dsp/peaks.py`; report |
| **H5** rate definition | Documented and implemented as **`n_candidate_peaks × 60 / analyzed_duration_s`**, where analysed duration is the elapsed timestamp span of the analysed segment(s), not first-to-last peak span. | `dsp/peaks.py::PeakResult.candidate_rate_per_min`; `tests/test_timestamp_processing.py::test_candidate_rate_is_peaks_per_analysed_minute`; report §7.2 |
| **H6** platform casing | Report now uses stored lowercase labels `ios` / `android`, with the single missing-metadata row called out explicitly (`Subject_0087/Recording_001`). | Report §7.4; manifest |
| **H7** causal-vs-zero matching tolerance exceeded refractory period | Tightened matching tolerance in `plots/signal_plots.py` from 0.4 s to **0.25 s** (below the 0.30 s refractory period). Regenerated result: **n = 209** matched peaks, median **+26.9 ms**, IQR **40.3 ms**, 10.0% earlier. | `plots/signal_plots.py`; report §7.7 and §10.4; regenerated figure |
| **H8** interpretation stated too strongly | Added hypothesis qualifiers and persisted V6 retention statistics supporting the selection-effect caveat; V6 regularisation is not treated as correctness. | Report §7.2, §7.3, §8.6 |
| **H9** claim that every stage writes metadata was false for `verify` | Now true: `verify_run_metadata.json` is written, including on mismatch/missing-manifest paths. Report and remediation record describe it. | `pipeline.py`; `artifacts/logs/verify_run_metadata.json`; report §9.2–§9.3 |
| **H10** lockfile overclaimed as a complete portable environment | Added caveats: `pip freeze` pins versions but has no hashes; generated on CPython 3.14.5 / Windows `win_amd64`; `pyproject.toml` declares `>=3.11`, but only the recorded platform was tested. | Report §9.1 |
| **H11** `run_consistency.csv` description | Updated to complete **488-row** table; removed top-200 truncation. | `analysis/summaries.py`; report §7.5 and §12; regression test |
| **H12** duplicate metric wording in config/code | Corrected `qc.yaml` rationale and `duplicate_runs` docstring to consecutive sample pairs, float-equal after CSV parse. | `configs/qc.yaml`; `qc/signal.py` |
| **H13** stale runtime cells | All 16 runtime cells refreshed from regenerated artefacts and marked machine/run-specific. | Report §7.2 |
| **H14** analyzable count included flagged recordings | Report explicitly states that the 488 analyzable recordings include 7 `analyzed_with_flags` plus 481 `analyzed`; 14 are excluded before benchmarking. | Report §6 |

Additional consistency fix made during final review: V6 motion rejection is now
also evaluated independently inside every gap-free timestamp segment, so no
rolling motion window spans a recording gap. The gap-free selected interval is
then filtered and detected independently. This was added after the first
regeneration and the full pipeline was run again; all numbers in the report and
this record come from that final `all` run.

---

## 2. Files modified or created

| Path | Change and reason |
|---|---|
| `python/cardion_research/pipeline.py` | `stage_verify` now writes verification metadata, records relayed manifest/current digests and counts, and raises `PipelineError` on mismatch or missing manifest before CLI maps it to exit 4; read-only with respect to dataset and manifest. |
| `python/cardion_research/analysis/recording.py` | Timestamp-aware rewrite: `TimestampError`, `TimestampSegments`, `timestamp_segments`, per-segment motion selection/filtering/detection, within-segment peak intervals, recorded-clock times, count-based analysed-minute rate, time-weighted spectra, explicit invalid-timestamp skip reasons. |
| `python/cardion_research/dsp/peaks.py` | Added `analyzed_duration_s`/`candidate_rate_per_min`, `time_axis_s` support through `detect` and both detectors, timestamp-based peak times/intervals/duration, and corrected detector documentation. |
| `python/cardion_research/analysis/benchmark.py` | Added four V6 diagnostic columns to `RESULT_COLUMNS`, populated them from outcome notes (including skipped rows), and passed `qc=config.qc` into `run_single`. |
| `python/cardion_research/analysis/summaries.py` | Removed `.head(200)` from `run_consistency.csv` so all 488 rows are written. |
| `python/cardion_research/qc/signal.py` | Corrected `duplicate_runs` docstring to consecutive sample pairs, float-equal after CSV parse. |
| `python/cardion_research/plots/signal_plots.py` | Tightened causal-vs-zero-phase peak matching tolerance to 0.25 s (< 0.30 s refractory) for valid matches. |
| `python/configs/qc.yaml` | Corrected duplicated-sample rationale wording to consecutive sample pairs. |
| `python/tests/conftest.py` | Set `MPLBACKEND=Agg` for headless plotting tests and added `prepare_project` test-project helper. |
| `python/tests/test_analysis.py` | Added V6 benchmark diagnostic persistence tests and complete `run_consistency.csv` test; updated existing analysis tests for the new `qc` keyword and required V6 columns. |
| `python/tests/test_pipeline.py` | **New:** orchestration/stage tests including verify metadata/fatal mismatch/missing manifest, mid-run dataset change, all-stage outputs, benchmark re-read failure, unknown variant. |
| `python/tests/test_cli.py` | **New:** CLI command and exit-code tests. |
| `python/tests/test_timestamp_processing.py` | **New:** timestamp-aware gap segmentation, no cross-gap intervals, per-gap motion selection, rate definition, recorded-clock times, invalid timestamp skips, too-few-timestamps error. |
| `documentation/PHASE_3_SIGNAL_PROCESSING_REPORT.md` | Corrected all audit findings A1/B1/C1/H1–H14, updated every regenerated quantitative result, test count, verification behaviour, determinism scope, and remaining limitations. |
| `documentation/PHASE_3_REMEDIATION.md` | **New:** this remediation record with fixes, files, tests, verification, digest comparison, benchmark corrections and limitations. |
| `artifacts/` and `documentation/figures/` | Regenerated by the final post-remediation `python -m cardion_research all --quiet` run: manifests, QC tables, benchmark tables, 16 plots (13 curated copies), stage metadata and logs. |
| `artifacts_pre_remediation/` | **Not modified; preserved as the byte-identical pre-remediation snapshot.** |
| `research/` and `CARDION/` | **Not modified.** |

No dataset or large artefact file was committed. The root Git repository was
initialised before editing but still has no commits; all workspace files remain
untracked, so no commit was created during remediation.

---

## 3. New tests and test counts

* **Original (baseline before remediation):** 180 tests.
* **Final (after remediation):** **204 tests**.
* **New tests added:** **24**.

The 24 new tests are:

**`python/tests/test_pipeline.py` (7):**
1. `test_stage_verify_success_writes_metadata`
2. `test_stage_verify_mismatch_is_fatal_and_preserves_manifest`
3. `test_stage_verify_missing_manifest_fails_and_records_error`
4. `test_manifest_stage_aborts_if_dataset_changes_mid_run`
5. `test_all_stages_write_metadata_and_expected_outputs`
6. `test_stage_benchmark_records_reread_failure_path`
7. `test_stage_benchmark_rejects_unknown_variant`

**`python/tests/test_cli.py` (8):**
1. `test_cli_all_runs_normally_and_writes_verification_metadata`
2. `test_cli_verify_exit_0_when_unchanged`
3. `test_cli_verify_exit_4_on_mismatch`
4. `test_cli_invalid_command_is_rejected_by_argparse`
5. `test_cli_missing_configs_dir_returns_2`
6. `test_cli_invalid_config_returns_2`
7. `test_cli_missing_dataset_returns_3`
8. `test_cli_missing_manifest_returns_4`

**`python/tests/test_analysis.py` (3 new):**
1. `test_run_consistency_csv_is_not_truncated`
2. `test_benchmark_persists_v6_diagnostics`
3. `test_benchmark_preserves_skipped_v6_diagnostics`

**`python/tests/test_timestamp_processing.py` (6):**
1. `test_gap_recording_is_split_into_independent_segments`
2. `test_motion_variant_selection_is_independent_per_gap_segment`
3. `test_candidate_rate_is_peaks_per_analysed_minute`
4. `test_peak_times_use_recorded_time_axis`
5. `test_timestamp_validation_rejects_invalid_or_missing_values`
6. `test_timestamp_segments_reports_too_few_timestamps`

### Full-suite result

Command from `C:\Vishranth\Projects\Cardion\python`:

```powershell
..\.venv\Scripts\python.exe -m pytest -q --junitxml=..\artifacts\logs\pytest_junit.xml
```

Observed result: exit code **0**, **204 passed, 0 failed, 0 errors, 0 skipped**;
JUnit XML records `tests=204`, `failures=0`, `errors=0`, `skipped=0`,
`time=63.200`. Console capture is `artifacts/logs/pytest_console.log`;
machine-readable record is `artifacts/logs/pytest_junit.xml`.

These tests use synthetic signals and verify software behaviour. They are not
evidence of heartbeat detection performance on real data.

---

## 4. Verification and exit-code behaviour

The final end-to-end run was:

```powershell
cd C:\Vishranth\Projects\Cardion\python
..\.venv\Scripts\python.exe -m cardion_research all --quiet
```

It exited **0** after writing manifests, QC tables, benchmark tables, plots and
stage metadata, and printed `Dataset unchanged since manifest: True` with
`verification_outcome="passed"` in `artifacts/logs/verify_run_metadata.json`.
`verify` itself re-hashes the dataset read-only and never writes the manifest
or dataset. A separate `verify --quiet` run on the unchanged dataset exited 0
with the same metadata outcome.

| Scenario | Behaviour | Covered by |
|---|---|---|
| Valid `verify`, dataset unchanged | Writes `verify_run_metadata.json` with `verification_outcome="passed"`, `unchanged=true`, `digest_matches=true`; exits **0** | `test_stage_verify_success_writes_metadata`, `test_cli_verify_exit_0_when_unchanged` |
| `verify`, dataset digest mismatch | Writes `verification_outcome="failed"` metadata first, leaves manifest/dataset unchanged, raises `PipelineError`, CLI exits **4** | `test_stage_verify_mismatch_is_fatal_and_preserves_manifest`, `test_cli_verify_exit_4_on_mismatch` |
| `verify`, missing manifest metadata | Writes `verification_outcome="error"` metadata, raises `PipelineError`; CLI exits **4** | `test_stage_verify_missing_manifest_fails_and_records_error`, `test_cli_missing_manifest_returns_4` |
| Invalid CLI command | Argparse rejection (SystemExit code **2**) | `test_cli_invalid_command_is_rejected_by_argparse` |
| Missing configs directory / invalid config | Configuration error; exits **2** | `test_cli_missing_configs_dir_returns_2`, `test_cli_invalid_config_returns_2` |
| Missing dataset | Dataset error; exits **3** | `test_cli_missing_dataset_returns_3` |
| Successful `all` / other stage commands | Exit **0**; metadata written for each stage | `test_cli_all_runs_normally_and_writes_verification_metadata`, `test_all_stages_write_metadata_and_expected_outputs` |
| Dataset changes during manifest stage | Manifest stage aborts with `PipelineError` (CLI exit **4**) | `test_manifest_stage_aborts_if_dataset_changes_mid_run` |
| Benchmark cannot re-read a recording | Emits `reread_failed:` error rows for all 16 runs rather than silently skipping | `test_stage_benchmark_records_reread_failure_path` |
| Unknown variant | Recorded skipped outcome | `test_stage_benchmark_rejects_unknown_variant`, `test_run_single_unknown_variant_is_skipped` |

---

## 5. Dataset and snapshot integrity comparison

| Item | Before / expected | Current / verified | Result |
|---|---|---|---|
| Dataset tree digest (`research/MSCardio/MSCardio`) | `de77a8054542555cd535665e7d48110b965d308ac019b0466e7b699fd60dc7ce` (manifest `dataset_signature_before`) | `de77a8054542555cd535665e7d48110b965d308ac019b0466e7b699fd60dc7ce` (`verify` current digest) | **Identical; unchanged** |
| Dataset files / directories / bytes | 1,604 / 610 / 934,570,890 | 1,604 / 610 / 934,570,890 | Identical |
| Verification outcome | — | `verification_outcome="passed"`, `unchanged=true`, `digest_matches=true`; exit 0 | Passed |
| Manifest digest | `2a01c231115a454003e727d20aac09598c10a2fd8c2a83eb72b39c8d542ed65f` | `2a01c231115a454003e727d20aac09598c10a2fd8c2a83eb72b39c8d542ed65f` | Identical |
| Config digest | `cf9fc12429de97ced3274090b5fe283379bf268e35f5d59665ea3f5d92cd4a8b` | `cf9fc12429de97ced3274090b5fe283379bf268e35f5d59665ea3f5d92cd4a8b` | Unchanged |
| Preserved `artifacts_pre_remediation/` tree digest | `0e7c2e7732f21782e7961cbc7426b0c3ce23616b143dc43302fdab1b9d5d7785` (59 files, 6 dirs, 6,821,341 bytes) | Same digest and counts | **Preserved; never overwritten** |

`verify_run_metadata.json` also records 1,604 recorded/current files, 610
recorded/current directories, 934,570,890 recorded/current bytes, the SHA-256
hash algorithm, and the manifest run metadata path. The dataset was hashed
read-only; no dataset, reference-repository or `CARDION/` files were changed.

---

## 6. Benchmark corrections and regenerated results

### 6.1 Coverage and evaluation counts

* Grid: 488 analyzable recordings × 16 runs = **7,808 evaluations**.
* Outcomes: **7,549 `ok`**, **259 `skipped`** with recorded reasons.
* The 488 analyzable recordings include **481 `analyzed` + 7
  `analyzed_with_flags`**; 14 recordings are excluded before benchmarking.
* V3 (`V3_morph@mag`): **236** ok, **252** skipped by Nyquist guard (48.4%
  coverage). V4: 482 ok / 6 skipped. V6: 487 ok / 1 skipped.
* Skip categories: 258 `filter_design` runs across 252 recordings, plus 1
  `no_motion_free_segment` (`Subject_0070/Recording_001`).
* Benchmark schema now has **33 columns**, including the four V6 diagnostic
  fields.

### 6.2 Corrected headline spread and worst cases

The pre-remediation report quoted 111.6/128.6/148.5 from the truncated top-200
`run_consistency.csv`. The corrected post-remediation values, re-derived from
`benchmark_runs.parquet`, are:

| Population | n | Median spread | p95 | Max |
|---|---|---|---|---|
| Recordings with all 16 successful runs | 235 | **84.7/min** | **124.5** | **146.0** |
| Recordings with ≥1 successful run | 488 | **86.8/min** | **123.0** | **146.0** |

`run_consistency.csv` is complete with 488 rows (235 with `runs == 16`).
Worst case is `Subject_0082/Recording_006`: 15.6/min under `V0_raw@mag` versus
161.7/min under `V6_motion@mag` (factor 10.4). Other large cases:
`Subject_0082/Recording_007` 6.6 vs 152.0/min (factor 23.0) and
`Subject_0062/Recording_002` 13.1 vs 114.9/min. Spearman ρ between
`V0_raw@mag` and `V2_bandpass@mag` is 0.632 (n=488); median absolute difference
is 7.2/min.

### 6.3 Candidate-rate definition and regenerated medians

Candidate rate is now **`n_candidate_peaks × 60 / analyzed_duration_s`**, with
analysed duration the sum of within-segment timestamp spans (excluding gaps),
not a first-to-last peak span. This changed all rate statistics; the complete
table is in report §7.2. Selected medians (candidate peaks/min):

`V0_raw@mag` 40.0; `V1_detrend@mag` 60.7; `V2_bandpass@mag` 104.6;
`V3_morph@mag` 116.4; `V4_altband@mag` 104.7; `V5_wavelet@mag` 84.9;
`V6_motion@mag` 119.7; `V7_template@mag` 104.5; `V0_raw@x/y/z`
87.4/93.3/107.7; `V2_bandpass@x/y/z` 88.5/91.4/107.5;
`V2_bandpass@mag_k0.5` 120.0; `V2_bandpass@mag_k1.5` 82.3.

The 40–180/min window-membership table was also recomputed: V6 100.0%,
V7 99.6%, k=0.5 92.2%, V2 78.7%, k=1.5 68.9%, V0 raw 50.0%.

### 6.4 V6 persisted diagnostics

Across the 487 successful V6 runs, `rejected_fraction` has median **0.039**
(p05 0.000, p95 0.140, max 0.369). The fraction of samples actually retained
for analysis (`n_samples_analyzed / n_samples`, reflecting selection of only
the longest clean contiguous segment) has median **93.6%** (p05 **37.9%**);
**121/487** runs retain <75% and **64/487** retain 100%. Valid-segment counts:
one segment in 360 runs, two in 82, three in 37, four in 7, five in 1. The one
skipped recording (`Subject_0070/Recording_001`) records
`rejected_fraction=0.249`, `n_valid_segments=0`, and skip reason
`no_motion_free_segment`.

### 6.5 Timestamp-specific examples and other corrected figures

* `Subject_0092/Recording_002` (6.077 s dropout) has timestamp segments
  `0:2989` and `2989:9999`; analysed duration is **99.5081 s** (105.585 s total
  span minus gap), no cross-gap peak intervals are formed, and V6 selects
  sample bounds `7604:9748` (21.331 s) after independent per-gap motion
  selection.
* Sampling-rate counts around the V3 threshold: 239 >100 Hz, 255 <100 Hz, 1
  exactly 100.00 Hz; 52 recordings in 99.9–100.1 Hz.
* Truncation at 9,999 samples: 473/495 = **95.6%**.
* Platform medians for `V2_bandpass@mag` (now shown with stored lowercase
  labels): `ios` n=457, median **105.7/min** (p05–p95 13.1–132.8), median fs
  99.9 Hz; `android` n=30, median **84.1/min** (17.5–124.8), median fs
  204.9 Hz; missing-metadata row n=1, median **19.9/min**, fs 207.5 Hz.
* Spectral medians: dominant frequency for `V2` **1.0003 Hz**; cardiac-band
  ratio **0.204** (`V2`) and **0.201** (`V0`); `V3` ratio ≈1.3×10⁻¹⁴.
* Causal-vs-zero-phase matching with **0.25 s** tolerance: **n = 209**,
  median **+26.9 ms**, IQR **40.3 ms**, **10.0%** earlier than zero-phase.
* Runtime from the final run: **91.2 s** summed for successful runs; median
  **8.5–17.0 ms** per recording per run across variants. These contain no
  reproducibility claim.

---

## 7. Updated reports and artefact locations

| Location | Contents |
|---|---|
| `documentation/PHASE_3_SIGNAL_PROCESSING_REPORT.md` | Corrected Phase 3 report with regenerated numbers, audit fixes, verification evidence, test counts and limitations. |
| `documentation/PHASE_3_REMEDIATION.md` | This remediation record. |
| `documentation/PHASE_3_AUDIT.md` | Preserved original independent audit (historical findings; not modified). |
| `documentation/figures/` | 13 curated regenerated figures referenced by the report. |
| `artifacts/manifests/` | Regenerated manifest tables for 502 recordings. |
| `artifacts/qc/` | Regenerated QC/disposition/flag/summary tables. |
| `artifacts/benchmark/` | Regenerated 7,808-row benchmark tables with 33 columns, variant summaries, skip reasons, complete 488-row `run_consistency.csv`. |
| `artifacts/plots/` | 16 regenerated figures plus `exemplar_selection.json`. |
| `artifacts/logs/` | Regenerated stage metadata (`*_run_metadata.json`, including `verify_run_metadata.json`), console logs, and `pytest_junit.xml`. |
| `artifacts_pre_remediation/` | Preserved original snapshot, never overwritten or regenerated. |

---

## 8. Remaining limitations and unresolved issues

1. **No ground truth:** MSCardio has no ECG, PPG, beat annotations or blood
   pressure. No accuracy, sensitivity, specificity or error metric can be
   reported; all detections are candidate peaks and all rates are candidate
   peaks per minute of analysed signal, never validated heartbeats or BPM.
   No variant or parameter is declared best or optimal.
2. **Inferred units and undocumented preprocessing:** acceleration units
   (assumed m/s²) are inferred from gravity magnitude, not documented. The
   provenance/filtering state of the supplied `scg.csv` is unknown.
3. **V3 Nyquist boundary:** the fixed 20–50 Hz band remains arbitrary near
   the 100 Hz sampling boundary; 52 recordings lie between 99.9 and 100.1 Hz
   where a tiny rate-estimate difference flips the V3 run/skip decision.
4. **Truncation/censoring:** 473 of 495 primary files end at the 9,999-sample
   cap; treating them as ordinary complete recordings remains an unresolved
   design choice for a later phase.
5. **Duplicated recording not decimated:** `Subject_0072/Recording_001`
   delivers each sample twice (~199 Hz content at nominal 398.47 Hz); the
   benchmark still analyses it at nominal rate because a re-decimation rule is
   not yet decided.
6. **Motion proxy unvalidated:** no gyroscope is available; motion is a
   rolling-RMS heuristic. V6's regularity gain comes with measurable sample
   retention loss (median 93.6%, p05 37.9%, 121/487 <75%) and may be a selection
   effect. The diagnostic fields make that trade-off auditable but do not
   validate the proxy.
7. **Runtime non-determinism:** timings are machine-, load- and run-dependent.
   The report excludes `runtime_ms` from determinism claims; deterministic
   checks cover counts, rates, tables and hashes only.
8. **Environment portability:** the lock file was generated with `pip freeze`
   on CPython 3.14.5 / Windows `win_amd64`, has no hashes, and does not prove
   compatibility across all Python versions allowed by `requires-python =
   ">=3.11"`.
9. **Version control/history:** the root Git repository exists on `master` but
   has **no commits**; all workspace files remain untracked. No automatic commit
   was made, so file-based reproducibility is not yet backed by root history.
   `CARDION/` remains a separate repository.
10. **Earlier phase documents:** `documentation/PHASE_1_REPOSITORY_AUDIT.md` and
    `documentation/PHASE_2_RESEARCH_ARCHITECTURE.md` still do not exist on disk;
    the remediation record is `documentation/PHASE_3_REMEDIATION.md`.
11. **No follow-on phase started:** blood pressure, ML, Android/Kotlin, wrist
    processing, new sensors, UI, cloud, medical claims, and Phase 2 work were
    not started. Phase 2 requires explicit human approval.
