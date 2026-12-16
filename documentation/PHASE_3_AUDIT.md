# CARDION — Phase 3 Audit

**Date:** 2026-12-15
**Scope:** the Phase 3 work documented in `documentation/PHASE_3_SIGNAL_PROCESSING_REPORT.md`, the `python/cardion_research` package, configs, tests, and the artefacts under `artifacts/`.
**Type:** independent review. No files were modified by this audit; verification was read-only plus a re-run of the test suite and `verify`.
**Status:** findings only. Remediation (if approved) is a separate step. Phase 4 is not started.

Constraints under which the audit was done and must remain: the dataset
(`research/MSCardio`) is treated as read-only; no reference repository is touched;
no blood-pressure functionality; no model training; no Phase 4.

Legend for finding IDs = remediation priorities in the plan that accompanies this audit.

---

## 1. Method

The following were performed and/or consulted:

* `pytest` re-run: **180 tests, 0 failures, 0 errors, 0 skipped** (my run 27.2 s; stored JUnit record says 12.4 s).
* `python -m cardion_research verify` → `Dataset unchanged since manifest: True`, exit code 0.
* Every numeric claim in the report re-derived from `artifacts/manifests/recordings.parquet`, `artifacts/qc/*.csv`, `artifacts/benchmark/*` and run-metadata JSON.
* Source read of every module cited in the report (`pipeline.py`, `cli.py`, `dsp/*`, `qc/*`, `io/*`, `analysis/*`, `plots/*`), plus configs and tests.
* Runtime of all 16 runs recomputed from the stored `benchmark_runs.parquet`.

What the audit did **not** do: install on a clean machine; review the raw dataset
beyond targeted spot checks; re-run the full benchmark (artefacts were used as-is).

---

## 2. Findings

### Severity 1 — report inaccurate on its headline number

**A1. The headline "run spread" statistic is not computed on the stated population.**
Report §1 (lines 20–25), §7.5 (lines 491–493), §9.4 (lines 643–645) and §13 (lines 744–748)
all state that, across the **235 recordings that completed all 16 runs**, the median spread
between the lowest and highest candidate rate is **111.6/min (p95 128.6, max 148.5)**.

Truth, recomputed from `artifacts/benchmark/benchmark_runs.parquet`:

| Population | n | median spread | p95 | max |
|---|---|---|---|---|
| 16 complete runs | 235 | **84.1** | 125.4 | 148.5 |
| ≥1 ok run | 488 | 86.6 | 124.0 | 148.5 |
| `run_consistency.csv` (the file behind "111.6") | 200 | 111.6 | 128.6 | 148.5 |

`artifacts/benchmark/run_consistency.csv` is written by `analysis/summaries.py:256` as
`run_consistency(...).head(200)` — the **200 largest spreads**, of which only **89** have
all 16 runs (109 have 15, 2 have 14). So the number 111.6 is the median of a top-200
winner's selection, mislabelled as the population of complete runs.

Downstream prose is affected: "more than 100 candidate peaks per minute on the same
recording" (§13) is not supported by any of the three populations. The honest statement is
roughly: median spread ≈ 84–87/min; worst case 148.5/min. The *qualitative* conclusion —
the choice of pipeline dominates the output — survives; the quantitative headline does not.

**B1. Reported runtime figures are stale.** Report §6 (lines 363–366: "summed 50.5 s;
median 4.4–8.9 ms per run") and the §7.2 runtime column (lines 410–425) do not match the
stored artefacts. From `benchmark_runs.parquet` (`status == 'ok'`): total **43.7 s**;
medians: `V0_raw@mag` 4.48, `V0_raw@x/y/z` 4.02/4.05/4.01, `V1_detrend@mag` 4.78,
`V2_bandpass@mag` 6.63, `V2@mag_k0.5` 6.54, `V2@mag_k1.5` 6.46, `V2@x/y/z` 6.29/6.43/6.39,
`V3_morph@mag` 6.26, `V4_altband@mag` 6.58, `V5_wavelet@mag` 7.23, `V6_motion@mag` 8.07,
`V7_template@mag` 8.25 ms. The report's numbers match an earlier, superseded run.
Related: §9.4's "same benchmark aggregates" cannot include timings, which are
machine-dependent; the determinism claim should be scoped to counts, rates and aggregates
excluding `runtime_ms`.

**C1. The duplicated-sample metric is misdescribed everywhere — it is a pair test, not a "triple".**
Implementation (`qc/signal.py:58–71`): `np.all(np.diff(xyz, axis=0) == 0)` → fraction of
consecutive *samples* equal to the previous sample.
Wording defect appears in: report §4.4 (line 224, "byte-identical … triples"), §5.6
(line 323–335, table row), `configs/qc.yaml` (lines 49–51), the `duplicate_runs` docstring
(`qc/signal.py:59`), and `QCConfig` commentary context.
The data decide: `Subject_0072/Recording_001` has 0.5 identical consecutive pairs with the
pattern differ/same/differ/same (`x = [0.9753, 0.7807, 0.7807, …]`), i.e. each value is
delivered twice and the content rate is ~199 Hz at a nominal 398 Hz. The measurement itself
and the conclusion ("delivered twice") are correct; the word "triples" is wrong, and a
triple-based implementation would score this recording 0% — silently defeating the flag.
Also: values are float-equal after CSV parse, not byte-identical.

---

### Severity 2 — implementation / verification gaps

**D1. The DSP ignores recorded timestamps; gaps are filtered straight through.**
`dsp/peaks.py:84-98` builds peak times as `indices / fs_hz` (median rate), and
`analysis/benchmark.py:107` passes the scalar `fs_median_hz` into every filter/detector.
`seconds_elapsed` and `time` are parsed, validated, and stored, but never used after ingest.
Consequences:

* **Real discontinuity, confirmed:** `Subject_0092/Recording_002` has a 6.077 s dropout at
  t ≈ 29.74 s (`duration_s` 105.58; 9,999 samples at a nominal 100.46 Hz → 99.53 s of
  sample-index time — the 6.05 s difference is exactly the gap). All 16 runs report `ok`. Candidate times are shifted by up to ~6.1 s
  relative to the recording clock; interval statistics absorb a spurious ~6 s interval;
  interval CVs come out at 1.14–2.12 across variants; reported rates run ~6% high; and the
  6.08 s hole is filtered through with a zero-phase filter (i.e., both sides of the gap
  influence each other across the hole).
* The same compression applies, in proportion to their jitter/rate-slope, to every recording;
  it is invisible in uniform 100 Hz iOS data but systematic for the jitter flag
  (`Subject_0021/Recording_003`, CV 0.165; `Subject_0034/Recording_002`, CV 0.128;
  `Subject_0092/Recording_002`, CV 5.745 vs corpus median 5.0e-5) and for any recording with
  non-uniform sampling under the equal-spacing assumption.
* Report §4.4 describes the gap as a *finding*, but does not disclose that the benchmark
  analyses it as if it were continuous. `n_samples_analyzed` = samples used, not seconds of
  usable signal.

This is a design decision, not a coding slip, so it is raised as a decision: see D in the
remediation plan. Note any change here **invalidates parts of artefacts** and requires a
full re-run plus report regeneration.

**E1. `verify` does not enforce anything and leaves no artefact.**
`cli.py:126-128`: `stage_verify` returns 0 regardless; `pipeline.py:367-391` prints
`Dataset unchanged since manifest: <bool>` and returns a dict that is discarded. There is no
`artifacts/logs/verify_run_metadata.json`, even though report §9.2 says "Every stage writes
`<stage>_run_metadata.json`". Report §9.3's "If the two signatures differ the pipeline
aborts" is true only for the *manifest* stage (before/after digests). A tampered dataset
passes `verify` silently with exit code 0 and only a stdout line as evidence.

**F1. V6's diagnostics are computed and then discarded.**
`analysis/recording.py:118-119` puts `rejected_fraction`, `n_valid_segments`,
`segment_start_sample`, `segment_stop_sample` into `RunOutcome.notes`;
`analysis/benchmark.py:115-129` copies only fixed columns into the result row — `notes` is
never written. The report (§5.4, §7.2, §8.6) discusses the rejection-coverage trade-off
without any data: from `n_samples_analyzed / n_samples`, V6 keeps a median **93.6%** of
samples (p05 **37.9%**; best 100%; **121/487** runs keep <75%; 64/487 keep 100%). These
figures are inferable only by inference, not from any recorded field; the per-run rejection
fraction belongs in the benchmark table.

**G1. Orchestration and CLI are untested.** 180 passing tests cover units in isolation, but
nothing exercises `stage_manifest`, `stage_qc`, `stage_benchmark`, `stage_plots`,
`stage_verify` or `cli.main`. In particular there is:

* no test that `verify` exits non-zero on a mismatched digest (there is nothing to test — it
  cannot fail today),
* no test that `stage_manifest` raises when the tree changes mid-run,
* no test of the benchmark re-read failure path (`reread_failed:`),
* no test of exit codes (0/2/3/4),
* no test that run-metadata files are written per stage.

Report §11's table is accurate about what is asserted but should state this explicitly.

---

### Severity 3 — minor inaccuracies and clarifications

| ID | Location | Claim | Finding |
|---|---|---|---|
| H1 | §7.1, line ~398 | "239 just above 100 Hz and 256 just below" | 239 > 100; **255** < 100; **1 == 100.00** (the recording V3 skips: "high cutoff 50.0 Hz is at or above Nyquist 50.000 Hz"). 239+256+1 = 495 missing from the sum. |
| H2 | §10.3, line 660 | "94% of files end at a 9,999-sample cap" | 473/495 = **95.6%** (§3.2 is right). |
| H3 | §5.2, lines 290–291 | "a running … beat template … normalised cross-correlation" | One **global** median template from adaptive seeds; `|correlate(x, template)|` scaled by local RMS — not running, not variance-normalised. Report wording overstates method. |
| H4 | §5.2 line 289; `dsp/peaks.py:9` | "refracted" | typo for **refractory**. |
| H5 | §7.2; `peaks.py:43-48` | "median candidate peaks/min" | Rate is `(n−1)·60 / (t_last − t_first)` — a first-to-last-peak span rate, not per analysed minute. For sparse runs this is materially different (e.g. `V0_raw@mag`: 43.9 vs 39.1). Unstated in report and artefacts. |
| H6 | §7.4, §3.1, platform tables | "iOS"/"Android" | stored as `ios`/`android` (cosmetic). |
| H7 | §7.7 (verified numbers) | "+27 ms median (IQR 40 ms, n=221)" | Numbers reproduce (26.87 / 40.3 / 221, and 12.7% of matches are *earlier*), but matching tolerance is 0.4 s (`plots/signal_plots.py:314`), **larger than the 0.3 s refractory period**, so a genuine match can bind to the wrong peak. State this or tighten to < refractory. |
| H8 | §7.2, §7.3 | interpretive statements ("should converge", "consequence of motion-free segments") | plausible hypotheses, not measurements; flag as interpretation, or add the rejection statistics (F1) to support them. |
| H9 | §9.2/§9.3 | "Every stage writes `<stage>_run_metadata.json`" | false for `verify`; see E1. |
| H10 | §9.1 | lockfile presented as full environment | `pip freeze` lock has **no hashes**; `pyproject` declares `requires-python = ">=3.11"`, not the tested 3.14.5/win_amd64. "Full resolved environment" is only true for that platform. One honest sentence would fix it. |
| H11 | §12, last row | `run_consistency.csv` "per-recording spread across runs" | it is the **top-200 by spread**, not the complete 488-row table; and A1 shows how the loss of the rest propagated into the headline. |
| H12 | config | `duplicate_sample_frac` field/docs | same wording defect as C1 inside `config.py`/`qc.yaml` rationale (mentions "triples"). |
| H13 | report `runtime` / §7.2 | all runtime cells | see B1 — all 16 "Median runtime" cells stale; regenerated artefacts will have different (machine-dependent) timings. |
| H14 | §6 line ~363 | "488 analyzable recordings" | correct, but note **7** analyzable recordings are `analyzed_with_flags` and **excluded-from-benchmark** unit does not exist — all 488 includes the 7 flagged ones; state it explicitly if intended (it is implicitly documented in dispositions). |

---

## 3. Verified correct (kept, unchanged)

Spot-checked against artefacts/code; all reproduced:

* Dataset integrity: 502 recording folders, 108 subjects (107 with general metadata →
  501/502 recordings), 495 `scg.csv`, 500 `uncalibrated_scg.csv`, 502 recording metadata;
  1,604 files / 610 directories / 934,570,890 bytes; tree digest
  `de77a8054542555cd535665e7d48110b965d308ac019b0466e7b699fd60dc7ce` unchanged
  (before == after; `verify` True). 0 unexpected entries; 0 parse errors; 0 hash failures.
* Dispositions 481 analyzed / 7 analyzed_with_flags / 14 excluded; exclusions exactly as
  listed (7 `MISSING_PRIMARY_FILE`, 7 `TOO_SHORT_TO_ANALYZE`), each with a reason string.
* Flag counts (MISSING_PRIMARY_FILE 7, TOO_SHORT 7, SHORT 11, GAP 3, DUPLICATED 1,
  RATE_UNSTABLE 1, HIGH_JITTER 3, MISSING_RAW_FILE 2, RATE_MISMATCH_SLOPE 1,
  MISSING_GENERAL_METADATA 1, TRUNCATED_AT_CAP 473); 0 non-monotonic, 0 duplicate
  timestamps, 0 flatline axes.
* `Subject_0092/Recording_002`: 6.077 s gap at t≈29.74 s (`gap_max_s`), window-rate CV 0.185,
  jitter CV 5.745 vs corpus median 5.02e-05, `RATE_MISMATCH_SLOPE` only on this recording,
  `RATE_UNSTABLE` only on this recording; corrected windowed-rate estimator verified
  (regression test `test_trailing_partial_window_does_not_fake_rate_instability` exists).
* Cap: 473/495 = 95.6% of `scg.csv` exactly 9,999 samples; duration stats (2.91/48.8/99.96/134.32 s); fs stats (73.49/99.44/99.95/108.16/398.47; iOS 463 files in 99.24–100.72 Hz; Android 31 in 73.49–398.47; 32 device models); 461 sessions / 70 multi-session subjects.
* fs-uniformity corridor: **52** recordings in 99.9–100.1 Hz; V3 `ok` starts at fs > 100 (236 ok); 252 skipped by Nyquist. V4's 6 skips and V6's 1 skip reproduce exactly from `skip_reasons.csv`.
* 7,808 evaluations = 488×16; 7,549 ok / 259 skipped (258 `filter_design` / 252 recordings +
  1 `no_motion_free_segment`); coverage table in §7.1 exact; per-run medians/p05/p95/CV
  in §7.2 exact except runtime column.
* §7.3 window membership: 100.0 / 99.6 / 94.3 / 83.2 / 76.0 / 50.8 % — exact.
* §7.4 platform medians: iOS 106.1 (15.0–132.9, 99.9 Hz), Android 87.3 (21.9–124.6, 204.8 Hz),
  unknown 45.1 (207.5 Hz); Android durations shorter (median 48.8 vs 100.0).
* Spearman ρ = 0.577 (n=488); median |V2−V0| = 9.2/min; worst case `Subject_0082/Recording_007`
  (6.03 vs 154.52; ratio ≈ 25.6, "factor of 26" fair); `Subject_0082/Recording_006`,
  `Subject_0062/Recording_002` as cited.
* §7.6: median dominant frequency 1.0004 Hz; cardiac-band share V2 0.2036 / V0 0.2006;
  V3 ≈ 1.27e-14 (as stated, the pipeline is correctly incapable of reporting cardiac-band
  power after that band is removed).
* §7.7: 26.87 ms / 40.3 IQR / n=221 — re-derived exactly (see H7 caveat).
* Provenance files: `manifest_run_metadata.json` (digests, unchanged tree, counts),
  `qc/benchmark/plots/run_metadata.json` (same config digest `cf9fc12429de97ce…`,
  manifest digest `2a01c231…`), stored JUnit XML (180/0/0/0), `git_commit: null` (root is not
  a repo — disclosed in report §10.6), PyWavelets 1.10.0 vs `pywt.__version__` 1.8.0
  disclosed in §9.1; package set matches `pip freeze`; lock-file versions match installed.
* `verify` re-run now: reports unchanged; exit 0; dataset tree still matches.

---

## 4. Verified limitations (disclosed in the report — no action unless you want it)

These are honestly documented in the report and remain valid:

* No ground truth anywhere → no accuracy/sensitivity/specificity can ever be reported;
  all peaks are "candidates" — correctly so throughout.
* Units inferred (m/s²) from |a| ≈ 9.7, not from documentation.
* `scg.csv` filtering state unknown; `uncalibrated_scg.csv` gravity-only not used for any test.
* V3 Nyquist boundary (50 Hz vs Nyquist at ~100 Hz) — the strongest known benchmark artifact.
* `Subject_0072/Recording_001` analysed at nominal 398.47 Hz rather than its ~199 Hz content rate.
* Motion proxy substitutes RMS of |a| (includes the gravity term ≈ 9.7 m/s²) for a gyroscope; its threshold has no physical calibration; V6's benefit may be selection.
* Session clustering (1,800 s rule) invented; truncation at 9,999 samples is censored data treated as ordinary recordings; wrist vs chest distinction; `session_id` synthetic; `.venv` and lock created on Windows/3.14.5 only; root repo not under version control (`git_commit: null`).

---

## 5. Items learnable only by inspecting code (for the record)

* `run_consistency.csv` is `head(200)` (`summaries.py:256`) — see A1/H11.
* `run_metadata.json` never records whether `all` completed end-to-end or which stages were
  skipped; stages are independent commands.
* `paths` include secrets-free absolute paths (no PII beyond local paths).
* The manifest's `fs_slope_hz` shows the 1%–99% spread of instantaneous rate (74.44–251.6) with
  median ≈ 99.94, i.e. essentially flat — the drift flag fires only for the GAP recording.
* `all_console.log` is UTF-16; the other logs are not — inconvenient but harmless.
* `pytest_console.log` ends at "…100%]" with no summary line; junit XML is the authoritative
  record (and should stay the cited one).

---

## 6. Recommended decisions (to be made before/with remediation)

1. **Peak-time semantics (D1):** choose one — (a) split recordings at QC-detected
   discontinuities into gap-free segments, filter/detect per segment, report per-segment
   results plus a merged summary; (b) interpolate onto a uniform grid after flagging
   `nonuniform` recordings; or (c) keep index/fs but document. (a) is recommended.
2. **`verify` semantics (E1):** make mismatch fatal (`PipelineError` → exit 4) and write
   `verify_run_metadata.json` — recommended.
3. **`run_consistency.csv`:** write all 488 spreads (drop `head(200)`), or rename/label the
   cap — recommended: keep all rows; it costs nothing.
4. **V6 diagnostics (F1):** add `rejected_fraction`, `n_valid_segments`, segment bounds as
   columns on every benchmark row.
5. **Git:** initialise a root repo before remediation edits (the report already discloses the
   absence of version control; any code edit without history is worse). Recommended, optional.
6. **Documentation of runtime:** report will cite only artefact-derived numbers and state
   timings are machine/run-specific.

---

## 7. Out of scope (unchanged)

No blood pressure; no ML; no Phase 4; the dataset is untouched (its digest was re-checked
for this audit and matches the manifest run); the four reference repositories and `CARDION/`
are untouched.

---

## 8. Sign-off

This audit: read-only against the dataset; one test re-run; no artefact modifications.
All findings above were reproducible from the files at the time of writing.
