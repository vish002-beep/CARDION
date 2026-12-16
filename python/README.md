# CARDION research pipeline (Phase 3)

Experimental, non-medical signal-processing research code for the CARDION
project. Nothing in this package is a clinical measurement or a validated
heartbeat detector.

## Scope

* Read-only ingestion of the MSCardio smartphone seismocardiography dataset.
* Measurement-based quality control (timestamps, gaps, clipping, flatlines,
  duplicated samples, sampling-rate stability).
* Reproducible DSP building blocks (detrending, SOS Butterworth filtering,
  wavelet denoising, resampling, motion masking, candidate peak detection).
* A technical benchmark of preprocessing variants.
* Exploratory plots and per-recording summaries.

Explicitly **out of scope**: blood-pressure estimation, supervised model
training, heartbeat validation claims, Android code, wrist analysis.

## Requirements

Python 3.11+ (validated on 3.14.5). The recommended setup is an isolated
virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r python\requirements.txt
```

## Running

All commands are run from `python/`.

```powershell
cd python
..\.venv\Scripts\python.exe -m cardion_research manifest
..\.venv\Scripts\python.exe -m cardion_research qc
..\.venv\Scripts\python.exe -m cardion_research benchmark
..\.venv\Scripts\python.exe -m cardion_research plots
..\.venv\Scripts\python.exe -m cardion_research all
```

The dataset root is discovered automatically (see
`cardion_research.io.discovery.find_dataset_root`) and can be overridden with
`--dataset-root`.

## Outputs

Everything generated lands in `../artifacts/` at the project root and is
git-ignored:

| Path | Contents |
|---|---|
| `artifacts/manifests/` | `recordings.parquet` / `.csv`, `subjects.parquet` |
| `artifacts/qc/` | QC summary tables, exclusion ledger |
| `artifacts/benchmark/` | per-run results table |
| `artifacts/plots/` | generated figures |
| `artifacts/logs/` | `run_metadata.json` per command |

Curated figures referenced by the Phase 3 report are copied to
`../documentation/figures/`.

## Tests

```powershell
cd python
..\.venv\Scripts\python.exe -m pytest
```

Tests use synthetic signals only. They verify software correctness, never
real-world detection performance.

## Scientific position

MSCardio has no heartbeat, ECG, PPG or blood-pressure labels. Every peak
reported by this pipeline is a *candidate peak*. Candidate peak rates are
descriptive statistics, not heart-rate measurements.
