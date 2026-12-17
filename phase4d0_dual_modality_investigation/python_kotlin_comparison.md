# Python vs Kotlin Implementation & Fixture Comparison (Task 5)

**Scope:** Line-by-line comparison of `python/cardion_research/` against `CARDION/app/src/main/kotlin/com/cardion/app/core/`, plus synthetic vs real recording assessment.

---

## 1. SCG Comparison (Python vs Kotlin)

| Component | Python Reference | Android Kotlin | Parity Status |
|---|---|---|---|
| **Configuration (`SCGConfig`)** | `python/configs/phase2_scg.yaml`, `scg/config.py` | `SCGConfig.kt` | **Exact parity (`CONFIRMED`)**. Same defaults, same validation, identical SHA-256 causal digest `01d10c46158bdbac141a96567d2adcb7f2a82859845592f2d2c0d96d14ad2189`. |
| **Sampling-rate estimator** | `scg/sampling_rate.py` | `SCGSamplingRate.kt` | **Exact algorithmic parity (`CONFIRMED`)**. Midhinge `(P25+P75)/2`, 2-pass gap exclusion (`max(3*dt, 0.05)`), `MIN_RATE_EVIDENCE_INTERVALS=3`, `MIN_STABILITY_BLOCK_INTERVALS=16`, `RATE_CHANGE_RELATIVE_THRESHOLD=0.20`, `EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE=0.01`, `max_interval_deviation_ratio=0.25`. |
| **Preprocessing & Motion Proxy** | `scg/preprocessing.py`, `qc/motion.py` | `SCGPreprocessing.kt` | **Exact parity (`CONFIRMED`) — shares defects `P1-SCG-1` and `P1-SCG-2`!** Both compute `motionProfile` on total `sqrt(x^2+y^2+z^2)` without gravity subtraction, and neither subtracts `runRaw[0]` before causal `applySos`. *(Note: `qc/motion.py` uses `np.convolve(mode="same")` and `int(round(...))` matching `MathSupport.movingAverageSame` and `roundHalfEven`.)* |
| **Quality** | `scg/quality.py` | `SCGQuality.kt` | **Exact parity (`CONFIRMED`)**. Same penalties, `Welch(nperseg_s=4.0)` spectral flatness, global gates, and `UNUSABLE` score propagation. |
| **Estimation & Peaks** | `scg/estimation.py`, `dsp/peaks.py` | `SCGEstimation.kt`, `Peaks.kt`, `MathSupport.kt` | **Exact parity (`CONFIRMED`) — shares defects `P1-SCG-3` and `P1-SCG-4`!** Both use global PCA, Hilbert analytic envelope + `movingAverageSame(0.10*fs)`, global `p95` scaling (`0.30` height, `0.10` prominence), and zero-outlier-tolerance interval checks. |
| **Parity fixtures** | `tests/test_scg_*.py`, `tests/fixtures/scg_hw_rate_124_6.txt` | `EngineParityTest.kt`, `SCGSamplingRateTest.kt` | Verified matching outputs on `scg_clean`, `scg_gap`, `scg_flatline`, and `scg_hw_rate_124_6`. |

---

## 2. PPG Comparison (Python vs Kotlin)

| Component | Python Reference | Android Kotlin | Parity Status |
|---|---|---|---|
| **Configuration (`PPGConfig`)** | `python/configs/phase2_ppg.yaml`, `ppg/config.py` | `PPGConfig.kt` | **Exact parity (`CONFIRMED`)**. Same defaults, identical SHA-256 causal digest `56373674fc17d55f0592711ad3d58a299549d3386b8a8968ef7ccc29df5d3d8a`. |
| **Sampling-rate handling** | `ppg/inputs.py`, `ppg/preprocessing.py` | `CameraPpgAcquirer.kt`, `MeasurementSession.kt`, `PPGPreprocessing.kt` | **Parity in algorithm (`CONFIRMED`) — BOTH lack effective sampling-rate estimation (`P1-PPG-1`)!** Python `ppg/preprocessing.py` uses `data.metadata.nominal_sampling_rate_hz` directly; Android hardcodes `NOMINAL_SAMPLING_RATE_HZ = 30.0` in `CameraPpgAcquirer.kt:296`. |
| **Preprocessing & Anchoring** | `ppg/preprocessing.py` | `PPGPreprocessing.kt` | **Exact parity (`CONFIRMED`)**. Both anchor each run via `rawSignal - rawSignal[0]` before `applySos`, use `min_clipped_run_samples = 4`, and causal trailing RMS of `|diff|` for artifact splitting. |
| **Quality** | `ppg/quality.py` | `PPGQuality.kt` | **Exact parity (`CONFIRMED`)**. Both use `nominalFs` (not timestamp-derived) for Welch spectral flatness and share `flatline_std = 1e-9` / no pulsatility check (`P2-PPG-1`). |
| **Estimation** | `ppg/estimation.py` | `PPGEstimation.kt` | **Exact parity (`CONFIRMED`) — shares defect `P1-PPG-2`!** Both use global skewness polarity, global `p95 - p5` scaling, `distance = round(min_interval_s * nominalFs)`, and zero-outlier-tolerance interval validation. |
| **Parity fixtures** | `ppg_clean`, `ppg_inverted`, `ppg_gap`, `ppg_flatline` (all at `50.0 Hz`) | `EngineParityTest.kt:84-103` (hardcodes `nominalSamplingRateHz = 50.0`) | Note: Parity tests run PPG at **50.0 Hz**, whereas `CameraPpgAcquirer` runs at **30.0 Hz** nominal with uncontrolled Camera2 FPS. |

---

## 3. Synthetic Fixtures vs Real Physiological Recordings

- **Synthetic fixtures (`CONFIRMED`):**
  - `scg_clean`, `scg_gap`, `scg_flatline`, `scg_hw_rate_124_6` and `ppg_clean`, `ppg_inverted`, `ppg_gap`, `ppg_flatline` are all **synthetically constructed waveforms**:
    - SCG synthetic waveforms (`test_scg_estimation.py:45-67`, `SCGSamplingRateTest.kt:49-73`) have **zero static gravity offset** (mean ~0 m/s² instead of ~9.81 m/s²), **no initial/final handling transients**, **zero S1/S2 splitting**, and **perfectly periodic Gaussian pulses**. Because gravity is 0, `motionProfile` doesn't hit the ~29 m/s² bug; because there are no bursts, `p95` doesn't suppress pulses; because pulses are perfectly spaced, `CV <= 0.20` trivially passes!
    - PPG synthetic waveforms (`test_ppg_estimation.py:36-60`) have **uniform 50.0 Hz sampling**, **large pulse amplitude (`0.15`)**, **dicrotic peak fixed at `+0.28 s` (< `0.30 s` `refractoryS`!)**, and **no AE gain compensation or placement drift**.
- **Real recordings (`CONFIRMED`):**
  - **MSCardio (`research/MSCardio`):** 495 SCG recordings exist, used in Phase 3 solely for candidate-rate variance benchmarking (no ground truth; `scg.csv` is already gravity-removed!). Phase 3 reported 84.7–86.8/min median spread across DSP variants (`PHASE_3_SIGNAL_PROCESSING_REPORT.md:30-35`).
  - **Android SCG hardware recording `a5278227` (`phase4b2_scg_analysis_a5278227`):** Contains real `~9.67 m/s^2` gravity, real `0–5 s` & `45–52 s` handling bursts, and delivered at `124.65 Hz` (`50.0 Hz` declared). On Phase 4C.2 Python replay, it reproduces the exact reported symptom: **`quality = GOOD (0.9949875)` + `NO_CONSISTENT_ESTIMATE` (`12 candidates / 11 intervals`)**.
  - **Real Android PPG recordings:** **None (`0`)** in the repository.
