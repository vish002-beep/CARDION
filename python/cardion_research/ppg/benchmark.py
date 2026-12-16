"""Deterministic synthetic PPG benchmark cases.

This benchmark exists to exercise the complete PPG engine on constructed
optical-signal inputs and to report software outcomes and runtime observations.
It does not evaluate physiological accuracy: no labelled PPG reference
recordings are available in this workspace, and the constructed pulse times are
simulated, not measured ground truth. Results are JSON-serializable and
explicitly identify that no clinical accuracy evaluation was performed.

Runtime values are observational only and are not part of determinism claims.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import PPGConfig, load_ppg_config
from .engine import PPGEngine
from .inputs import PPGInput, PPGInterruption, PPGMetadata


def default_ppg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "configs" / "phase2_ppg.yaml"


def _metadata(nominal_fs: float = 50.0, *, signal_units: str = "counts") -> PPGMetadata:
    return PPGMetadata(
        signal_units=signal_units,
        nominal_sampling_rate_hz=nominal_fs,
        channel="synthetic",
        sensor_name="synthetic_benchmark",
        platform="test",
    )


def _uniform(n: int, fs: float = 50.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _ppg_signal(
    n: int,
    *,
    fs: float = 50.0,
    bpm: float = 72.0,
    t0: float = 0.0,
    seed: int = 1,
    noise: float = 0.01,
    invert: bool = False,
    baseline: float = 1.0,
    phase_s: float = 0.5,
    dicrotic: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n, dtype=np.float64) / fs
    drift = baseline + 0.04 * np.sin(2.0 * np.pi * 0.03 * t) + 0.01 * t
    pulses = np.zeros(n, dtype=np.float64)
    period = 60.0 / float(bpm)
    start = float(t[0]) - float(t[0]) + phase_s
    count = int((float(t[-1]) - start) / period) + 2
    for index in range(max(count, 0)):
        peak_time = start + index * period
        pulses += np.exp(-0.5 * ((t - peak_time) / 0.09) ** 2)
        if dicrotic:
            pulses += 0.30 * np.exp(
                -0.5 * ((t - (peak_time + 0.28)) / 0.07) ** 2
            )
    signal = drift + 0.15 * pulses + rng.normal(0.0, noise, size=n)
    if invert:
        signal = 2.0 - signal
    return signal


def _input(
    signal: np.ndarray,
    timestamps: np.ndarray,
    *,
    nominal_fs: float = 50.0,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[PPGInterruption, ...] = (),
) -> PPGInput:
    return PPGInput(
        timestamps_s=timestamps,
        signal=signal,
        metadata=_metadata(nominal_fs),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


def _benchmark_cases() -> list[dict[str, Any]]:
    fs = 50.0
    n = 1000
    timestamps = _uniform(n, fs)
    clean = _ppg_signal(n, fs=fs, seed=1)
    inverted = _ppg_signal(n, fs=fs, seed=2, invert=True)

    # Two clean segments separated by a timestamp gap.
    n_segment = 700
    t1 = _uniform(n_segment, fs)
    t2 = 20.0 + _uniform(n_segment, fs)
    gap_signal = np.concatenate(
        (
            _ppg_signal(n_segment, fs=fs, t0=0.0, seed=3),
            _ppg_signal(n_segment, fs=fs, t0=20.0, seed=4),
        )
    )
    gap_timestamps = np.concatenate((t1, t2))

    noise_signal = np.random.default_rng(123).normal(0.0, 0.2, size=n)
    flat_signal = np.ones(n, dtype=np.float64)

    t = np.arange(n, dtype=np.float64) / fs
    clipped_signal = np.clip(_ppg_signal(n, fs=fs, seed=5) - 1.0, -0.2, 0.2)
    clipped_signal = np.round(clipped_signal, decimals=2)
    # Explicitly create optical ADC rail runs at both extremes.
    clipped_signal[:80] = 0.2
    clipped_signal[120:200] = -0.2

    # 1500 samples = 30 s; a 200-sample (4 s, 13.3 %) missing burst exceeds the
    # configured missing fraction/contiguous-span limits while leaving a valid
    # 20 s segment, exercising the global missing-data gate.
    n_missing_case = 1500
    missing = np.zeros(n_missing_case, dtype=bool)
    missing[300:500] = True
    missing_signal = _ppg_signal(n_missing_case, fs=fs, seed=8)
    missing_signal[missing] = np.nan

    interruption = PPGInterruption(8.0, 9.5, "simulated_pause")
    interrupted_signal = _ppg_signal(n, fs=fs, seed=9)

    # A clean waveform with a short gross optical artifact burst.
    artifact_signal = _ppg_signal(n, fs=fs, seed=10)
    burst = (t >= 8.0) & (t <= 8.8)
    artifact_signal[burst] += 1.8 * np.sin(2.0 * np.pi * 1.7 * t[burst])

    short_signal = _ppg_signal(250, fs=fs, seed=11)

    return [
        {
            "name": "clean_regular_pulse_72bpm",
            "kind": "synthetic_clean",
            "input": _input(clean, timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "inverted_polarity_72bpm",
            "kind": "synthetic_clean_inverted",
            "input": _input(inverted, timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "timestamp_gap_two_segments",
            "kind": "synthetic_gapped",
            "input": _input(gap_signal, gap_timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "white_noise",
            "kind": "synthetic_noise",
            "input": _input(noise_signal, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "flatline",
            "kind": "synthetic_flatline",
            "input": _input(flat_signal, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "rail_saturation",
            "kind": "synthetic_saturation",
            "input": _input(clipped_signal, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "missing_burst",
            "kind": "synthetic_missing",
            "input": _input(
                missing_signal,
                _uniform(n_missing_case, fs),
                missing_mask=missing,
            ),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "explicit_interruption",
            "kind": "synthetic_interrupted",
            "input": _input(
                interrupted_signal,
                timestamps,
                interruptions=(interruption,),
            ),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "artifact_burst",
            "kind": "synthetic_artifact",
            "input": _input(artifact_signal, timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "short_recording",
            "kind": "synthetic_short",
            "input": _input(short_signal, _uniform(250, fs)),
            "simulated_pulse_rate_bpm": 72.0,
        },
    ]


def run_ppg_synthetic_benchmark(
    config: PPGConfig | None = None,
) -> dict[str, Any]:
    """Run the PPG engine across deterministic synthetic cases.

    The returned mapping is JSON-serializable. Runtime measurements are
    single-run wall-clock observations and are not deterministic.
    """
    if config is None:
        config = load_ppg_config(default_ppg_config_path())
    if not isinstance(config, PPGConfig):
        raise TypeError("config must be a PPGConfig instance or None")
    engine = PPGEngine(config)
    cases: list[dict[str, Any]] = []
    total_elapsed = 0.0
    for case in _benchmark_cases():
        started = time.perf_counter()
        result = engine.process(case["input"])
        elapsed = float(time.perf_counter() - started)
        total_elapsed += elapsed
        payload = result.to_dict()
        cases.append(
            {
                "name": case["name"],
                "kind": case["kind"],
                "simulated_pulse_rate_bpm": case["simulated_pulse_rate_bpm"],
                "estimate_status": payload["estimate_status"],
                "heart_rate_bpm": payload["heart_rate_bpm"],
                "reason_code": payload["reason_code"],
                "quality_category": payload["quality_category"],
                "quality_score": payload["quality_score"],
                "analyzed_duration_s": payload["analyzed_duration_s"],
                "analyzed_sample_count": payload["analyzed_sample_count"],
                "measurement_timestamp_s": payload["measurement_timestamp_s"],
                "elapsed_s": elapsed,
            }
        )
    return {
        "modality": "ppg",
        "benchmark_kind": "synthetic_software_behaviour_and_runtime",
        "clinical_accuracy_evaluated": False,
        "labels_available": False,
        "note": (
            "Synthetic constructed optical-signal inputs only. Simulated pulse "
            "rates are generator parameters, not labelled reference measurements. "
            "No clinical accuracy or pulse/heartbeat-detection validity is claimed."
        ),
        "processing_mode": config.processing_mode.value,
        "config_digest": config.digest(),
        "total_elapsed_s": total_elapsed,
        "n_cases": len(cases),
        "cases": cases,
    }


def main() -> int:
    import json

    return print(json.dumps(run_ppg_synthetic_benchmark(), indent=2)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
