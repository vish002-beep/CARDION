"""Deterministic synthetic SCG benchmark cases.

This benchmark exists to exercise the complete SCG engine on constructed
inputs and to report software outcomes and runtime observations. It does not
evaluate physiological accuracy: no labelled SCG reference recordings are
available in this workspace, and the constructed pulse times are simulated, not
measured ground truth. Results are JSON-serializable and explicitly identify
that no clinical accuracy evaluation was performed.

Runtime values are observational only and are not part of determinism claims.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..engine_contracts import ProcessingMode
from .config import SCGConfig, load_scg_config
from .engine import SCGEngine
from .inputs import SCGInput, SCGMetadata, SensorInterruption


def default_scg_config_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "configs" / "phase2_scg.yaml"


def _metadata(nominal_fs: float = 100.0) -> SCGMetadata:
    return SCGMetadata(
        acceleration_units="m/s^2",
        nominal_sampling_rate_hz=nominal_fs,
        sensor_name="synthetic_benchmark",
        platform="test",
    )


def _uniform(n: int, fs: float = 100.0, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / fs


def _pulse_axes(
    n: int,
    pulses_s: np.ndarray,
    *,
    fs: float = 100.0,
    t0: float = 0.0,
    seed: int = 1,
    noise: float = 0.002,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_local = np.arange(n, dtype=np.float64) / fs
    t_abs = t0 + t_local
    background = 0.04 * (
        np.sin(2.0 * np.pi * 1.2 * t_abs)
        + 0.5 * np.sin(2.0 * np.pi * 2.4 * t_abs)
    )
    x = background.copy()
    for pulse_time in pulses_s:
        x += 0.5 * np.exp(-0.5 * ((t_abs - pulse_time) / 0.045) ** 2)
    xyz = np.column_stack((x, 0.5 * x, 0.2 * x))
    xyz += rng.normal(0.0, noise, size=xyz.shape)
    return xyz


def _input(
    xyz: np.ndarray,
    timestamps: np.ndarray,
    *,
    nominal_fs: float = 100.0,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[SensorInterruption, ...] = (),
) -> SCGInput:
    return SCGInput(
        timestamps_s=timestamps,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        metadata=_metadata(nominal_fs),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


def _benchmark_cases() -> list[dict[str, Any]]:
    fs = 100.0
    n = 2000
    timestamps = _uniform(n, fs)
    regular_pulses = np.arange(0.5, timestamps[-1] - 0.2, 60.0 / 72.0)
    regular_xyz = _pulse_axes(n, regular_pulses, fs=fs, seed=1)

    # Two clean segments separated by a timestamp gap.
    t1 = _uniform(1400, fs)
    t2 = 20.0 + _uniform(1400, fs)
    gap_pulses1 = 0.5 + np.arange(0.0, t1[-1] - 0.2, 60.0 / 72.0)
    gap_pulses2 = 20.5 + np.arange(0.0, t2[-1] - t2[0] - 0.2, 60.0 / 72.0)
    gap_xyz = np.vstack(
        (
            _pulse_axes(1400, gap_pulses1, fs=fs, t0=0.0, seed=2),
            _pulse_axes(1400, gap_pulses2, fs=fs, t0=20.0, seed=3),
        )
    )
    gap_timestamps = np.concatenate((t1, t2))

    noise_xyz = np.random.default_rng(123).normal(0.0, 0.25, size=(n, 3))
    flat_xyz = np.zeros((n, 3))

    t = np.arange(n, dtype=np.float64) / fs
    clipped_x = np.clip(5.0 * np.sin(2.0 * np.pi * 1.2 * t), -1.0, 1.0)
    saturated_xyz = np.column_stack(
        (
            clipped_x,
            0.2 * np.sin(2.0 * np.pi * 1.1 * t),
            0.1 * np.sin(2.0 * np.pi * 2.3 * t),
        )
    )

    missing = np.zeros(3000, dtype=bool)
    missing[1200:1600] = True
    missing_xyz = _pulse_axes(3000, regular_pulses, seed=8)
    missing_xyz[missing, :] = np.nan
    missing_timestamps = _uniform(3000, fs)

    # A clean-ish controlled pulse train with a gap between segments and an
    # interruption that removes a middle span.
    interruption = SensorInterruption(14.0, 16.0, "simulated_pause")
    interrupted_timestamps = _uniform(3000, fs)
    interrupted_xyz = _pulse_axes(
        3000,
        np.arange(0.5, interrupted_timestamps[-1] - 0.2, 60.0 / 72.0),
        fs=fs,
        seed=9,
    )

    return [
        {
            "name": "clean_regular_pulses_72bpm",
            "kind": "synthetic_clean",
            "input": _input(regular_xyz, timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "timestamp_gap_two_segments",
            "kind": "synthetic_gapped",
            "input": _input(gap_xyz, gap_timestamps),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "white_noise",
            "kind": "synthetic_noise",
            "input": _input(noise_xyz, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "flatline",
            "kind": "synthetic_flatline",
            "input": _input(flat_xyz, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "saturated",
            "kind": "synthetic_saturation",
            "input": _input(saturated_xyz, timestamps),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "missing_burst",
            "kind": "synthetic_missing",
            "input": _input(
                missing_xyz, missing_timestamps, missing_mask=missing
            ),
            "simulated_pulse_rate_bpm": None,
        },
        {
            "name": "explicit_interruption",
            "kind": "synthetic_interrupted",
            "input": _input(
                interrupted_xyz,
                interrupted_timestamps,
                interruptions=(interruption,),
            ),
            "simulated_pulse_rate_bpm": 72.0,
        },
        {
            "name": "short_recording",
            "kind": "synthetic_short",
            "input": _input(_pulse_axes(500, regular_pulses, seed=10), _uniform(500, fs)),
            "simulated_pulse_rate_bpm": 72.0,
        },
    ]


def run_scg_synthetic_benchmark(
    config: SCGConfig | None = None,
) -> dict[str, Any]:
    """Run the SCG engine across deterministic synthetic cases.

    The returned mapping is JSON-serializable. Runtime measurements are
    single-run wall-clock observations and are not deterministic.
    """
    if config is None:
        config = load_scg_config(default_scg_config_path())
    if not isinstance(config, SCGConfig):
        raise TypeError("config must be an SCGConfig instance or None")
    engine = SCGEngine(config)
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
        "modality": "scg",
        "benchmark_kind": "synthetic_software_behaviour_and_runtime",
        "clinical_accuracy_evaluated": False,
        "labels_available": False,
        "note": (
            "Synthetic constructed inputs only. Simulated pulse rates are "
            "generator parameters, not labelled reference measurements. "
            "No clinical accuracy or heartbeat-detection validity is claimed."
        ),
        "processing_mode": config.processing_mode.value,
        "config_digest": config.digest(),
        "total_elapsed_s": total_elapsed,
        "n_cases": len(cases),
        "cases": cases,
    }


def main() -> int:
    import json

    return print(json.dumps(run_scg_synthetic_benchmark(), indent=2)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
