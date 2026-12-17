"""Parity fixture check for the hardware-like ~124.6 Hz SCG recording case."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardion_research.scg.config import SCGConfig, load_scg_config
from cardion_research.scg.engine import SCGEngine
from cardion_research.scg.inputs import SCGInput, SCGMetadata


def _load_fixture():
    path = Path(__file__).resolve().parent / "fixtures" / "scg_hw_rate_124_6.txt"
    meta = {}
    columns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("meta:"):
            key, value = line[5:].split("=", 1)
            meta[key] = None if value == "None" else value
        else:
            columns.append([float(v) for v in line.split(",")])
    return meta, np.asarray(columns, dtype=np.float64)


def test_hardware_rate_fixture_matches_python_reference():
    meta, columns = _load_fixture()
    assert columns.shape[1] == 4
    assert columns.shape[0] == 2000
    cfg: SCGConfig = load_scg_config(
        Path(__file__).resolve().parent.parent / "configs" / "phase2_scg.yaml"
    )
    data = SCGInput(
        timestamps_s=columns[:, 0],
        x=columns[:, 1],
        y=columns[:, 2],
        z=columns[:, 3],
        metadata=SCGMetadata(
            acceleration_units="m/s^2",
            nominal_sampling_rate_hz=float(meta["nominal_fs"]),
            sensor_name="synthetic",
            platform="fixture",
        ),
    )
    result = SCGEngine(cfg).process(data)
    prep = result.diagnostics["preprocessing"]
    prep_diag = prep["diagnostics"]
    assert result.modality.value == meta["modality"]
    assert result.processing_mode.value == meta["processing_mode"]
    assert result.estimate_status.value == meta["estimate_status"]
    assert result.heart_rate_bpm == pytest.approx(float(meta["heart_rate_bpm"]), abs=1e-6)
    assert result.quality_category.value == meta["quality_category"]
    assert result.quality_score == pytest.approx(float(meta["quality_score"]), abs=1e-6)
    assert result.measurement_timestamp_s == pytest.approx(
        float(meta["measurement_timestamp_s"]), abs=1e-9
    )
    assert result.analyzed_duration_s == pytest.approx(float(meta["analyzed_duration_s"]), abs=1e-9)
    assert result.analyzed_sample_count == int(meta["analyzed_sample_count"])
    assert (result.reason_code.value if result.reason_code is not None else None) == meta["reason_code"]
    assert result.diagnostics["config_digest"] == meta["config_digest"]
    assert len(prep["segments"]) == int(meta["n_segments"])
    assert prep["failure_reason"] == meta["failure_reason"]
    assert prep_diag["nominal_sampling_rate_hz"] == pytest.approx(float(meta["nominal_fs"]))
    assert prep_diag["effective_sampling_rate_hz"] == pytest.approx(
        float(meta["effective_sampling_rate_hz"]), abs=1e-6
    )
    assert prep_diag["sampling_rate_validation_status"] == meta["sampling_rate_validation_status"]
    assert prep_diag["sampling_rate_stability_status"] == meta["sampling_rate_stability_status"]
    assert prep_diag["n_irregular_interval_boundaries"] == 0
