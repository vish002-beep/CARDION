"""Shared synthetic fixtures.

Every signal in this suite is generated, never taken from the dataset. These
tests verify software behaviour only; they say nothing about detection
performance on real recordings.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from cardion_research.config import load_config


@pytest.fixture(scope="session")
def configs_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "configs"


@pytest.fixture(scope="session")
def config(configs_dir: Path):
    return load_config(configs_dir)


def synthetic_scg(
    fs_hz: float = 100.0,
    duration_s: float = 60.0,
    rate_hz: float = 1.2,
    noise: float = 0.02,
    amplitude: float = 0.35,
    seed: int = 0,
) -> np.ndarray:
    """A three-axis signal with periodic pulse complexes plus noise.

    The morphology is arbitrary. It exists so filters, detectors and statistics
    can be exercised; it is not a physiological model.
    """
    rng = np.random.default_rng(seed)
    n = int(round(fs_hz * duration_s))
    t = np.arange(n, dtype=np.float64) / fs_hz

    signal = np.zeros(n, dtype=np.float64)
    period = 1.0 / rate_hz
    width = 0.05
    next_beat = 0.2
    while next_beat < duration_s:
        centre = next_beat
        pulse = amplitude * np.exp(-0.5 * ((t - centre) / width) ** 2)
        signal += pulse
        # A smaller secondary deflection, so filters have something to smooth.
        signal += 0.4 * amplitude * np.exp(-0.5 * ((t - centre - 0.18) / (width * 1.4)) ** 2)
        next_beat += period

    xyz = np.column_stack(
        (
            signal + rng.normal(0.0, noise, n),
            0.7 * signal + rng.normal(0.0, noise, n),
            0.4 * signal + rng.normal(0.0, noise, n),
        )
    )
    return xyz


def uniform_timestamps(n: int, fs_hz: float, start_ns: int = 1_700_000_000_000_000_000) -> np.ndarray:
    step = int(round(1e9 / fs_hz))
    return start_ns + np.arange(n, dtype=np.int64) * step


def write_scg_csv(
    path: Path,
    xyz: np.ndarray,
    time_ns: np.ndarray | None = None,
    include_header: bool = True,
) -> Path:
    """Write a CSV in the dataset's exact column layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = xyz.shape[0]
    if time_ns is None:
        time_ns = uniform_timestamps(n, 100.0)
    elapsed = (time_ns - time_ns[0]).astype(np.float64) / 1e9

    lines = []
    if include_header:
        lines.append("time,seconds_elapsed,x,y,z")
    for index in range(n):
        lines.append(
            f"{int(time_ns[index])},{elapsed[index]:.6f},"
            f"{xyz[index, 0]:.8f},{xyz[index, 1]:.8f},{xyz[index, 2]:.8f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_recording(
    root: Path,
    subject: str,
    recording: str,
    xyz: np.ndarray | None = None,
    time_ns: np.ndarray | None = None,
    with_primary: bool = True,
    with_raw: bool = True,
    with_recording_meta: bool = True,
    with_general_meta: bool = True,
    recording_time: str = "2023-05-04_10-15-00",
    timezone_name: str = "Europe/Berlin",
) -> Path:
    """Create one recording folder in the dataset layout."""
    folder = Path(root) / subject / recording
    folder.mkdir(parents=True, exist_ok=True)

    if xyz is None:
        xyz = synthetic_scg()
    if time_ns is None:
        time_ns = uniform_timestamps(xyz.shape[0], 100.0)

    if with_primary:
        write_scg_csv(folder / "scg.csv", xyz, time_ns)
    if with_raw:
        write_scg_csv(folder / "uncalibrated_scg.csv", xyz + np.array([0.0, 0.0, 9.81]), time_ns)
    if with_recording_meta:
        (folder / "recording_metadata.json").write_text(
            json.dumps(
                {
                    "recording_info": {
                        "recording_time": recording_time,
                        "recording_timezone": timezone_name,
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if with_general_meta:
        subject_dir = Path(root) / subject
        (subject_dir / "general_metadata.json").write_text(
            json.dumps(
                {
                    "general_info": {
                        "Sex": "F",
                        "Race": "synthetic",
                        "Age": 30,
                        "Height": "170 cm",
                        "Weight": "65 kg",
                        "device_name": "Synthetic Phone",
                        "platform": "android",
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return folder


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """A three-recording synthetic dataset, including one missing file."""
    root = tmp_path / "dataset"
    make_recording(root, "Subject_0001", "Recording_001", recording_time="2023-05-04_10-15-00")
    make_recording(root, "Subject_0001", "Recording_002", recording_time="2023-05-04_10-20-00")
    make_recording(
        root,
        "Subject_0002",
        "Recording_001",
        with_primary=False,
        recording_time="2023-06-01_09-00-00",
    )
    return root


def prepare_project(tmp_path: Path, configs_dir: Path):
    """Create an isolated project layout with copied configs for pipeline/CLI tests."""
    from cardion_research.pipeline import resolve_paths

    python_root = tmp_path / "python"
    target_configs = python_root / "configs"
    shutil.copytree(configs_dir, target_configs)
    config = load_config(target_configs)
    paths = resolve_paths(python_root, config)
    return paths, config
