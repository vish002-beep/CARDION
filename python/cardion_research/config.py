"""Configuration model and loaders.

Configuration is split across three YAML files so that quality thresholds,
DSP parameters, and the benchmark grid can be reviewed and versioned
independently. Every experiment records a digest of the resolved
configuration, which is what makes a run reproducible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

_IGNORED_KEYS = {"rationale", "notes", "description", "comment"}


class ConfigError(RuntimeError):
    """Raised when configuration files are missing or malformed."""


@dataclass(frozen=True)
class QCConfig:
    """Exploratory quality-control thresholds.

    None of these are validated criteria. They are documented heuristics that
    convert measurements into flags; the measurements themselves are stored
    separately so thresholds can be revised without reprocessing.
    """

    gap_rel_factor: float = 3.0
    gap_abs_floor_s: float = 0.05
    rate_window_s: float = 10.0
    rate_unstable_cv: float = 0.05
    jitter_cv_flag: float = 0.10
    duplicate_sample_frac: float = 0.30
    cap_sample_count: int = 9999
    short_duration_s: float = 30.0
    min_analyzable_duration_s: float = 10.0
    flatline_std: float = 1.0e-6
    flatline_run_frac: float = 0.10
    clip_fraction: float = 0.001
    coarse_quant_step: float = 0.05


@dataclass(frozen=True)
class DSPConfig:
    """DSP parameters shared by the research harness.

    Bands are candidate ranges from the Phase 2 design. They are not tuned
    values: there is no labelled reference against which to tune them.
    """

    filter_order: int = 4
    band_wide: tuple[float, float] = (0.5, 30.0)
    band_high: tuple[float, float] = (1.0, 40.0)
    band_morph: tuple[float, float] = (20.0, 50.0)
    zero_phase: bool = True
    refractory_s: float = 0.30
    smoothing_s: float = 0.10
    threshold_k: float = 1.0
    template_half_window_s: float = 0.15
    motion_window_s: float = 0.5
    motion_factor: float = 3.0
    motion_min_segment_s: float = 10.0
    wavelet: str = "db4"
    wavelet_level: int = 5
    wavelet_mode: str = "soft"
    wavelet_threshold: str = "universal"


@dataclass(frozen=True)
class RunSpec:
    """One row of the benchmark grid."""

    run_id: str
    variant: str
    channel: str
    detector: str
    peak_k: float

    def __post_init__(self) -> None:
        if self.channel not in {"mag", "x", "y", "z"}:
            raise ConfigError(f"unknown channel {self.channel!r} in run {self.run_id!r}")
        if self.detector not in {"adaptive", "template"}:
            raise ConfigError(f"unknown detector {self.detector!r} in run {self.run_id!r}")
        if self.peak_k <= 0:
            raise ConfigError(f"peak_k must be positive in run {self.run_id!r}")


@dataclass(frozen=True)
class BaseConfig:
    project_name: str
    phase: int
    dataset_candidates: tuple[str, ...]
    required_subdir_prefix: str
    min_subject_dirs: int
    primary_file: str
    raw_file: str
    recording_metadata: str
    general_metadata: str
    subject_table: str
    required_columns: tuple[str, ...]
    assumed_units: str
    units_are_documented: bool
    session_cluster_gap_s: float
    artifacts_dir: str
    figures_dir: str


@dataclass(frozen=True)
class Config:
    base: BaseConfig
    qc: QCConfig
    dsp: DSPConfig
    runs: tuple[RunSpec, ...]
    raw: dict[str, Any]

    def digest(self) -> str:
        """Stable SHA-256 over the resolved configuration."""
        payload = {
            "base": _jsonable(asdict(self.base)),
            "qc": _jsonable(asdict(self.qc)),
            "dsp": _jsonable(asdict(self.dsp)),
            "runs": [asdict(r) for r in self.runs],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": _jsonable(asdict(self.base)),
            "qc": _jsonable(asdict(self.qc)),
            "dsp": _jsonable(asdict(self.dsp)),
            "runs": [asdict(r) for r in self.runs],
        }

    def run(self, run_id: str) -> RunSpec:
        for spec in self.runs:
            if spec.run_id == run_id:
                return spec
        raise ConfigError(f"run_id {run_id!r} not present in configuration")


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"configuration file must contain a mapping: {path}")
    return loaded


def _build(dataclass_type: type, data: dict[str, Any], source: str):
    known = {f.name for f in fields(dataclass_type)}
    unknown = set(data) - known - _IGNORED_KEYS
    if unknown:
        raise ConfigError(f"unknown keys in {source}: {sorted(unknown)}")
    kwargs = {k: v for k, v in data.items() if k in known}
    try:
        return dataclass_type(**kwargs)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"invalid configuration in {source}: {exc}") from exc


def load_config(configs_dir: Path) -> Config:
    """Load and validate the three configuration files."""
    configs_dir = Path(configs_dir)
    base_raw = _read_yaml(configs_dir / "base.yaml")
    qc_raw = _read_yaml(configs_dir / "qc.yaml")
    dsp_raw = _read_yaml(configs_dir / "dsp_variants.yaml")

    dataset = base_raw.get("dataset", {})
    signals = base_raw.get("signals", {})
    session = base_raw.get("session", {})
    output = base_raw.get("output", {})
    project = base_raw.get("project", {})

    base = BaseConfig(
        project_name=str(project.get("name", "CARDION")),
        phase=int(project.get("phase", 3)),
        dataset_candidates=tuple(dataset.get("candidates", [])),
        required_subdir_prefix=str(dataset.get("required_subdir_prefix", "Subject_")),
        min_subject_dirs=int(dataset.get("min_subject_dirs", 1)),
        primary_file=str(signals.get("primary_file", "scg.csv")),
        raw_file=str(signals.get("raw_file", "uncalibrated_scg.csv")),
        recording_metadata=str(signals.get("recording_metadata", "recording_metadata.json")),
        general_metadata=str(signals.get("general_metadata", "general_metadata.json")),
        subject_table=str(signals.get("subject_table", "info/all_subject_info.csv")),
        required_columns=tuple(signals.get("required_columns", ["time", "seconds_elapsed", "x", "y", "z"])),
        assumed_units=str(signals.get("assumed_units", "m/s^2")),
        units_are_documented=bool(signals.get("units_are_documented", False)),
        session_cluster_gap_s=float(session.get("cluster_gap_s", 1800)),
        artifacts_dir=str(output.get("artifacts_dir", "artifacts")),
        figures_dir=str(output.get("figures_dir", "documentation/figures")),
    )

    qc = _build(QCConfig, qc_raw, "qc.yaml")

    filters = dsp_raw.get("filters", {})
    bands = filters.get("bands", {})
    peaks = dsp_raw.get("peaks", {})
    motion = dsp_raw.get("motion", {})
    wavelet = dsp_raw.get("wavelet", {})

    dsp_kwargs: dict[str, Any] = {
        "filter_order": int(filters.get("order", 4)),
        "band_wide": tuple(bands.get("wide", [0.5, 30.0])),
        "band_high": tuple(bands.get("high", [1.0, 40.0])),
        "band_morph": tuple(bands.get("morphology", [20.0, 50.0])),
        "zero_phase": bool(filters.get("zero_phase", True)),
        "refractory_s": float(peaks.get("refractory_s", 0.30)),
        "smoothing_s": float(peaks.get("smoothing_s", 0.10)),
        "threshold_k": float(peaks.get("threshold_k", 1.0)),
        "template_half_window_s": float(peaks.get("template_half_window_s", 0.15)),
        "motion_window_s": float(motion.get("window_s", 0.5)),
        "motion_factor": float(motion.get("factor", 3.0)),
        "motion_min_segment_s": float(motion.get("min_segment_s", 10.0)),
        "wavelet": str(wavelet.get("wavelet", "db4")),
        "wavelet_level": int(wavelet.get("level", 5)),
        "wavelet_mode": str(wavelet.get("mode", "soft")),
        "wavelet_threshold": str(wavelet.get("threshold", "universal")),
    }
    dsp = DSPConfig(**dsp_kwargs)

    runs_raw = dsp_raw.get("runs", [])
    if not runs_raw:
        raise ConfigError("dsp_variants.yaml defines no benchmark runs")
    runs = tuple(
        RunSpec(
            run_id=str(item["run_id"]),
            variant=str(item["variant"]),
            channel=str(item["channel"]),
            detector=str(item.get("detector", "adaptive")),
            peak_k=float(item.get("peak_k", 1.0)),
        )
        for item in runs_raw
    )
    seen: set[str] = set()
    for spec in runs:
        if spec.run_id in seen:
            raise ConfigError(f"duplicate run_id {spec.run_id!r}")
        seen.add(spec.run_id)

    return Config(
        base=base,
        qc=qc,
        dsp=dsp,
        runs=runs,
        raw={"base": base_raw, "qc": qc_raw, "dsp": dsp_raw},
    )
