"""Explicit PPG engine configuration and validated YAML loading.

All thresholds in this configuration are exploratory PPG heuristics. They are
not validated diagnostic criteria and have not been tuned against labelled PPG
data (none is available in this workspace). Each resolved configuration has a
stable SHA-256 digest recorded with engine results for reproducibility.

Processing mode is explicit: causal live-compatible processing and offline
zero-phase research processing are never merged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from ..engine_contracts import ProcessingMode

PPG_CONFIG_SCHEMA_VERSION = "1.0"
_IGNORED_KEYS = {"rationale", "notes", "description", "comment"}
_POLARITY_CHOICES = ("auto", "positive", "negative")


class PPGConfigError(RuntimeError):
    """Raised when PPG configuration is missing or invalid."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys instead of overwriting."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise PPGConfigError(f"configuration key is not hashable: {key!r}") from exc
        if duplicate:
            raise PPGConfigError(f"duplicate configuration key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class PPGFilterConfig:
    order: int
    band_low_hz: float
    band_high_hz: float

    def __post_init__(self) -> None:
        if isinstance(self.order, bool) or not isinstance(self.order, int) or self.order < 1:
            raise PPGConfigError("filters.order must be an integer >= 1")
        if not _finite_positive(self.band_low_hz):
            raise PPGConfigError("filters.band_low_hz must be finite and positive")
        if not _finite_positive(self.band_high_hz):
            raise PPGConfigError("filters.band_high_hz must be finite and positive")
        if self.band_high_hz <= self.band_low_hz:
            raise PPGConfigError("filters.band_high_hz must exceed band_low_hz")


@dataclass(frozen=True)
class PPGTimingConfig:
    gap_rel_factor: float
    gap_abs_floor_s: float
    min_segment_duration_s: float
    max_interval_deviation_ratio: float

    def __post_init__(self) -> None:
        for name in ("gap_rel_factor", "gap_abs_floor_s", "min_segment_duration_s"):
            if not _finite_positive(getattr(self, name)):
                raise PPGConfigError(f"timing.{name} must be finite and positive")
        ratio = self.max_interval_deviation_ratio
        if not _finite_positive(ratio) or float(ratio) >= 1.0:
            raise PPGConfigError(
                "timing.max_interval_deviation_ratio must be finite and lie in (0, 1)"
            )


@dataclass(frozen=True)
class PPGDataConfig:
    max_missing_fraction: float
    max_contiguous_missing_s: float

    def __post_init__(self) -> None:
        if (
            not _is_finite_number(self.max_missing_fraction)
            or not 0.0 <= float(self.max_missing_fraction) <= 1.0
        ):
            raise PPGConfigError("missing_data.max_missing_fraction must lie in [0, 1]")
        if (
            not _is_finite_number(self.max_contiguous_missing_s)
            or self.max_contiguous_missing_s < 0
        ):
            raise PPGConfigError(
                "missing_data.max_contiguous_missing_s must be finite and >= 0"
            )


@dataclass(frozen=True)
class PPGArtifactConfig:
    window_s: float
    factor: float

    def __post_init__(self) -> None:
        if not _finite_positive(self.window_s):
            raise PPGConfigError("artifact.window_s must be finite and positive")
        if not _finite_positive(self.factor):
            raise PPGConfigError("artifact.factor must be finite and positive")


@dataclass(frozen=True)
class PPGQualityConfig:
    flatline_std: float
    max_clipped_fraction: float
    min_clipped_run_samples: int
    max_artifact_fraction: float
    min_quality_score: float
    fair_min_score: float
    good_min_score: float
    noise_flatness_threshold: float
    noise_flatness_ceiling: float

    def __post_init__(self) -> None:
        if not _finite_positive(self.flatline_std):
            raise PPGConfigError("quality.flatline_std must be finite and positive")
        for name in (
            "max_clipped_fraction",
            "max_artifact_fraction",
            "min_quality_score",
            "fair_min_score",
            "good_min_score",
        ):
            value = getattr(self, name)
            if not _is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
                raise PPGConfigError(f"quality.{name} must lie in [0, 1]")
        if (
            isinstance(self.min_clipped_run_samples, bool)
            or not isinstance(self.min_clipped_run_samples, int)
            or self.min_clipped_run_samples < 1
        ):
            raise PPGConfigError(
                "quality.min_clipped_run_samples must be an integer >= 1"
            )
        if not (
            float(self.min_quality_score)
            <= float(self.fair_min_score)
            <= float(self.good_min_score)
        ):
            raise PPGConfigError(
                "quality category thresholds must satisfy "
                "min_quality_score <= fair_min_score <= good_min_score"
            )
        threshold = self.noise_flatness_threshold
        ceiling = self.noise_flatness_ceiling
        if not _is_finite_number(threshold) or not 0.0 <= float(threshold) < 1.0:
            raise PPGConfigError(
                "quality.noise_flatness_threshold must lie in [0, 1)"
            )
        if not _is_finite_number(ceiling) or not 0.0 < float(ceiling) <= 1.0:
            raise PPGConfigError(
                "quality.noise_flatness_ceiling must lie in (0, 1]"
            )
        if float(ceiling) <= float(threshold):
            raise PPGConfigError(
                "quality.noise_flatness_ceiling must exceed noise_flatness_threshold"
            )


@dataclass(frozen=True)
class PPGEstimationConfig:
    min_bpm: float
    max_bpm: float
    min_interval_count: int
    max_interval_cv: float
    stale_after_s: float
    min_prominence_ratio: float
    min_height_ratio: float
    polarity: str

    def __post_init__(self) -> None:
        if not _finite_positive(self.min_bpm) or not _finite_positive(self.max_bpm):
            raise PPGConfigError("estimation min_bpm and max_bpm must be positive")
        if self.max_bpm <= self.min_bpm:
            raise PPGConfigError("estimation.max_bpm must exceed min_bpm")
        if (
            isinstance(self.min_interval_count, bool)
            or not isinstance(self.min_interval_count, int)
            or self.min_interval_count < 1
        ):
            raise PPGConfigError("estimation.min_interval_count must be an integer >= 1")
        if not _finite_positive(self.max_interval_cv):
            raise PPGConfigError(
                "estimation.max_interval_cv must be finite and positive"
            )
        if not _finite_positive(self.stale_after_s):
            raise PPGConfigError(
                "estimation.stale_after_s must be finite and positive"
            )
        for name in ("min_prominence_ratio", "min_height_ratio"):
            value = getattr(self, name)
            if not _is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
                raise PPGConfigError(f"estimation.{name} must lie in [0, 1]")
        if not _finite_positive(self.min_prominence_ratio):
            raise PPGConfigError(
                "estimation.min_prominence_ratio must be finite and positive"
            )
        if not isinstance(self.polarity, str) or self.polarity not in _POLARITY_CHOICES:
            raise PPGConfigError(
                f"estimation.polarity must be one of {list(_POLARITY_CHOICES)!r}"
            )


@dataclass(frozen=True)
class PPGConfig:
    schema_version: str
    processing_mode: ProcessingMode
    filters: PPGFilterConfig
    timing: PPGTimingConfig
    missing_data: PPGDataConfig
    artifact: PPGArtifactConfig
    quality: PPGQualityConfig
    estimation: PPGEstimationConfig

    def __post_init__(self) -> None:
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise PPGConfigError("schema_version must be a non-empty string")
        if not isinstance(self.processing_mode, ProcessingMode):
            raise PPGConfigError("processing_mode must be a ProcessingMode value")

    def digest(self) -> str:
        """Stable SHA-256 over the resolved configuration."""
        payload = _jsonable(asdict(self))
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def load_ppg_config(
    path: Path,
    *,
    processing_mode: ProcessingMode | str | None = None,
) -> PPGConfig:
    """Load and validate one PPG YAML configuration file.

    ``processing_mode`` may be supplied to explicitly select a processing
    profile without editing the file; the override is included in the returned
    configuration and its digest.
    """
    path = Path(path)
    if not path.exists():
        raise PPGConfigError(f"configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except PPGConfigError:
        raise
    except (OSError, yaml.YAMLError) as exc:
        raise PPGConfigError(f"could not read configuration {path}: {exc}") from exc
    if raw is None:
        raise PPGConfigError(f"configuration file is empty: {path}")
    if not isinstance(raw, dict):
        raise PPGConfigError(f"configuration file must contain a mapping: {path}")

    _check_keys(
        raw,
        {
            "schema_version",
            "processing",
            "filters",
            "timing",
            "missing_data",
            "artifact",
            "quality",
            "estimation",
        },
        "root",
    )

    processing = _section(raw, "processing")
    _check_keys(processing, {"mode"}, "processing")
    if "mode" not in processing:
        raise PPGConfigError("processing.mode is required")
    mode_value: Any = (
        processing_mode if processing_mode is not None else processing["mode"]
    )
    try:
        mode = (
            mode_value
            if isinstance(mode_value, ProcessingMode)
            else ProcessingMode(str(mode_value))
        )
    except ValueError as exc:
        raise PPGConfigError(
            f"processing.mode must be one of {[item.value for item in ProcessingMode]}"
        ) from exc

    filter_data = _section(raw, "filters")
    _check_keys(filter_data, {"order", "band_low_hz", "band_high_hz"}, "filters")
    timing_data = _section(raw, "timing")
    _check_keys(
        timing_data,
        {
            "gap_rel_factor",
            "gap_abs_floor_s",
            "min_segment_duration_s",
            "max_interval_deviation_ratio",
        },
        "timing",
    )
    data_data = _section(raw, "missing_data")
    _check_keys(
        data_data,
        {"max_missing_fraction", "max_contiguous_missing_s"},
        "missing_data",
    )
    artifact_data = _section(raw, "artifact")
    _check_keys(artifact_data, {"window_s", "factor"}, "artifact")
    quality_data = _section(raw, "quality")
    _check_keys(
        quality_data,
        {
            "flatline_std",
            "max_clipped_fraction",
            "min_clipped_run_samples",
            "max_artifact_fraction",
            "min_quality_score",
            "fair_min_score",
            "good_min_score",
            "noise_flatness_threshold",
            "noise_flatness_ceiling",
        },
        "quality",
    )
    estimation_data = _section(raw, "estimation")
    _check_keys(
        estimation_data,
        {
            "min_bpm",
            "max_bpm",
            "min_interval_count",
            "max_interval_cv",
            "stale_after_s",
            "min_prominence_ratio",
            "min_height_ratio",
            "polarity",
        },
        "estimation",
    )

    schema_version = raw.get("schema_version", PPG_CONFIG_SCHEMA_VERSION)
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise PPGConfigError("schema_version must be a non-empty string")

    return PPGConfig(
        schema_version=schema_version,
        processing_mode=mode,
        filters=_build(PPGFilterConfig, filter_data, "filters"),
        timing=_build(PPGTimingConfig, timing_data, "timing"),
        missing_data=_build(PPGDataConfig, data_data, "missing_data"),
        artifact=_build(PPGArtifactConfig, artifact_data, "artifact"),
        quality=_build(PPGQualityConfig, quality_data, "quality"),
        estimation=_build(PPGEstimationConfig, estimation_data, "estimation"),
    )


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in raw:
        raise PPGConfigError(f"missing required section: {name}")
    section = raw[name]
    if not isinstance(section, dict):
        raise PPGConfigError(f"section {name} must be a mapping")
    return section


def _check_keys(data: dict[str, Any], allowed: set[str], source: str) -> None:
    unknown = set(data) - allowed - _IGNORED_KEYS
    if unknown:
        raise PPGConfigError(f"unknown keys in {source}: {sorted(unknown)}")


def _build(dataclass_type: type, data: dict[str, Any], source: str):
    known = {item.name for item in fields(dataclass_type)}
    missing = sorted(known - set(data))
    if missing:
        raise PPGConfigError(f"missing keys in {source}: {missing}")
    kwargs = {name: data[name] for name in known}
    try:
        return dataclass_type(**kwargs)
    except PPGConfigError:
        raise
    except TypeError as exc:
        raise PPGConfigError(f"invalid configuration in {source}: {exc}") from exc


def _jsonable(value: Any) -> Any:
    if isinstance(value, ProcessingMode):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and float(value) == float(value)
        and float(value) not in (float("inf"), float("-inf"))
    )


def _finite_positive(value: object) -> bool:
    return _is_finite_number(value) and float(value) > 0
