"""Shared, modality-neutral signal-engine input and result contracts.

This module defines the public result shape shared by the SCG and PPG
experimental engines. It deliberately contains no signal-processing logic and
no modality-specific thresholds.

CARDION is a non-medical research project. Every result produced by an engine
is explicitly marked as experimental. A heart-rate value is either an
experimental estimate accompanied by quality and diagnostics, or explicitly
unavailable with a reason code. There is no third state in which a value is
shown without uncertainty.

The string enum values and field names in this module are the stable
serialization contract intended to be mirrored by future Kotlin data classes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any

RESULT_SCHEMA_VERSION = "1.0"


class Modality(StrEnum):
    """Signal modality. SCG and PPG remain separate processing pipelines."""

    SCG = "scg"
    PPG = "ppg"


class ProcessingMode(StrEnum):
    """Whether processing is live-compatible or offline research processing.

    ``CAUSAL_LIVE`` may only use samples up to the current time and must not
    apply zero-phase filtering. ``OFFLINE_ZERO_PHASE`` is for offline analysis
    and may use future samples within a gap-free segment.
    """

    CAUSAL_LIVE = "causal_live"
    OFFLINE_ZERO_PHASE = "offline_zero_phase"


class EstimateStatus(StrEnum):
    """Whether an experimental heart-rate estimate is present."""

    EXPERIMENTAL_ESTIMATE = "experimental_estimate"
    UNAVAILABLE = "unavailable"


class QualityCategory(StrEnum):
    """Coarse, heuristic signal-quality category.

    These categories are not validated clinical or diagnostic grades. The
    numeric score behind them uses a unitless scale from 0.0 (worst) to 1.0
    (best), and category thresholds are supplied by modality configuration.
    """

    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    UNUSABLE = "unusable"
    UNRATED = "unrated"


class UnavailableReason(StrEnum):
    """Stable reason codes explaining why no experimental estimate is given."""

    INVALID_INPUT = "invalid_input"
    INSUFFICIENT_DATA = "insufficient_data"
    MISSING_SAMPLES = "missing_samples"
    IRREGULAR_SAMPLING = "irregular_sampling"
    GAP_OR_INTERRUPTION = "gap_or_interruption"
    SATURATION = "saturation"
    FLATLINE = "flatline"
    NOISE = "noise"
    MOTION_ARTIFACT = "motion_artifact"
    SIGNAL_QUALITY = "signal_quality"
    NO_CONSISTENT_ESTIMATE = "no_consistent_estimate"
    ESTIMATE_STALE = "estimate_stale"
    UNSUPPORTED_CONFIGURATION = "unsupported_configuration"
    PROCESSING_ERROR = "processing_error"


@dataclass(frozen=True)
class EngineResult:
    """Modality-neutral result returned by an experimental signal engine.

    Parameters
    ----------
    modality:
        ``scg`` or ``ppg``.
    processing_mode:
        Explicitly identifies causal live-compatible processing versus
        offline zero-phase research processing.
    estimate_status:
        ``experimental_estimate`` when ``heart_rate_bpm`` is populated, or
        ``unavailable`` when it is ``None`` and ``reason_code`` is set.
    heart_rate_bpm:
        Experimental heart-rate estimate in beats per minute, or ``None``.
        It is never a validated or diagnostic measurement.
    quality_category / quality_score:
        Heuristic quality assessment. ``quality_score`` is unitless in
        ``[0, 1]`` with larger values indicating better quality.
        ``quality_category`` is ``unrated`` exactly when the score is absent.
    measurement_timestamp_s:
        Recorded timestamp of the measurement on the same clock as the input
        timestamps, or ``None``. It must never be synthesized from sample
        indices when recorded timestamps exist.
    analyzed_duration_s:
        Elapsed recorded-timestamp span of the analyzed data in seconds (sum
        over independent gap-free segments), not a sample count divided by a
        nominal rate.
    analyzed_sample_count:
        Number of analyzed samples.
    reason_code:
        Required when ``estimate_status`` is ``unavailable`` and forbidden
        when an estimate is present.
    diagnostics:
        JSON-serializable, engine-specific measurements and stage notes. Keys
        must be strings. Diagnostics do not replace the explicit status,
        quality, or reason fields.
    schema_version:
        Version of this serialized result contract.
    experimental_only:
        Mandatory safety marker. It must remain ``True``.
    """

    modality: Modality
    processing_mode: ProcessingMode
    estimate_status: EstimateStatus
    heart_rate_bpm: float | None
    quality_category: QualityCategory
    quality_score: float | None
    measurement_timestamp_s: float | None
    analyzed_duration_s: float
    analyzed_sample_count: int
    reason_code: UnavailableReason | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = RESULT_SCHEMA_VERSION
    experimental_only: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.experimental_only, bool) or not self.experimental_only:
            raise ValueError("experimental_only must remain True for CARDION results")
        if not isinstance(self.modality, Modality):
            raise ValueError("modality must be a Modality value")
        if not isinstance(self.processing_mode, ProcessingMode):
            raise ValueError("processing_mode must be a ProcessingMode value")
        if not isinstance(self.estimate_status, EstimateStatus):
            raise ValueError("estimate_status must be an EstimateStatus value")
        if not isinstance(self.quality_category, QualityCategory):
            raise ValueError("quality_category must be a QualityCategory value")
        if self.reason_code is not None and not isinstance(
            self.reason_code, UnavailableReason
        ):
            raise ValueError("reason_code must be an UnavailableReason value or None")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")

        if (
            not isinstance(self.diagnostics, Mapping)
            or any(not isinstance(key, str) for key in self.diagnostics)
        ):
            raise ValueError("diagnostics must be a mapping with string keys")
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )

        if not _is_finite_number(self.analyzed_duration_s) or self.analyzed_duration_s < 0:
            raise ValueError("analyzed_duration_s must be finite and >= 0")
        if (
            isinstance(self.analyzed_sample_count, bool)
            or not isinstance(self.analyzed_sample_count, int)
            or self.analyzed_sample_count < 0
        ):
            raise ValueError("analyzed_sample_count must be a non-negative integer")
        if self.measurement_timestamp_s is not None and not _is_finite_number(
            self.measurement_timestamp_s
        ):
            raise ValueError("measurement_timestamp_s must be finite or None")

        _validate_quality(self.quality_category, self.quality_score)

        if self.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE:
            if not _is_finite_number(self.heart_rate_bpm) or self.heart_rate_bpm <= 0:
                raise ValueError(
                    "experimental estimates require a finite positive heart_rate_bpm"
                )
            if self.reason_code is not None:
                raise ValueError("reason_code must be None when an estimate is present")
            if self.measurement_timestamp_s is None:
                raise ValueError(
                    "experimental estimates require measurement_timestamp_s"
                )
            if self.quality_category is QualityCategory.UNRATED:
                raise ValueError("experimental estimates require a quality assessment")
            if self.analyzed_duration_s <= 0 or self.analyzed_sample_count <= 0:
                raise ValueError(
                    "experimental estimates require positive analyzed duration and samples"
                )
        else:
            if self.heart_rate_bpm is not None:
                raise ValueError("heart_rate_bpm must be None when unavailable")
            if self.reason_code is None:
                raise ValueError("unavailable results require a reason_code")

    @classmethod
    def experimental_estimate(
        cls,
        *,
        modality: Modality,
        processing_mode: ProcessingMode,
        heart_rate_bpm: float,
        quality_category: QualityCategory,
        quality_score: float,
        measurement_timestamp_s: float,
        analyzed_duration_s: float,
        analyzed_sample_count: int,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> "EngineResult":
        """Construct an explicitly experimental, quality-annotated estimate."""
        return cls(
            modality=modality,
            processing_mode=processing_mode,
            estimate_status=EstimateStatus.EXPERIMENTAL_ESTIMATE,
            heart_rate_bpm=heart_rate_bpm,
            quality_category=quality_category,
            quality_score=quality_score,
            measurement_timestamp_s=measurement_timestamp_s,
            analyzed_duration_s=analyzed_duration_s,
            analyzed_sample_count=analyzed_sample_count,
            reason_code=None,
            diagnostics=diagnostics if diagnostics is not None else {},
        )

    @classmethod
    def unavailable(
        cls,
        *,
        modality: Modality,
        processing_mode: ProcessingMode,
        reason_code: UnavailableReason,
        quality_category: QualityCategory = QualityCategory.UNRATED,
        quality_score: float | None = None,
        measurement_timestamp_s: float | None = None,
        analyzed_duration_s: float = 0.0,
        analyzed_sample_count: int = 0,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> "EngineResult":
        """Construct a result that explicitly withholds an estimate."""
        return cls(
            modality=modality,
            processing_mode=processing_mode,
            estimate_status=EstimateStatus.UNAVAILABLE,
            heart_rate_bpm=None,
            quality_category=quality_category,
            quality_score=quality_score,
            measurement_timestamp_s=measurement_timestamp_s,
            analyzed_duration_s=analyzed_duration_s,
            analyzed_sample_count=analyzed_sample_count,
            reason_code=reason_code,
            diagnostics=diagnostics if diagnostics is not None else {},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-ready dictionary with stable field names."""
        return {
            "schema_version": self.schema_version,
            "modality": str(self.modality),
            "processing_mode": str(self.processing_mode),
            "experimental_only": self.experimental_only,
            "estimate_status": str(self.estimate_status),
            "heart_rate_bpm": self.heart_rate_bpm,
            "quality_category": str(self.quality_category),
            "quality_score": self.quality_score,
            "measurement_timestamp_s": self.measurement_timestamp_s,
            "analyzed_duration_s": self.analyzed_duration_s,
            "analyzed_sample_count": self.analyzed_sample_count,
            "reason_code": (
                str(self.reason_code) if self.reason_code is not None else None
            ),
            "diagnostics": _jsonable(self.diagnostics),
        }


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def _validate_quality(category: QualityCategory, score: float | None) -> None:
    if category is QualityCategory.UNRATED:
        if score is not None:
            raise ValueError("quality_score must be None when quality is unrated")
        return
    if not _is_finite_number(score) or not 0.0 <= float(score) <= 1.0:
        raise ValueError("rated quality requires quality_score in [0, 1]")
    if score is None:
        raise ValueError("rated quality requires quality_score")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist") and callable(value.tolist):
        return _jsonable(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return _jsonable(value.item())
    return str(value)


def contract_field_names() -> tuple[str, ...]:
    """Field names of :class:`EngineResult`, useful for contract tests."""
    return tuple(item.name for item in fields(EngineResult))
