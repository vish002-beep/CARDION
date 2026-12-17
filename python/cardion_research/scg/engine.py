"""Public SCG engine facade.

``SCGEngine(config).process(input)`` validates the engine argument types, runs
the timestamp-aware preprocessing, heuristic quality, and experimental
estimation stages in order, and returns one modality-neutral
:class:`cardion_research.engine_contracts.EngineResult`.

The facade does not implement medical diagnosis or validated heartbeat
detection. Every result remains explicitly marked ``experimental_only=True``;
missing evidence is represented by an ``unavailable`` result with a stable
reason code and diagnostics, never by a fabricated numeric value.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..engine_contracts import (
    RESULT_SCHEMA_VERSION,
    EngineResult,
    EstimateStatus,
    Modality,
    ProcessingMode,
    UnavailableReason,
)
from .config import SCGConfig
from .estimation import estimate_scg
from .inputs import SCGInput
from .preprocessing import preprocess_scg
from .quality import assess_scg_quality


class SCGEngine:
    """Experimental, non-medical SCG processing engine."""

    def __init__(self, config: SCGConfig) -> None:
        if not isinstance(config, SCGConfig):
            raise TypeError("config must be an SCGConfig instance")
        self._config = config

    @property
    def config(self) -> SCGConfig:
        """The immutable configuration used by this engine instance."""
        return self._config

    def process(
        self,
        data: SCGInput,
        *,
        now_s: float | None = None,
    ) -> EngineResult:
        """Process one validated SCG input into one result contract.

        Parameters
        ----------
        data:
            Validated :class:`SCGInput` preserving recorded timestamps, explicit
            missing slots, and explicit sensor interruptions.
        now_s:
            Optional current-time stamp on the same seconds clock as the input
            timestamps, used only for live stale-estimate expiry. When omitted,
            staleness is not evaluated.
        """
        if not isinstance(data, SCGInput):
            raise TypeError("data must be an SCGInput instance")
        if now_s is not None and (
            isinstance(now_s, (bool, np.bool_)) or not _is_finite_number(now_s)
        ):
            raise ValueError("now_s must be finite or None")

        config = self._config
        mode = config.processing_mode
        digest = config.digest()
        input_diagnostics = _input_diagnostics(data)
        stages_completed: list[str] = ["input_validation"]

        try:
            preprocessed = preprocess_scg(data, config)
            stages_completed.append("preprocessing")
            quality = assess_scg_quality(preprocessed, config)
            stages_completed.append("quality_assessment")
            estimation = estimate_scg(preprocessed, quality, config, now_s=now_s)
            stages_completed.append("estimation")
        except Exception as exc:  # pragma: no cover - defensive public boundary
            diagnostics: dict[str, Any] = {
                "schema_version": RESULT_SCHEMA_VERSION,
                "stage": "engine",
                "modality": Modality.SCG.value,
                "config_digest": digest,
                "processing_mode": mode.value,
                "stages_completed": stages_completed,
                "input": input_diagnostics,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            return EngineResult.unavailable(
                modality=Modality.SCG,
                processing_mode=mode,
                reason_code=UnavailableReason.PROCESSING_ERROR,
                diagnostics=diagnostics,
            )

        stages_completed.append("result_contract")
        diagnostics = _engine_diagnostics(
            mode=mode,
            digest=digest,
            input_diagnostics=input_diagnostics,
            stages_completed=stages_completed,
            preprocessed=preprocessed,
            quality=quality,
            estimation=estimation,
        )

        if estimation.estimate_status is EstimateStatus.EXPERIMENTAL_ESTIMATE:
            if estimation.heart_rate_bpm is None or estimation.measurement_timestamp_s is None:
                return EngineResult.unavailable(
                    modality=Modality.SCG,
                    processing_mode=mode,
                    reason_code=UnavailableReason.PROCESSING_ERROR,
                    quality_category=estimation.quality_category,
                    quality_score=estimation.quality_score,
                    diagnostics={
                        **diagnostics,
                        "error_type": "InconsistentEstimationResult",
                        "error_message": (
                            "experimental estimate lacked a heart rate or measurement "
                            "timestamp"
                        ),
                    },
                )
            return EngineResult.experimental_estimate(
                modality=Modality.SCG,
                processing_mode=mode,
                heart_rate_bpm=float(estimation.heart_rate_bpm),
                quality_category=estimation.quality_category,
                quality_score=float(estimation.quality_score),  # type: ignore[arg-type]
                measurement_timestamp_s=float(estimation.measurement_timestamp_s),
                analyzed_duration_s=float(estimation.analyzed_duration_s),
                analyzed_sample_count=int(estimation.analyzed_sample_count),
                diagnostics=diagnostics,
            )

        reason = estimation.reason_code or UnavailableReason.PROCESSING_ERROR
        return EngineResult.unavailable(
            modality=Modality.SCG,
            processing_mode=mode,
            reason_code=reason,
            quality_category=estimation.quality_category,
            quality_score=(
                float(estimation.quality_score)
                if estimation.quality_score is not None
                else None
            ),
            measurement_timestamp_s=estimation.measurement_timestamp_s,
            analyzed_duration_s=float(estimation.analyzed_duration_s),
            analyzed_sample_count=int(estimation.analyzed_sample_count),
            diagnostics=diagnostics,
        )


def _input_diagnostics(data: SCGInput) -> dict[str, Any]:
    metadata = data.metadata
    return {
        "n_samples": int(data.n_samples),
        "n_missing": int(data.n_missing),
        "missing_fraction": (
            float(data.n_missing / data.n_samples) if data.n_samples else 0.0
        ),
        "recorded_time_span_s": float(data.time_span_s),
        "acceleration_units": metadata.acceleration_units,
        "nominal_sampling_rate_hz": float(metadata.nominal_sampling_rate_hz),
        "effective_sampling_rate_hz": (
            float(metadata.effective_sampling_rate_hz)
            if metadata.effective_sampling_rate_hz is not None
            else None
        ),
        "sensor_name": metadata.sensor_name,
        "platform": metadata.platform,
        "session_id": metadata.session_id,
        "recording_id": metadata.recording_id,
        "subject_id": metadata.subject_id,
        "notes": metadata.notes,
        "n_interruptions": len(data.interruptions),
        "interruption_reasons": [item.reason for item in data.interruptions],
    }


def _engine_diagnostics(
    *,
    mode: ProcessingMode,
    digest: str,
    input_diagnostics: dict[str, Any],
    stages_completed: list[str],
    preprocessed: Any,
    quality: Any,
    estimation: Any,
) -> dict[str, Any]:
    skipped = [
        {
            "start_sample": int(item.start_sample),
            "stop_sample": int(item.stop_sample),
            "reason": item.reason,
            "duration_s": float(item.duration_s),
            "diagnostics": dict(item.diagnostics),
        }
        for item in preprocessed.skipped_segments
    ]
    segments = [
        {
            "segment_index": int(item.segment_index),
            "start_sample": int(item.start_sample),
            "stop_sample": int(item.stop_sample),
            "duration_s": float(item.duration_s),
            "filter_mode": item.filter_mode,
            "measurements": dict(item.measurements),
        }
        for item in preprocessed.segments
    ]
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "stage": "engine",
        "modality": Modality.SCG.value,
        "config_digest": digest,
        "processing_mode": mode.value,
        "stage_order": [
            "input_validation",
            "preprocessing",
            "quality_assessment",
            "estimation",
            "result_contract",
        ],
        "stages_completed": list(stages_completed),
        "experimental_only": True,
        "input": dict(input_diagnostics),
        "preprocessing": {
            "diagnostics": dict(preprocessed.diagnostics),
            "failure_reason": (
                preprocessed.failure_reason.value
                if preprocessed.failure_reason is not None
                else None
            ),
            "failure_detail": preprocessed.failure_detail,
            "segments": segments,
            "skipped_segments": skipped,
        },
        "quality": dict(quality.diagnostics),
        "estimation": dict(estimation.diagnostics),
    }


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(float(value)))
    )
