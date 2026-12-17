"""Transparent heuristic SCG signal-quality assessment.

Quality here is a software-side, exploratory heuristic. It combines recorded
preprocessing/artifact measurements and a coarse spectral-flatness noise proxy
into a unitless score in ``[0, 1]`` (larger is better) and a category. It does
not establish that a cardiac signal is present, and it is not a validated
clinical grade.

The stage is deliberately separate from preprocessing and estimation:

* no samples are modified, filled, or rejected here;
* each preprocessed segment receives its own score/category and 0-based
  ``segment_index`` reference;
* result-level global gates (missing-data and motion-rejection fractions) can
  mark the overall quality unusable and withhold all segments from estimation;
* no heart rate or candidate event is produced.

All thresholds are exploratory heuristics from
:class:`cardion_research.scg.config.SCGConfig`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..dsp.spectral import SpectralError, welch_psd
from ..engine_contracts import ProcessingMode, QualityCategory, UnavailableReason
from .config import SCGConfig
from .preprocessing import SCGPreprocessResult, SCGPreprocessedSegment


@dataclass(frozen=True)
class SCGSegmentQuality:
    """Per-segment signal-quality assessment.

    ``rejection_reason`` is ``None`` exactly when the segment's category is not
    ``unusable``. Segment-level scores do not by themselves account for
    result-level global gates; see :attr:`SCGQualityResult.usable_segment_indices`.
    """

    segment_index: int
    quality_score: float
    quality_category: QualityCategory
    rejection_reason: UnavailableReason | None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.segment_index, bool)
            or not isinstance(self.segment_index, int)
            or self.segment_index < 0
        ):
            raise ValueError("segment_index must be a non-negative integer")
        if not _is_finite_number(self.quality_score) or not 0.0 <= float(
            self.quality_score
        ) <= 1.0:
            raise ValueError("quality_score must be finite and lie in [0, 1]")
        if not isinstance(self.quality_category, QualityCategory):
            raise ValueError("quality_category must be a QualityCategory value")
        if self.quality_category is QualityCategory.UNRATED:
            raise ValueError("per-segment quality cannot be unrated")
        if self.rejection_reason is not None and not isinstance(
            self.rejection_reason, UnavailableReason
        ):
            raise ValueError(
                "rejection_reason must be an UnavailableReason or None"
            )
        unusable = self.quality_category is QualityCategory.UNUSABLE
        if unusable and self.rejection_reason is None:
            raise ValueError("unusable segments require a rejection_reason")
        if not unusable and self.rejection_reason is not None:
            raise ValueError("non-unusable segments must not have a rejection_reason")
        if not isinstance(self.metrics, Mapping) or any(
            not isinstance(key, str) for key in self.metrics
        ):
            raise ValueError("metrics must be a mapping with string keys")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@dataclass(frozen=True)
class SCGQualityResult:
    """Result of one SCG quality-assessment pass.

    Invariants
    ----------
    * With no preprocessed segments, quality is ``unrated``, ``quality_score``
      is ``None``, and ``reason_code`` is required.
    * With segments, ``quality_score`` is finite in ``[0, 1]`` and quality is
      not ``unrated``.
    * ``usable_segment_indices`` contains indices into ``segment_qualities`` in
      ascending order; when it is empty, ``reason_code`` is required.
    * When usable segments exist, ``reason_code`` is ``None``, aggregate
      quality is not ``unusable``, and aggregate duration/sample counts sum only
      usable segments.
    """

    processing_mode: ProcessingMode
    config_digest: str
    quality_category: QualityCategory
    quality_score: float | None
    usable_segment_indices: tuple[int, ...]
    segment_qualities: tuple[SCGSegmentQuality, ...]
    reason_code: UnavailableReason | None
    analyzed_duration_s: float
    analyzed_sample_count: int
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.processing_mode, ProcessingMode):
            raise ValueError("processing_mode must be a ProcessingMode value")
        if not isinstance(self.config_digest, str) or not self.config_digest.strip():
            raise ValueError("config_digest must be a non-empty string")
        if not isinstance(self.quality_category, QualityCategory):
            raise ValueError("quality_category must be a QualityCategory value")
        segments = tuple(self.segment_qualities)
        if any(not isinstance(item, SCGSegmentQuality) for item in segments):
            raise ValueError(
                "segment_qualities must contain SCGSegmentQuality values"
            )
        object.__setattr__(self, "segment_qualities", segments)
        usable = tuple(self.usable_segment_indices)
        if any(
            isinstance(item, bool) or not isinstance(item, int) for item in usable
        ):
            raise ValueError("usable_segment_indices must contain integers")
        if tuple(sorted(set(usable))) != usable:
            raise ValueError(
                "usable_segment_indices must be unique and ascending"
            )
        valid_indices = {segment.segment_index for segment in segments}
        if any(item not in valid_indices for item in usable):
            raise ValueError(
                "usable_segment_indices must reference existing segment indices"
            )
        object.__setattr__(self, "usable_segment_indices", usable)
        if not isinstance(self.diagnostics, Mapping) or any(
            not isinstance(key, str) for key in self.diagnostics
        ):
            raise ValueError("diagnostics must be a mapping with string keys")
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        if self.reason_code is not None and not isinstance(
            self.reason_code, UnavailableReason
        ):
            raise ValueError("reason_code must be an UnavailableReason or None")

        if not _is_finite_number(self.analyzed_duration_s) or self.analyzed_duration_s < 0:
            raise ValueError("analyzed_duration_s must be finite and >= 0")
        if (
            isinstance(self.analyzed_sample_count, bool)
            or not isinstance(self.analyzed_sample_count, int)
            or self.analyzed_sample_count < 0
        ):
            raise ValueError("analyzed_sample_count must be a non-negative integer")

        if not segments:
            if self.quality_category is not QualityCategory.UNRATED:
                raise ValueError("quality must be unrated when no segments exist")
            if self.quality_score is not None:
                raise ValueError("quality_score must be None when unrated")
            if usable:
                raise ValueError("usable_segment_indices must be empty without segments")
            if self.reason_code is None:
                raise ValueError("reason_code is required when no segments exist")
            if self.analyzed_duration_s != 0 or self.analyzed_sample_count != 0:
                raise ValueError(
                    "no segments means analyzed duration and sample count must be zero"
                )
            return

        if self.quality_category is QualityCategory.UNRATED:
            raise ValueError("quality with segments cannot be unrated")
        if not _is_finite_number(self.quality_score) or not 0.0 <= float(
            self.quality_score
        ) <= 1.0:
            raise ValueError("quality_score must be finite and lie in [0, 1]")
        if usable:
            if self.reason_code is not None:
                raise ValueError("reason_code must be None when usable segments exist")
            if self.quality_category is QualityCategory.UNUSABLE:
                raise ValueError("usable segments require non-unusable aggregate quality")
        else:
            if self.reason_code is None:
                raise ValueError("reason_code is required when no segment is usable")
            if self.quality_category is not QualityCategory.UNUSABLE:
                raise ValueError(
                    "aggregate quality must be unusable when no segment is usable"
                )


def assess_scg_quality(
    preprocessed: SCGPreprocessResult,
    config: SCGConfig,
) -> SCGQualityResult:
    """Assess heuristic signal quality from one SCG preprocessing result.

    The function is deterministic and side-effect free: it does not modify the
    preprocessing result or its arrays.
    """
    if not isinstance(preprocessed, SCGPreprocessResult):
        raise TypeError("preprocessed must be an SCGPreprocessResult instance")
    if not isinstance(config, SCGConfig):
        raise TypeError("config must be an SCGConfig instance")
    if preprocessed.processing_mode is not config.processing_mode:
        raise ValueError(
            "preprocessing and quality configuration processing modes differ"
        )

    digest = config.digest()
    mode = config.processing_mode
    diagnostics_in = preprocessed.diagnostics
    effective_fs_raw = diagnostics_in.get("effective_sampling_rate_hz")
    effective_fs: float | None = (
        float(effective_fs_raw)
        if _is_finite_number(effective_fs_raw) and float(effective_fs_raw) > 0
        else None
    )

    base_diagnostics: dict[str, Any] = {
        "config_digest": digest,
        "processing_mode": mode.value,
        "stage": "quality",
        "effective_sampling_rate_hz": effective_fs,
        "n_preprocessed_segments": len(preprocessed.segments),
        "n_skipped_preprocess_spans": len(preprocessed.skipped_segments),
        "preprocess_failure_reason": (
            preprocessed.failure_reason.value
            if preprocessed.failure_reason is not None
            else None
        ),
        "preprocess_failure_detail": preprocessed.failure_detail,
        "preprocess_diagnostics": dict(diagnostics_in),
        "quality_thresholds": {
            "min_quality_score": float(config.quality.min_quality_score),
            "fair_min_score": float(config.quality.fair_min_score),
            "good_min_score": float(config.quality.good_min_score),
            "max_clipped_fraction": float(config.quality.max_clipped_fraction),
            "max_motion_fraction": float(config.quality.max_motion_fraction),
            "noise_flatness_threshold": float(
                config.quality.noise_flatness_threshold
            ),
            "noise_flatness_ceiling": float(config.quality.noise_flatness_ceiling),
        },
        "global_missing_rejection": False,
        "global_motion_rejection": False,
        "noise_flatness_available": False,
    }

    if not preprocessed.segments:
        reason = preprocessed.failure_reason or UnavailableReason.INSUFFICIENT_DATA
        diagnostics = dict(base_diagnostics)
        diagnostics["no_segment_reason"] = reason.value
        return SCGQualityResult(
            processing_mode=mode,
            config_digest=digest,
            quality_category=QualityCategory.UNRATED,
            quality_score=None,
            usable_segment_indices=(),
            segment_qualities=(),
            reason_code=reason,
            analyzed_duration_s=0.0,
            analyzed_sample_count=0,
            diagnostics=diagnostics,
        )
    if effective_fs is None:
        raise ValueError(
            "preprocessing diagnostics lack a valid effective sampling rate"
        )

    missing_rejected = bool(
        diagnostics_in.get("missing_fraction_exceeded", False)
        or diagnostics_in.get("contiguous_missing_span_exceeded", False)
    )
    motion_rejected_fraction = diagnostics_in.get("motion_rejected_fraction", 0.0)
    if not _is_finite_number(motion_rejected_fraction):
        motion_rejected_fraction = 0.0
    motion_rejected = float(motion_rejected_fraction) > float(
        config.quality.max_motion_fraction
    )

    global_rejection: UnavailableReason | None = None
    if missing_rejected:
        global_rejection = UnavailableReason.MISSING_SAMPLES
    elif motion_rejected:
        global_rejection = UnavailableReason.MOTION_ARTIFACT

    base_diagnostics["global_missing_rejection"] = missing_rejected
    base_diagnostics["global_motion_rejection"] = motion_rejected
    base_diagnostics["motion_rejected_fraction"] = float(motion_rejected_fraction)

    segment_qualities: list[SCGSegmentQuality] = []
    all_noise_available = True
    for segment in preprocessed.segments:
        quality_item, noise_available = _score_segment(
            segment=segment,
            config=config,
            effective_fs=effective_fs,
        )
        segment_qualities.append(quality_item)
        all_noise_available = all_noise_available and noise_available
    base_diagnostics["noise_flatness_available"] = all_noise_available

    segment_by_index = {item.segment_index: item for item in segment_qualities}
    usable_indices: list[int] = []
    if global_rejection is None:
        usable_indices = [
            segment.segment_index
            for segment in preprocessed.segments
            if segment_by_index[segment.segment_index].quality_category
            is not QualityCategory.UNUSABLE
        ]

    rejected_indices = [
        item.segment_index
        for item in segment_qualities
        if item.segment_index not in set(usable_indices)
    ]
    base_diagnostics["n_usable_segments"] = len(usable_indices)
    base_diagnostics["n_rejected_segments"] = len(rejected_indices)
    base_diagnostics["usable_segment_indices"] = list(usable_indices)
    base_diagnostics["rejected_segment_indices"] = list(rejected_indices)
    base_diagnostics["segment_quality"] = [
        {
            "segment_index": item.segment_index,
            "quality_score": float(item.quality_score),
            "quality_category": item.quality_category.value,
            "rejection_reason": (
                item.rejection_reason.value
                if item.rejection_reason is not None
                else None
            ),
            "metrics": dict(item.metrics),
        }
        for item in segment_qualities
    ]

    if usable_indices:
        usable_segments = [
            segment
            for segment in preprocessed.segments
            if segment.segment_index in set(usable_indices)
        ]
        total_duration = float(sum(segment.duration_s for segment in usable_segments))
        aggregate_score = _duration_weighted_score(
            usable_segments, segment_by_index
        )
        aggregate_category = _category_for_score(aggregate_score, config)
        return SCGQualityResult(
            processing_mode=mode,
            config_digest=digest,
            quality_category=aggregate_category,
            quality_score=aggregate_score,
            usable_segment_indices=tuple(usable_indices),
            segment_qualities=tuple(segment_qualities),
            reason_code=None,
            analyzed_duration_s=total_duration,
            analyzed_sample_count=int(
                sum(segment.stop_sample - segment.start_sample for segment in usable_segments)
            ),
            diagnostics=base_diagnostics,
        )

    # No usable segment: keep a transparent score when segments were scored,
    # but force aggregate quality to unusable and provide an explicit reason.
    all_score = _duration_weighted_score(preprocessed.segments, segment_by_index)
    if global_rejection is not None:
        reason = global_rejection
    else:
        rejected_reasons = {
            item.rejection_reason
            for item in segment_qualities
            if item.rejection_reason is not None
        }
        if rejected_reasons == {UnavailableReason.NOISE}:
            reason = UnavailableReason.NOISE
        else:
            reason = UnavailableReason.SIGNAL_QUALITY
    base_diagnostics["no_usable_reason"] = reason.value
    return SCGQualityResult(
        processing_mode=mode,
        config_digest=digest,
        quality_category=QualityCategory.UNUSABLE,
        quality_score=all_score,
        usable_segment_indices=(),
        segment_qualities=tuple(segment_qualities),
        reason_code=reason,
        analyzed_duration_s=0.0,
        analyzed_sample_count=0,
        diagnostics=base_diagnostics,
    )


def _score_segment(
    *,
    segment: SCGPreprocessedSegment,
    config: SCGConfig,
    effective_fs: float,
) -> tuple[SCGSegmentQuality, bool]:
    measurements = segment.measurements
    clipped_fraction = _number_or_default(measurements.get("clipped_fraction"), 0.0)
    clipped_count = _number_or_default(measurements.get("clipped_count"), 0.0)
    if clipped_count < 3:
        # A handful of samples can naturally sit at an axis extreme without
        # representing rail saturation; only count it when the artifact
        # threshold (at least three extreme samples) is meaningful.
        clipped_fraction = 0.0
    motion_fraction = _number_or_default(
        measurements.get("motion_fraction_in_base"), 0.0
    )
    interval_deviation = _number_or_default(
        measurements.get("max_interval_deviation_ratio"), 0.0
    )
    flatline_axes = tuple(measurements.get("flatline_axes", ()))

    clipped_ratio = clipped_fraction / max(
        float(config.quality.max_clipped_fraction), 1e-12
    )
    motion_ratio = motion_fraction / max(
        float(config.quality.max_motion_fraction), 1e-12
    )
    irregularity_ratio = interval_deviation / max(
        float(config.timing.max_interval_deviation_ratio), 1e-12
    )
    clipping_penalty = 0.25 * min(max(clipped_ratio, 0.0), 1.0)
    motion_penalty = 0.25 * min(max(motion_ratio, 0.0), 1.0)
    irregularity_penalty = 0.15 * min(max(irregularity_ratio, 0.0), 1.0)
    flatline_penalty = 0.30 * min(len(flatline_axes) / 3.0, 1.0)
    artifact_score = float(
        min(
            max(
                1.0
                - clipping_penalty
                - motion_penalty
                - irregularity_penalty
                - flatline_penalty,
                0.0,
            ),
            1.0,
        )
    )

    noise_flatness, noise_available = _spectral_flatness(
        segment, config, effective_fs
    )
    if noise_flatness is None:
        noise_score = 1.0
    else:
        threshold = float(config.quality.noise_flatness_threshold)
        ceiling = float(config.quality.noise_flatness_ceiling)
        if noise_flatness <= threshold:
            noise_score = 1.0
        elif noise_flatness >= ceiling:
            noise_score = 0.0
        else:
            noise_score = float(
                (ceiling - noise_flatness) / (ceiling - threshold)
            )
    quality_score = float(
        min(max(artifact_score * noise_score, 0.0), 1.0)
    )
    category = _category_for_score(quality_score, config)
    rejection_reason: UnavailableReason | None = None
    if category is QualityCategory.UNUSABLE:
        artifact_loss = 1.0 - artifact_score
        noise_loss = 1.0 - noise_score
        if noise_loss >= artifact_loss and noise_loss > 0.0:
            rejection_reason = UnavailableReason.NOISE
        else:
            rejection_reason = UnavailableReason.SIGNAL_QUALITY
    metrics: dict[str, Any] = {
        "artifact_score": artifact_score,
        "noise_score": noise_score,
        "noise_flatness": noise_flatness,
        "noise_flatness_available": bool(noise_available),
        "clipped_fraction": float(clipped_fraction),
        "motion_fraction_in_base": float(motion_fraction),
        "max_interval_deviation_ratio": float(interval_deviation),
        "flatline_axes": list(flatline_axes),
        "clipping_penalty": float(clipping_penalty),
        "motion_penalty": float(motion_penalty),
        "irregularity_penalty": float(irregularity_penalty),
        "flatline_penalty": float(flatline_penalty),
        "duration_s": float(segment.duration_s),
        "n_samples": int(segment.stop_sample - segment.start_sample),
        "effective_sampling_rate_hz": float(effective_fs),
    }
    return (
        SCGSegmentQuality(
            segment_index=segment.segment_index,
            quality_score=quality_score,
            quality_category=category,
            rejection_reason=rejection_reason,
            metrics=metrics,
        ),
        bool(noise_available),
    )


def _spectral_flatness(
    segment: SCGPreprocessedSegment,
    config: SCGConfig,
    effective_fs: float,
) -> tuple[float | None, bool]:
    magnitude = np.asarray(segment.magnitude, dtype=np.float64)
    if magnitude.size < 8:
        return None, False
    try:
        frequencies, power = welch_psd(magnitude, effective_fs, nperseg_s=4.0)
    except (SpectralError, ValueError):
        return None, False
    nyquist = effective_fs / 2.0
    low = float(config.filters.band_low_hz)
    high = min(float(config.filters.band_high_hz), nyquist * 0.99)
    mask = (frequencies >= low) & (frequencies <= high) & (power > 0)
    values = np.asarray(power[mask], dtype=np.float64)
    if values.size < 3 or not np.all(np.isfinite(values)):
        return None, False
    arithmetic = float(np.mean(values))
    if arithmetic <= 0:
        return None, False
    geometric = float(np.exp(np.mean(np.log(values))))
    flatness = geometric / arithmetic
    if not np.isfinite(flatness) or flatness < 0 or flatness > 1.0:
        return None, False
    return float(flatness), True


def _duration_weighted_score(
    segments: tuple[SCGPreprocessedSegment, ...]
    | list[SCGPreprocessedSegment],
    quality_by_index: Mapping[int, SCGSegmentQuality],
) -> float:
    numerator = 0.0
    denominator = 0.0
    for segment in segments:
        weight = max(float(segment.duration_s), 0.0)
        if weight <= 0:
            continue
        quality = quality_by_index[segment.segment_index]
        numerator += weight * float(quality.quality_score)
        denominator += weight
    if denominator <= 0:
        return 0.0
    return float(min(max(numerator / denominator, 0.0), 1.0))


def _category_for_score(score: float, config: SCGConfig) -> QualityCategory:
    if score >= float(config.quality.good_min_score):
        return QualityCategory.GOOD
    if score >= float(config.quality.fair_min_score):
        return QualityCategory.FAIR
    if score >= float(config.quality.min_quality_score):
        return QualityCategory.POOR
    return QualityCategory.UNUSABLE


def _number_or_default(value: object, default: float) -> float:
    if _is_finite_number(value):
        return float(value)
    return float(default)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(float(value)))
    )
