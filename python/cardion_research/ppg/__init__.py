"""Experimental, non-medical PPG signal-processing engine.

This package is the separate photoplethysmography pipeline for Phase 2. It
shares the modality-neutral result contract but keeps its input contract,
configuration, preprocessing, quality, and estimation rules independent from
SCG. It does not estimate blood pressure or provide clinical measurements.
"""

from __future__ import annotations

from .config import (
    PPGConfig,
    PPGConfigError,
    PPGDataConfig,
    PPGEstimationConfig,
    PPGFilterConfig,
    PPGArtifactConfig,
    PPGQualityConfig,
    PPGTimingConfig,
    load_ppg_config,
)
from .engine import PPGEngine
from .estimation import PPGEstimationResult, estimate_ppg
from .inputs import (
    PPG_SIGNAL_UNITS,
    PPGInput,
    PPGInputError,
    PPGInterruption,
    PPGMetadata,
)
from .preprocessing import (
    PPGPreprocessResult,
    PPGPreprocessedSegment,
    PPGSkippedSegment,
    preprocess_ppg,
)
from .quality import (
    PPGQualityResult,
    PPGSegmentQuality,
    assess_ppg_quality,
)
from .sampling_rate import (
    PPG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE,
    PPG_MIN_RATE_EVIDENCE_INTERVALS,
    PPG_MIN_STABILITY_BLOCK_INTERVALS,
    PPG_RATE_CHANGE_RELATIVE_THRESHOLD,
    PPGSamplingRateEstimate,
    estimate_ppg_sampling_rate,
)

__all__ = [
    "PPG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE",
    "PPG_MIN_RATE_EVIDENCE_INTERVALS",
    "PPG_MIN_STABILITY_BLOCK_INTERVALS",
    "PPG_RATE_CHANGE_RELATIVE_THRESHOLD",
    "PPG_SIGNAL_UNITS",
    "PPGArtifactConfig",
    "PPGConfig",
    "PPGConfigError",
    "PPGDataConfig",
    "PPGEngine",
    "PPGEstimationConfig",
    "PPGEstimationResult",
    "PPGFilterConfig",
    "PPGInput",
    "PPGInputError",
    "PPGInterruption",
    "PPGMetadata",
    "PPGPreprocessResult",
    "PPGPreprocessedSegment",
    "PPGQualityConfig",
    "PPGQualityResult",
    "PPGSamplingRateEstimate",
    "PPGSegmentQuality",
    "PPGSkippedSegment",
    "PPGTimingConfig",
    "assess_ppg_quality",
    "estimate_ppg",
    "estimate_ppg_sampling_rate",
    "load_ppg_config",
    "preprocess_ppg",
]
