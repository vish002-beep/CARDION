"""SCG (seismocardiography) engine package.

The SCG pipeline is independent from the PPG pipeline. It shares only the
modality-neutral result contract and generic numerical/timebase utilities.
All algorithmic outputs are experimental and non-medical.
"""

from .config import (
    SCGConfig,
    SCGConfigError,
    SCGDataConfig,
    SCGEstimationConfig,
    SCGFilterConfig,
    SCGMotionConfig,
    SCGQualityConfig,
    SCGTimingConfig,
    load_scg_config,
)
from .inputs import (
    SCG_ACCELERATION_UNITS,
    SCGInput,
    SCGInputError,
    SCGMetadata,
    SensorInterruption,
)
from .preprocessing import (
    SCGPreprocessResult,
    SCGPreprocessedSegment,
    SCGSkippedSegment,
    preprocess_scg,
)
from .sampling_rate import (
    EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE,
    MIN_RATE_EVIDENCE_INTERVALS,
    MIN_STABILITY_BLOCK_INTERVALS,
    RATE_CHANGE_RELATIVE_THRESHOLD,
    SamplingRateEstimate,
    estimate_scg_sampling_rate,
)
from .quality import (
    SCGSegmentQuality,
    SCGQualityResult,
    assess_scg_quality,
)
from .estimation import (
    SCGEstimationResult,
    estimate_scg,
)
from .engine import SCGEngine

__all__ = [
    "SCG_ACCELERATION_UNITS",
    "SCGConfig",
    "SCGConfigError",
    "SCGDataConfig",
    "SCGEngine",
    "SCGEstimationConfig",
    "SCGEstimationResult",
    "SCGFilterConfig",
    "SCGInput",
    "SCGInputError",
    "SCGMetadata",
    "SCGMotionConfig",
    "SCGPreprocessResult",
    "SCGPreprocessedSegment",
    "SCGQualityConfig",
    "SCGQualityResult",
    "SCGSegmentQuality",
    "SCGSkippedSegment",
    "SCGTimingConfig",
    "SamplingRateEstimate",
    "SensorInterruption",
    "assess_scg_quality",
    "estimate_scg",
    "estimate_scg_sampling_rate",
    "EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE",
    "MIN_RATE_EVIDENCE_INTERVALS",
    "MIN_STABILITY_BLOCK_INTERVALS",
    "RATE_CHANGE_RELATIVE_THRESHOLD",
    "load_scg_config",
    "preprocess_scg",
]
