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
    "SensorInterruption",
    "assess_scg_quality",
    "estimate_scg",
    "load_scg_config",
    "preprocess_scg",
]
