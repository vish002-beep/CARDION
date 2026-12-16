"""Quality flags: the interpretation layer over measurements.

Design rule: a flag never replaces a measurement. Every value that a flag is
computed from is stored in the manifest, so a threshold can be revised later
without reprocessing the corpus.

Every flag is an exploratory heuristic. MSCardio has no ground truth, so no
threshold here can be validated; each is justified in ``configs/qc.yaml`` and
reproduced in the Phase 3 report.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import QCConfig

SEVERITY_ORDER: dict[str, int] = {"info": 1, "minor": 2, "major": 3, "critical": 4}
SEVERITY_NAMES: tuple[str, ...] = ("none", "info", "minor", "major", "critical")


@dataclass(frozen=True)
class FlagSpec:
    name: str
    severity: str
    description: str
    forces_exclusion: bool = False


FLAGS: dict[str, FlagSpec] = {
    "MISSING_PRIMARY_FILE": FlagSpec(
        "MISSING_PRIMARY_FILE", "critical", "Recording folder has no primary signal CSV.", True
    ),
    "PARSE_ERROR": FlagSpec(
        "PARSE_ERROR", "critical", "Primary signal CSV could not be parsed.", True
    ),
    "SINGLE_SAMPLE": FlagSpec(
        "SINGLE_SAMPLE", "critical", "Fewer than two samples; no interval can be formed.", True
    ),
    "NON_MONOTONIC_TIME": FlagSpec(
        "NON_MONOTONIC_TIME", "critical", "Timestamps decrease at least once.", True
    ),
    "FLATLINE": FlagSpec(
        "FLATLINE", "critical", "All three axes have negligible variance.", True
    ),
    "TOO_SHORT_TO_ANALYZE": FlagSpec(
        "TOO_SHORT_TO_ANALYZE",
        "critical",
        "Recording is shorter than the minimum analyzable duration.",
        True,
    ),
    "DUPLICATE_TIMESTAMPS": FlagSpec(
        "DUPLICATE_TIMESTAMPS", "major", "At least two samples share a timestamp."
    ),
    "GAP_DETECTED": FlagSpec(
        "GAP_DETECTED", "major", "At least one inter-sample interval implies missing samples."
    ),
    "DUPLICATED_SAMPLES": FlagSpec(
        "DUPLICATED_SAMPLES",
        "major",
        "Consecutive identical samples; nominal sampling rate overstates content rate.",
    ),
    "CLIPPING_SUSPECTED": FlagSpec(
        "CLIPPING_SUSPECTED", "major", "Many samples sit exactly at an axis extreme."
    ),
    "SHORT_RECORDING": FlagSpec(
        "SHORT_RECORDING", "major", "Recording is shorter than the preferred duration."
    ),
    "RATE_UNSTABLE": FlagSpec(
        "RATE_UNSTABLE", "major", "Within-recording sampling rate varies beyond tolerance."
    ),
    "FLATLINE_RUN": FlagSpec(
        "FLATLINE_RUN", "major", "A long run of identical consecutive samples was found."
    ),
    "HIGH_JITTER": FlagSpec(
        "HIGH_JITTER", "minor", "Inter-sample interval variability is high."
    ),
    "RATE_MISMATCH_SLOPE": FlagSpec(
        "RATE_MISMATCH_SLOPE",
        "minor",
        "Median-interval and regression-slope rate estimates disagree, indicating drift.",
    ),
    "FLAT_PARTIAL": FlagSpec(
        "FLAT_PARTIAL", "minor", "At least one axis, but not all, carries negligible variance."
    ),
    "TRUNCATED_AT_CAP": FlagSpec(
        "TRUNCATED_AT_CAP", "info", "Sample count equals the recurring recording cap."
    ),
    "COARSE_QUANTISATION": FlagSpec(
        "COARSE_QUANTISATION", "info", "Smallest representable step is unusually large."
    ),
    "MISSING_RAW_FILE": FlagSpec(
        "MISSING_RAW_FILE", "minor", "Uncalibrated (gravity-retaining) signal file is absent."
    ),
    "MISSING_RECORDING_METADATA": FlagSpec(
        "MISSING_RECORDING_METADATA", "minor", "recording_metadata.json is absent."
    ),
    "MISSING_GENERAL_METADATA": FlagSpec(
        "MISSING_GENERAL_METADATA", "minor", "general_metadata.json is absent."
    ),
}

RATE_MISMATCH_TOLERANCE = 0.01


@dataclass(frozen=True)
class QCMeasurements:
    """Everything the flag layer is allowed to look at."""

    n_samples: int
    duration_s: float
    fs_median_hz: float
    fs_slope_hz: float
    fs_window_cv: float
    jitter_cv: float
    n_nonmonotonic: int
    n_duplicate_timestamps: int
    gap_count: int
    duplicate_sample_frac: float
    longest_flat_run: int
    flatline_axis_count: int
    clip_fraction: float
    clip_count: int
    quant_step_min: float
    has_uncal: bool
    has_recording_metadata: bool
    has_general_metadata: bool


def evaluate(measurements: QCMeasurements, qc: QCConfig) -> list[str]:
    """Return the flags implied by a set of measurements.

    Missing-file and parse-error flags are added by the caller before this
    function is called, because they cannot be derived from measurements.
    """
    flags: list[str] = []
    m = measurements

    if m.n_samples < 2:
        flags.append("SINGLE_SAMPLE")
    if m.n_nonmonotonic > 0:
        flags.append("NON_MONOTONIC_TIME")
    if m.n_duplicate_timestamps > 0:
        flags.append("DUPLICATE_TIMESTAMPS")
    if m.gap_count > 0:
        flags.append("GAP_DETECTED")
    if m.n_samples == qc.cap_sample_count:
        flags.append("TRUNCATED_AT_CAP")
    if m.duration_s < qc.short_duration_s:
        flags.append("SHORT_RECORDING")
    if m.duration_s < qc.min_analyzable_duration_s:
        flags.append("TOO_SHORT_TO_ANALYZE")
    if m.fs_window_cv > qc.rate_unstable_cv:
        flags.append("RATE_UNSTABLE")
    if m.fs_median_hz > 0 and m.fs_slope_hz == m.fs_slope_hz:  # NaN-safe
        relative = abs(m.fs_slope_hz - m.fs_median_hz) / m.fs_median_hz
        if relative > RATE_MISMATCH_TOLERANCE:
            flags.append("RATE_MISMATCH_SLOPE")
    if m.jitter_cv > qc.jitter_cv_flag:
        flags.append("HIGH_JITTER")
    if m.duplicate_sample_frac > qc.duplicate_sample_frac:
        flags.append("DUPLICATED_SAMPLES")
    if m.flatline_axis_count >= 3:
        flags.append("FLATLINE")
    elif m.flatline_axis_count > 0:
        flags.append("FLAT_PARTIAL")
    if m.n_samples > 0 and m.longest_flat_run > qc.flatline_run_frac * m.n_samples:
        flags.append("FLATLINE_RUN")
    if m.clip_count >= 3 and m.clip_fraction >= qc.clip_fraction:
        flags.append("CLIPPING_SUSPECTED")
    if m.quant_step_min > qc.coarse_quant_step:
        flags.append("COARSE_QUANTISATION")
    if not m.has_uncal:
        flags.append("MISSING_RAW_FILE")
    if not m.has_recording_metadata:
        flags.append("MISSING_RECORDING_METADATA")
    if not m.has_general_metadata:
        flags.append("MISSING_GENERAL_METADATA")

    return sorted(set(flags))


def severity_max(flags: list[str]) -> str:
    if not flags:
        return "none"
    ranks = [SEVERITY_ORDER.get(FLAGS[name].severity, 0) for name in flags if name in FLAGS]
    if not ranks:
        return "none"
    return SEVERITY_NAMES[max(ranks)]


def disposition(flags: list[str]) -> tuple[str, str | None]:
    """Map flags to a processing disposition and an exclusion reason.

    Never returns an exclusion without a reason, and never excludes silently.
    """
    blocking = [
        name
        for name in flags
        if name in FLAGS and FLAGS[name].forces_exclusion
    ]
    if blocking:
        reasons = "; ".join(f"{name}: {FLAGS[name].description}" for name in sorted(blocking))
        return "excluded", reasons
    if any(FLAGS[name].severity == "major" for name in flags if name in FLAGS):
        return "analyzed_with_flags", None
    return "analyzed", None


def describe(name: str) -> FlagSpec:
    if name not in FLAGS:
        raise KeyError(f"unknown flag {name!r}")
    return FLAGS[name]
