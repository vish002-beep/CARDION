"""Timestamp-aware PPG preprocessing and optical artifact handling.

Scope
-----
This stage turns a validated :class:`PPGInput` into zero or more filtered,
independent, gap-free optical-signal segments and explicit skip diagnostics. It
does:

* segment at recorded timestamp gaps, irregular-interval boundaries, explicit
  missing slots, and explicit sensor interruptions;
* reject clearly unusable flatline or rail-clipped candidate segments;
* split out gross optical artifact regions using a PPG-specific causal rolling
  first-difference proxy rather than filtering through them;
* anchor each retained run by subtracting its first recorded sample, then
  band-pass filter it independently: causal filtering in ``causal_live`` mode
  and zero-phase filtering in ``offline_zero_phase`` mode (with any short-signal
  fallback reported per segment);
* emit diagnostics for every rejection and timing/artifact measurement.

It does not:

* interpolate, fill, or resample missing/gap/interruption samples;
* process across a gap or interruption;
* invert polarity, normalize amplitudes, compute a quality score/category,
  candidate pulse peaks, or heart rate (later tasks);
* reuse SCG filter bands, accelerometer motion assumptions, or PCA peak rules;
* claim that any retained segment contains a valid cardiac optical pulse signal.

All thresholds are exploratory PPG heuristics from
:mod:`cardion_research.ppg.config` and are not validated criteria.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..dsp.filters import FilterDesignError, apply_sos, design_bandpass_sos
from ..engine_contracts import ProcessingMode, UnavailableReason
from .config import PPGConfig
from .inputs import PPGInput
from .sampling_rate import (
    PPG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE,
    estimate_ppg_sampling_rate,
)

SKIPPED_TOO_SHORT = "too_short"
SKIPPED_TOO_SHORT_AFTER_ARTIFACT = "too_short_after_artifact_rejection"
SKIPPED_FLATLINE = "flatline"
SKIPPED_SATURATION = "saturation"
SKIPPED_ARTIFACT = "artifact"


@dataclass(frozen=True)
class PPGPreprocessedSegment:
    """One retained, contiguous, gap-free filtered PPG segment.

    ``start_sample`` / ``stop_sample`` are half-open indices into the original
    :class:`PPGInput` arrays. ``timestamps_s`` are the original recorded
    timestamps for those indices (never synthesized). ``signal`` is the single
    filtered optical-signal channel after per-run first-sample anchoring; its
    polarity is not yet standardized here. All arrays are read-only.
    """

    segment_index: int
    start_sample: int
    stop_sample: int
    timestamps_s: np.ndarray
    signal: np.ndarray
    duration_s: float
    filter_mode: str
    measurements: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.segment_index, bool)
            or not isinstance(self.segment_index, int)
            or self.segment_index < 0
        ):
            raise ValueError("segment_index must be a non-negative integer")
        if (
            isinstance(self.start_sample, bool)
            or not isinstance(self.start_sample, int)
            or self.start_sample < 0
        ):
            raise ValueError("start_sample must be a non-negative integer")
        if (
            isinstance(self.stop_sample, bool)
            or not isinstance(self.stop_sample, int)
            or self.stop_sample <= self.start_sample
        ):
            raise ValueError("stop_sample must be an integer greater than start_sample")
        arrays: dict[str, np.ndarray] = {}
        for name in ("timestamps_s", "signal"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 1 or not np.issubdtype(value.dtype, np.number):
                raise ValueError(f"{name} must be a one-dimensional numeric array")
            if np.iscomplexobj(value):
                raise ValueError(f"{name} must contain real values")
            array = np.array(value, dtype=np.float64, copy=True, order="C")
            if name == "timestamps_s":
                if not np.all(np.isfinite(array)):
                    raise ValueError("timestamps_s must be finite")
                if array.size >= 2 and not np.all(np.diff(array) > 0):
                    raise ValueError("timestamps_s must be strictly increasing")
            elif not np.all(np.isfinite(array)):
                raise ValueError("signal must be finite")
            array.setflags(write=False)
            arrays[name] = array
        expected = arrays["timestamps_s"].size
        if expected == 0:
            raise ValueError("a preprocessed segment must contain at least one sample")
        if arrays["signal"].size != expected:
            raise ValueError("signal and timestamps_s must have the same length")
        for name, array in arrays.items():
            object.__setattr__(self, name, array)
        if not _is_finite_number(self.duration_s) or self.duration_s <= 0:
            raise ValueError("duration_s must be finite and positive")
        if not isinstance(self.filter_mode, str) or not self.filter_mode.strip():
            raise ValueError("filter_mode must be a non-empty string")
        if not isinstance(self.measurements, Mapping) or any(
            not isinstance(key, str) for key in self.measurements
        ):
            raise ValueError("measurements must be a mapping with string keys")
        object.__setattr__(
            self, "measurements", MappingProxyType(dict(self.measurements))
        )


@dataclass(frozen=True)
class PPGSkippedSegment:
    """A candidate or residual span that was not retained for filtering."""

    start_sample: int
    stop_sample: int
    reason: str
    duration_s: float
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_sample, bool)
            or not isinstance(self.start_sample, int)
            or self.start_sample < 0
        ):
            raise ValueError("start_sample must be a non-negative integer")
        if (
            isinstance(self.stop_sample, bool)
            or not isinstance(self.stop_sample, int)
            or self.stop_sample < self.start_sample
        ):
            raise ValueError("stop_sample must be an integer >= start_sample")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        if not _is_finite_number(self.duration_s) or self.duration_s < 0:
            raise ValueError("duration_s must be finite and non-negative")
        if not isinstance(self.diagnostics, Mapping) or any(
            not isinstance(key, str) for key in self.diagnostics
        ):
            raise ValueError("diagnostics must be a mapping with string keys")
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )


@dataclass(frozen=True)
class PPGPreprocessResult:
    """Result of one PPG preprocessing/artifact-handling pass.

    Invariants
    ----------
    * ``failure_reason`` is ``None`` exactly when at least one retained segment
      exists.
    * When no retained segment exists, ``failure_reason`` and a non-empty
      ``failure_detail`` explain the explicit unavailability.
    """

    processing_mode: ProcessingMode
    config_digest: str
    segments: tuple[PPGPreprocessedSegment, ...]
    skipped_segments: tuple[PPGSkippedSegment, ...]
    diagnostics: Mapping[str, Any]
    failure_reason: UnavailableReason | None = None
    failure_detail: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.processing_mode, ProcessingMode):
            raise ValueError("processing_mode must be a ProcessingMode value")
        if not isinstance(self.config_digest, str) or not self.config_digest.strip():
            raise ValueError("config_digest must be a non-empty string")
        segments = tuple(self.segments)
        skipped = tuple(self.skipped_segments)
        if any(not isinstance(item, PPGPreprocessedSegment) for item in segments):
            raise ValueError("segments must contain PPGPreprocessedSegment values")
        if any(not isinstance(item, PPGSkippedSegment) for item in skipped):
            raise ValueError("skipped_segments must contain PPGSkippedSegment values")
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "skipped_segments", skipped)
        if not isinstance(self.diagnostics, Mapping) or any(
            not isinstance(key, str) for key in self.diagnostics
        ):
            raise ValueError("diagnostics must be a mapping with string keys")
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )
        if self.failure_reason is not None and not isinstance(
            self.failure_reason, UnavailableReason
        ):
            raise ValueError("failure_reason must be an UnavailableReason or None")
        if segments:
            if self.failure_reason is not None:
                raise ValueError("failure_reason must be None when segments exist")
            if self.failure_detail is not None:
                raise ValueError("failure_detail must be None when segments exist")
        else:
            if self.failure_reason is None:
                raise ValueError("failure_reason is required when no segments exist")
            if not isinstance(self.failure_detail, str) or not self.failure_detail.strip():
                raise ValueError(
                    "failure_detail must be a non-empty string when no segments exist"
                )


def preprocess_ppg(data: PPGInput, config: PPGConfig) -> PPGPreprocessResult:
    """Run timestamp-aware preprocessing and optical artifact handling for PPG.

    The function is deterministic and side-effect free: it does not mutate the
    input arrays, does not create files, and does not fill or interpolate any
    missing/gap/interruption span.
    """
    if not isinstance(data, PPGInput):
        raise TypeError("data must be a PPGInput instance")
    if not isinstance(config, PPGConfig):
        raise TypeError("config must be a PPGConfig instance")

    digest = config.digest()
    mode = config.processing_mode
    n = data.n_samples
    nominal_fs = float(data.metadata.nominal_sampling_rate_hz)

    timestamps = data.timestamps_s
    missing_mask = np.asarray(data.missing_mask, dtype=np.bool_)
    interrupted_mask = np.zeros(n, dtype=np.bool_)
    for interruption in data.interruptions:
        interrupted_mask |= (timestamps >= interruption.start_time_s) & (
            timestamps <= interruption.stop_time_s
        )
    valid_mask = ~(missing_mask | interrupted_mask)
    n_missing = int(np.count_nonzero(missing_mask))
    n_interrupted = int(np.count_nonzero(interrupted_mask))
    n_valid = int(np.count_nonzero(valid_mask))

    rate_estimate = estimate_ppg_sampling_rate(
        timestamps,
        missing_mask,
        data.interruptions,
        gap_rel_factor=float(config.timing.gap_rel_factor),
        gap_abs_floor_s=float(config.timing.gap_abs_floor_s),
        max_interval_deviation_ratio=float(
            config.timing.max_interval_deviation_ratio
        ),
    )
    effective_fs = rate_estimate.effective_sampling_rate_hz
    effective_dt = rate_estimate.effective_sampling_interval_s

    if n >= 2 and effective_dt is not None:
        dt = np.diff(timestamps)
        gap_threshold = max(
            float(config.timing.gap_rel_factor) * effective_dt,
            float(config.timing.gap_abs_floor_s),
        )
        gap_boundary = dt > gap_threshold
        irregular_boundary = (~gap_boundary) & (
            np.abs(dt - effective_dt)
            > float(config.timing.max_interval_deviation_ratio) * effective_dt
        )
        valid_adjacent = valid_mask[1:] & valid_mask[:-1]
        interruption_boundary = np.zeros(n - 1, dtype=np.bool_)
        for interruption in data.interruptions:
            interruption_boundary |= (
                (interruption.start_time_s < timestamps[1:])
                & (interruption.stop_time_s > timestamps[:-1])
                & valid_adjacent
            )
    else:
        gap_threshold = None
        gap_boundary = np.zeros(max(n - 1, 0), dtype=np.bool_)
        irregular_boundary = np.zeros(max(n - 1, 0), dtype=np.bool_)
        interruption_boundary = np.zeros(max(n - 1, 0), dtype=np.bool_)

    missing_runs = _true_runs(missing_mask)
    max_missing_run_samples = max(
        (stop - start for start, stop in missing_runs), default=0
    )
    max_missing_run_span_s = max(
        (
            float(timestamps[stop - 1] - timestamps[start])
            for start, stop in missing_runs
        ),
        default=0.0,
    )
    missing_fraction = float(n_missing / n) if n else 0.0
    diagnostics: dict[str, Any] = {
        "config_digest": digest,
        "processing_mode": mode.value,
        "nominal_sampling_rate_hz": nominal_fs,
        "effective_sampling_rate_hz": effective_fs,
        "effective_sampling_interval_s": effective_dt,
        "sampling_rate_validation_status": rate_estimate.status,
        "sampling_rate_stability_status": rate_estimate.stability_status,
        "sampling_rate_validation_reason": rate_estimate.validation_reason,
        "sampling_rate_estimator": rate_estimate.to_dict(),
        "metadata_effective_sampling_rate_hz": (
            float(data.metadata.effective_sampling_rate_hz)
            if data.metadata.effective_sampling_rate_hz is not None
            else None
        ),
        "signal_units": data.metadata.signal_units,
        "channel": data.metadata.channel,
        "n_input_samples": int(n),
        "n_valid_input_samples": int(n_valid),
        "n_missing_samples": int(n_missing),
        "missing_fraction": missing_fraction,
        "max_missing_run_samples": int(max_missing_run_samples),
        "max_missing_run_span_s": float(max_missing_run_span_s),
        "missing_fraction_exceeded": bool(
            missing_fraction > float(config.missing_data.max_missing_fraction)
        ),
        "contiguous_missing_span_exceeded": bool(
            max_missing_run_span_s
            > float(config.missing_data.max_contiguous_missing_s)
        ),
        "n_interruption_samples": int(n_interrupted),
        "interruption_fraction": float(n_interrupted / n) if n else 0.0,
        "n_gap_boundaries": int(np.count_nonzero(gap_boundary)),
        "n_irregular_interval_boundaries": int(np.count_nonzero(irregular_boundary)),
        "n_interruption_boundaries": int(np.count_nonzero(interruption_boundary)),
        "gap_threshold_s": (
            float(gap_threshold) if gap_threshold is not None else None
        ),
        "n_artifact_rejected_samples": 0,
        "artifact_rejected_fraction": 0.0,
        "n_base_segments": 0,
        "n_processed_segments": 0,
        "n_skipped_segments": 0,
        "skipped_reason_counts": {},
        "n_processed_samples": 0,
        "processed_duration_sum_s": 0.0,
    }

    if n == 0:
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.INSUFFICIENT_DATA,
            "input contains no samples",
        )
    if n_missing == n:
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.MISSING_SAMPLES,
            "all input samples are marked missing",
        )
    if n_interrupted > 0 and n_valid == 0:
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.GAP_OR_INTERRUPTION,
            "all non-missing samples fall within explicit interruption intervals",
        )
    min_duration_s = float(config.timing.min_segment_duration_s)
    if n == 1:
        skipped_single = (
            PPGSkippedSegment(
                start_sample=0,
                stop_sample=1,
                reason=SKIPPED_TOO_SHORT,
                duration_s=0.0,
                diagnostics={"required_duration_s": min_duration_s},
            ),
        )
        diagnostics["n_base_segments"] = 1
        diagnostics["n_skipped_segments"] = 1
        diagnostics["skipped_reason_counts"] = {SKIPPED_TOO_SHORT: 1}
        return _result(
            mode,
            digest,
            (),
            skipped_single,
            diagnostics,
            UnavailableReason.INSUFFICIENT_DATA,
            f"no contiguous valid segment reaches min_segment_duration_s={min_duration_s}",
        )

    if rate_estimate.status == "invalid_timestamps":
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.INVALID_INPUT,
            f"sampling_rate: {rate_estimate.validation_reason}",
        )
    if (
        rate_estimate.status == "insufficient_evidence"
        or effective_fs is None
        or effective_dt is None
    ):
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.INSUFFICIENT_DATA,
            "sampling_rate: insufficient timestamp interval evidence "
            f"({rate_estimate.validation_reason})",
        )
    provided_effective = data.metadata.effective_sampling_rate_hz
    if provided_effective is not None:
        relative_error = abs(float(provided_effective) - effective_fs) / effective_fs
        if relative_error > PPG_EFFECTIVE_RATE_METADATA_RELATIVE_TOLERANCE:
            return _result(
                mode,
                digest,
                (),
                (),
                diagnostics,
                UnavailableReason.INVALID_INPUT,
                "effective_sampling_rate_mismatch: "
                f"metadata={float(provided_effective):.6f} "
                f"estimated={effective_fs:.6f}",
            )
    if rate_estimate.stability_status == "rate_change":
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.IRREGULAR_SAMPLING,
            "sampling_rate: significant sampling-rate change detected "
            f"(rate_change_ratio={rate_estimate.rate_change_ratio})",
        )

    try:
        sos = design_bandpass_sos(
            effective_fs,
            float(config.filters.band_low_hz),
            float(config.filters.band_high_hz),
            int(config.filters.order),
        )
    except FilterDesignError as exc:
        return _result(
            mode,
            digest,
            (),
            (),
            diagnostics,
            UnavailableReason.UNSUPPORTED_CONFIGURATION,
            f"filter_design: {exc}",
        )

    base_segments = _base_segments(
        valid_mask, gap_boundary, irregular_boundary, interruption_boundary
    )
    diagnostics["n_base_segments"] = len(base_segments)

    if not base_segments:
        if n_missing == n:
            reason = UnavailableReason.MISSING_SAMPLES
            detail = "all input samples are marked missing"
        elif n_interrupted > 0 and n_valid == 0:
            reason = UnavailableReason.GAP_OR_INTERRUPTION
            detail = "all non-missing samples fall within explicit interruption intervals"
        else:
            reason = UnavailableReason.MISSING_SAMPLES
            detail = "no valid samples remain after excluding missing and interrupted samples"
        return _result(mode, digest, (), (), diagnostics, reason, detail)

    min_duration_s = float(config.timing.min_segment_duration_s)
    zero_phase = mode is ProcessingMode.OFFLINE_ZERO_PHASE
    segments: list[PPGPreprocessedSegment] = []
    skipped: list[PPGSkippedSegment] = []
    base_candidates_long = 0
    n_artifact_rejected = 0

    for base_start, base_stop in base_segments:
        base_duration = _duration(timestamps, base_start, base_stop)
        if base_duration < min_duration_s:
            skipped.append(
                PPGSkippedSegment(
                    start_sample=base_start,
                    stop_sample=base_stop,
                    reason=SKIPPED_TOO_SHORT,
                    duration_s=base_duration,
                    diagnostics={"required_duration_s": min_duration_s},
                )
            )
            continue
        base_candidates_long += 1
        raw_base = data.signal[base_start:base_stop]
        raw_std = float(np.std(raw_base))
        if raw_std < float(config.quality.flatline_std):
            skipped.append(
                PPGSkippedSegment(
                    start_sample=base_start,
                    stop_sample=base_stop,
                    reason=SKIPPED_FLATLINE,
                    duration_s=base_duration,
                    diagnostics={
                        "signal_std": raw_std,
                        "flatline_threshold": float(config.quality.flatline_std),
                    },
                )
            )
            continue

        clipped_fraction, clipped_count, max_clipped_run = _rail_clipping(
            raw_base, int(config.quality.min_clipped_run_samples)
        )
        if (
            clipped_count > 0
            and clipped_fraction > float(config.quality.max_clipped_fraction)
        ):
            skipped.append(
                PPGSkippedSegment(
                    start_sample=base_start,
                    stop_sample=base_stop,
                    reason=SKIPPED_SATURATION,
                    duration_s=base_duration,
                    diagnostics={
                        "clipped_fraction": float(clipped_fraction),
                        "clipped_count": int(clipped_count),
                        "max_clipped_run_samples": int(max_clipped_run),
                        "max_clipped_fraction": float(
                            config.quality.max_clipped_fraction
                        ),
                        "min_clipped_run_samples": int(
                            config.quality.min_clipped_run_samples
                        ),
                    },
                )
            )
            continue

        n_base = base_stop - base_start
        window_s_used = min(
            float(config.artifact.window_s), (n_base - 1) / effective_fs
        )
        profile_rms, artifact_threshold, _ = _artifact_profile(
            raw_base,
            effective_fs,
            window_s=window_s_used,
            factor=float(config.artifact.factor),
        )
        artifact_mask = profile_rms > artifact_threshold
        n_artifact = int(np.count_nonzero(artifact_mask))
        n_artifact_rejected += n_artifact
        if n_artifact == 0:
            runs = ((base_start, base_stop),)
        else:
            runs = tuple(
                (base_start + local_start, base_start + local_stop)
                for local_start, local_stop in _true_runs(~artifact_mask)
            )
            if not runs:
                skipped.append(
                    PPGSkippedSegment(
                        start_sample=base_start,
                        stop_sample=base_stop,
                        reason=SKIPPED_ARTIFACT,
                        duration_s=base_duration,
                        diagnostics={
                            "artifact_fraction_in_base": 1.0,
                            "artifact_threshold": float(artifact_threshold),
                            "artifact_window_s_used": float(window_s_used),
                            "artifact_factor": float(config.artifact.factor),
                        },
                    )
                )
                continue

        for run_start, run_stop in runs:
            run_duration = _duration(timestamps, run_start, run_stop)
            if run_duration < min_duration_s:
                skipped.append(
                    PPGSkippedSegment(
                        start_sample=run_start,
                        stop_sample=run_stop,
                        reason=(
                            SKIPPED_TOO_SHORT_AFTER_ARTIFACT
                            if n_artifact > 0
                            else SKIPPED_TOO_SHORT
                        ),
                        duration_s=run_duration,
                        diagnostics={
                            "required_duration_s": min_duration_s,
                            "base_segment_start": int(base_start),
                            "base_segment_stop": int(base_stop),
                            "artifact_samples_rejected_in_base": int(n_artifact),
                        },
                    )
                )
                continue

            raw_signal = data.signal[run_start:run_stop]
            # Optical intensity carries a large DC/baseline level. Subtracting the
            # first recorded sample of this independent run removes that offset
            # causally before band-passing; no sample is synthesized and no
            # cross-segment state is used.
            anchored = raw_signal - raw_signal[0]
            filtered_signal, used_mode = apply_sos(
                anchored, sos, zero_phase=zero_phase
            )
            run_dt = np.diff(timestamps[run_start:run_stop])
            run_median_hz = (
                float(1.0 / np.median(run_dt)) if run_dt.size else float("nan")
            )
            run_max_deviation = (
                float(np.max(np.abs(run_dt - effective_dt)) / effective_dt)
                if run_dt.size
                else 0.0
            )
            measurements = {
                "n_samples": int(run_stop - run_start),
                "effective_sampling_rate_hz": float(effective_fs),
                "median_sampling_rate_hz": run_median_hz,
                "max_interval_deviation_ratio": run_max_deviation,
                "raw_std": raw_std,
                "flatline_threshold": float(config.quality.flatline_std),
                "clipped_fraction": float(clipped_fraction),
                "clipped_count": int(clipped_count),
                "max_clipped_run_samples": int(max_clipped_run),
                "artifact_fraction_in_base": float(n_artifact / n_base),
                "artifact_threshold": float(artifact_threshold),
                "artifact_window_s_used": float(window_s_used),
                "artifact_factor": float(config.artifact.factor),
                "filter_mode": used_mode,
                "baseline_anchor": "first_sample_of_run",
            }
            segments.append(
                PPGPreprocessedSegment(
                    segment_index=len(segments),
                    start_sample=int(run_start),
                    stop_sample=int(run_stop),
                    timestamps_s=timestamps[run_start:run_stop],
                    signal=filtered_signal,
                    duration_s=float(run_duration),
                    filter_mode=used_mode,
                    measurements=measurements,
                )
            )

    n_artifact_rejected = min(n_artifact_rejected, n_valid) if n_valid else 0
    diagnostics["n_artifact_rejected_samples"] = int(n_artifact_rejected)
    diagnostics["artifact_rejected_fraction"] = (
        float(n_artifact_rejected / n_valid) if n_valid > 0 else 0.0
    )
    diagnostics["n_processed_segments"] = len(segments)
    diagnostics["n_skipped_segments"] = len(skipped)
    diagnostics["n_processed_samples"] = int(
        sum(seg.stop_sample - seg.start_sample for seg in segments)
    )
    diagnostics["processed_duration_sum_s"] = float(
        sum(segment.duration_s for segment in segments)
    )
    diagnostics["skipped_reason_counts"] = dict(
        sorted(Counter(item.reason for item in skipped).items())
    )

    if segments:
        return _result(mode, digest, tuple(segments), tuple(skipped), diagnostics, None, None)

    reason, detail = _classify_no_segment_failure(
        skipped=skipped,
        base_candidates_long=base_candidates_long,
        n_interrupted_samples=n_interrupted,
        n_irregular_boundaries=int(np.count_nonzero(irregular_boundary)),
        n_gap_boundaries=int(np.count_nonzero(gap_boundary)),
        n_interruption_boundaries=int(np.count_nonzero(interruption_boundary)),
        min_duration_s=min_duration_s,
    )
    return _result(mode, digest, (), tuple(skipped), diagnostics, reason, detail)


def _base_segments(
    valid_mask: np.ndarray,
    gap_boundary: np.ndarray,
    irregular_boundary: np.ndarray,
    interruption_boundary: np.ndarray,
) -> list[tuple[int, int]]:
    n = int(valid_mask.size)
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index in range(n):
        if not bool(valid_mask[index]):
            if start is not None:
                segments.append((start, index))
                start = None
            continue
        if start is None:
            start = index
            continue
        boundary_index = index - 1
        if (
            bool(gap_boundary[boundary_index])
            or bool(irregular_boundary[boundary_index])
            or bool(interruption_boundary[boundary_index])
        ):
            segments.append((start, index))
            start = index
    if start is not None:
        segments.append((start, n))
    return segments


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=np.bool_)
    if mask.size == 0:
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _duration(timestamps: np.ndarray, start: int, stop: int) -> float:
    if stop - start < 2:
        return 0.0
    return float(timestamps[stop - 1] - timestamps[start])


def _rail_clipping(
    values: np.ndarray, min_run_samples: int
) -> tuple[float, int, int]:
    """Count samples in runs sitting at the segment's extreme rails.

    Only runs of identical samples at the observed minimum or maximum of length
    at least ``min_run_samples`` are treated as rail clipping. This avoids
    classifying ordinary rounded systolic peaks as saturated while still
    detecting flat optical ADC rails.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return 0.0, 0, 0
    low = float(np.min(values))
    high = float(np.max(values))
    if high <= low:
        return 0.0, 0, 0
    rail_mask = (values == low) | (values == high)
    runs = _true_runs(rail_mask)
    lengths = [
        stop - start for start, stop in runs if (stop - start) >= min_run_samples
    ]
    count = int(sum(lengths))
    max_run = int(max(lengths)) if lengths else 0
    return float(count / values.size), count, max_run


def _trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or values.size == 0:
        return values.copy()
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    indices = np.arange(values.size)
    starts = np.maximum(indices - window + 1, 0)
    return (cumulative[indices + 1] - cumulative[starts]) / (
        indices + 1 - starts
    )


def _artifact_profile(
    values: np.ndarray,
    fs_hz: float,
    *,
    window_s: float,
    factor: float,
) -> tuple[np.ndarray, float, float]:
    """Causal trailing rolling-RMS proxy of absolute first difference.

    The proxy reacts to abrupt high-amplitude optical changes relative to the
    segment's own median level. It is a coarse exploratory artifact heuristic, not
    a validated motion or perfusion classifier. Because the trailing mean uses
    only current and past samples, the mask is live-compatible.
    """
    values = np.asarray(values, dtype=np.float64)
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    if values.size == 0:
        return np.empty(0, dtype=np.float64), float("inf"), 0.0
    sorted_diff = np.abs(np.diff(values, prepend=values[0]))
    window = max(1, int(round(window_s * fs_hz)))
    window = min(window, values.size)
    rms = np.sqrt(np.maximum(_trailing_mean(sorted_diff**2, window), 0.0))
    baseline = float(np.median(rms))
    threshold = float(factor) * baseline if baseline > 0 else float("inf")
    fraction = (
        float(np.count_nonzero(rms > threshold) / rms.size) if rms.size else 0.0
    )
    return rms, float(threshold), fraction


def _classify_no_segment_failure(
    *,
    skipped: list[PPGSkippedSegment],
    base_candidates_long: int,
    n_interrupted_samples: int,
    n_irregular_boundaries: int,
    n_gap_boundaries: int,
    n_interruption_boundaries: int,
    min_duration_s: float,
) -> tuple[UnavailableReason, str]:
    reason_counts = Counter(item.reason for item in skipped)
    if base_candidates_long > 0 and reason_counts:
        reasons = set(reason_counts)
        if reasons == {SKIPPED_FLATLINE}:
            return (
                UnavailableReason.FLATLINE,
                "all eligible-duration candidate segments are flatline",
            )
        if reasons == {SKIPPED_SATURATION}:
            return (
                UnavailableReason.SATURATION,
                "all eligible-duration candidate segments exceed the clipping threshold",
            )
        if reasons <= {SKIPPED_ARTIFACT, SKIPPED_TOO_SHORT_AFTER_ARTIFACT}:
            return (
                UnavailableReason.MOTION_ARTIFACT,
                "no artifact-free segment meets the minimum duration after artifact rejection",
            )
    if n_irregular_boundaries > 0 and base_candidates_long == 0:
        return (
            UnavailableReason.IRREGULAR_SAMPLING,
            "irregular sampling boundaries prevent a candidate from reaching "
            f"min_segment_duration_s={min_duration_s}",
        )
    if (
        n_gap_boundaries > 0
        or n_interruption_boundaries > 0
        or n_interrupted_samples > 0
    ) and base_candidates_long == 0:
        return (
            UnavailableReason.GAP_OR_INTERRUPTION,
            "timestamp gaps or explicit interruptions prevent a candidate from "
            f"reaching min_segment_duration_s={min_duration_s}",
        )
    return (
        UnavailableReason.INSUFFICIENT_DATA,
        f"no contiguous valid segment reaches min_segment_duration_s={min_duration_s}",
    )


def _result(
    mode: ProcessingMode,
    digest: str,
    segments: tuple[PPGPreprocessedSegment, ...],
    skipped: tuple[PPGSkippedSegment, ...],
    diagnostics: Mapping[str, Any],
    failure_reason: UnavailableReason | None,
    failure_detail: str | None,
) -> PPGPreprocessResult:
    return PPGPreprocessResult(
        processing_mode=mode,
        config_digest=digest,
        segments=segments,
        skipped_segments=skipped,
        diagnostics=diagnostics,
        failure_reason=failure_reason,
        failure_detail=failure_detail,
    )


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(float(value)))
    )
