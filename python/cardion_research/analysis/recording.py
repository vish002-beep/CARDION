"""Single-recording processing pipeline.

A *variant* is a declarative name resolved here to a fixed chain of operations.
No variant is claimed to be better than another: there is no labelled reference
in this phase against which "better" could be defined.

Timestamp handling
------------------
Recordings are split at timestamp discontinuities into contiguous segments and
each segment is motion-selected, filtered and detected independently; no
filter, motion window or detector operation spans a gap. Peak times and
intervals are taken from recorded ``seconds_elapsed`` timestamps rather than
sample index divided by the median sampling rate. Intervals between peaks in
different segments are not formed. Missing/non-finite timestamps, non-monotonic
timestamps and duplicate timestamps are rejected explicitly with a recorded
skip reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import DSPConfig, QCConfig, RunSpec
from ..dsp.artifacts import reject_and_select
from ..dsp.detrend import detrend_linear
from ..dsp.filters import FilterDesignError, apply_sos, design_bandpass_sos
from ..dsp.peaks import PeakResult, detect
from ..dsp.spectral import SpectralError, spectral_summary
from ..dsp.wavelet import MissingDependency, wavelet_denoise
from ..io.csv_reader import SignalData
from ..qc.timestamps import split_segments

KNOWN_VARIANTS: tuple[str, ...] = (
    "V0_raw",
    "V1_detrend",
    "V2_bandpass",
    "V3_morph",
    "V4_altband",
    "V5_wavelet",
    "V6_motion",
    "V7_template",
)

_MIN_SEGMENT_SAMPLES = 8


class TimestampError(ValueError):
    """Raised when timestamps cannot support timestamp-aware processing."""

    def __init__(self, reason: str, message: str = "") -> None:
        self.reason = reason
        self.message = message
        super().__init__(f"{reason}: {message}" if message else reason)


@dataclass(frozen=True)
class TimestampSegments:
    """Validated relative time axis and contiguous gap-free segment bounds."""

    elapsed_s: np.ndarray
    segments: tuple[tuple[int, int], ...]
    n_gaps: int


@dataclass(frozen=True)
class RunOutcome:
    status: str  # ok | skipped | error
    skip_reason: str | None = None
    filter_mode: str | None = None
    n_samples_analyzed: int = 0
    analyzed_duration_s: float = 0.0
    peaks: PeakResult | None = None
    spectrum: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


def build_channel(signal_data: SignalData, channel: str) -> np.ndarray:
    """Extract one representation, with any necessary DC removal."""
    values = signal_data.channel(channel)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("recording has no samples")
    if channel == "mag":
        # Magnitude is strictly non-negative; without removing the mean the DC
        # term dominates every spectral measurement.
        return values - float(np.mean(values))
    return values


def _bandpass(x: np.ndarray, fs_hz: float, band: tuple[float, float], dsp: DSPConfig):
    sos = design_bandpass_sos(fs_hz, band[0], band[1], dsp.filter_order)
    return apply_sos(x, sos, zero_phase=dsp.zero_phase)


def timestamp_segments(
    signal_data: SignalData,
    fs_hz: float,
    qc: QCConfig,
) -> TimestampSegments:
    """Validate timestamps and split at inter-sample gaps.

    The relative time axis is ``seconds_elapsed - seconds_elapsed[0]``. Both
    timestamp columns must be present with matching length, finite (for the
    float column), strictly monotonic and free of duplicate timestamps.
    Intervals longer than ``max(qc.gap_rel_factor / fs_hz,
    qc.gap_abs_floor_s)`` are treated as discontinuities; the recording is
    split at those boundaries rather than interpolated across them.
    """
    n = signal_data.n
    if signal_data.seconds_elapsed.size != n or signal_data.time_ns.size != n:
        raise TimestampError("length_mismatch", "timestamp columns do not match signal length")
    if n < 2:
        raise TimestampError("too_few_timestamps", "need at least two timestamps")

    elapsed = np.asarray(signal_data.seconds_elapsed, dtype=np.float64)
    if not np.all(np.isfinite(elapsed)):
        raise TimestampError("non_finite", "seconds_elapsed contains non-finite values")
    dt = np.diff(elapsed)
    time_ns = np.asarray(signal_data.time_ns, dtype=np.int64)
    dt_ns = np.diff(time_ns)
    if np.any(dt < 0) or np.any(dt_ns < 0):
        raise TimestampError("non_monotonic", "timestamps decrease")
    if np.any(dt == 0) or np.any(dt_ns == 0):
        raise TimestampError("duplicate_timestamps", "two samples share a timestamp")

    median_dt = 1.0 / float(fs_hz)
    threshold = max(float(qc.gap_rel_factor) * median_dt, float(qc.gap_abs_floor_s))
    gap_indices = np.flatnonzero(dt > threshold)
    raw_segments = split_segments(n, gap_indices)
    relative = elapsed - float(elapsed[0])
    return TimestampSegments(
        elapsed_s=relative,
        segments=tuple((int(start), int(stop)) for start, stop in raw_segments),
        n_gaps=int(gap_indices.size),
    )


def _preprocess_variant(
    x: np.ndarray,
    fs_hz: float,
    variant: str,
    dsp: DSPConfig,
) -> tuple[np.ndarray, str | None, dict]:
    """Apply one variant's preprocessing chain to a single contiguous segment."""
    notes: dict = {}
    if variant == "V0_raw":
        return x.copy(), None, notes
    if variant == "V1_detrend":
        return detrend_linear(x), None, notes
    if variant == "V2_bandpass":
        y, mode = _bandpass(x, fs_hz, dsp.band_wide, dsp)
        return y, mode, notes
    if variant == "V3_morph":
        y, mode = _bandpass(x, fs_hz, dsp.band_morph, dsp)
        return y, mode, notes
    if variant == "V4_altband":
        y, mode = _bandpass(x, fs_hz, dsp.band_high, dsp)
        return y, mode, notes
    if variant == "V5_wavelet":
        y, mode = _bandpass(x, fs_hz, dsp.band_wide, dsp)
        wavelet_result = wavelet_denoise(
            y,
            wavelet=dsp.wavelet,
            level=dsp.wavelet_level,
            mode=dsp.wavelet_mode,
            threshold=dsp.wavelet_threshold,
        )
        notes["wavelet_level_used"] = wavelet_result.level_used
        notes["wavelet_applied"] = wavelet_result.applied
        return wavelet_result.signal, mode, notes
    if variant == "V6_motion":
        # Motion-free bounds were chosen within one gap-free segment before
        # this function is called, and filtering happens only on that selected
        # contiguous part.
        y, mode = _bandpass(x, fs_hz, dsp.band_wide, dsp)
        return y, mode, notes
    if variant == "V7_template":
        y, mode = _bandpass(x, fs_hz, dsp.band_wide, dsp)
        return y, mode, notes
    raise ValueError(f"unknown_variant:{variant}")


def _merge_segment_peaks(
    parts: list[tuple[int, PeakResult]],
    analyzed_duration_s: float,
) -> PeakResult:
    """Combine per-segment detections without forming cross-gap intervals."""
    if not parts:
        return PeakResult(
            indices=np.empty(0, dtype=np.int64),
            times_s=np.empty(0, dtype=np.float64),
            intervals_s=np.empty(0, dtype=np.float64),
            interval_cv=0.0,
            detector="none",
            threshold=0.0,
            analyzed_duration_s=float(analyzed_duration_s),
        )

    indices_parts: list[np.ndarray] = []
    times_parts: list[np.ndarray] = []
    interval_parts: list[np.ndarray] = []
    for start, result in parts:
        if result.indices.size:
            indices_parts.append(start + np.asarray(result.indices, dtype=np.int64))
            times_parts.append(np.asarray(result.times_s, dtype=np.float64))
        if result.intervals_s.size:
            interval_parts.append(np.asarray(result.intervals_s, dtype=np.float64))

    indices = (
        np.concatenate(indices_parts) if indices_parts else np.empty(0, dtype=np.int64)
    )
    times = np.concatenate(times_parts) if times_parts else np.empty(0, dtype=np.float64)
    intervals = (
        np.concatenate(interval_parts) if interval_parts else np.empty(0, dtype=np.float64)
    )
    if intervals.size >= 2 and float(np.mean(intervals)) > 0:
        cv = float(np.std(intervals) / np.mean(intervals))
    else:
        cv = 0.0
    chosen = next((result for _, result in parts if result.n > 0), parts[0][1])
    return PeakResult(
        indices=indices,
        times_s=times,
        intervals_s=intervals,
        interval_cv=cv,
        detector=chosen.detector,
        threshold=float(chosen.threshold),
        analyzed_duration_s=float(analyzed_duration_s),
    )


def _merge_spectra(items: list[tuple[float, dict]]) -> dict:
    """Time-weighted descriptive spectrum over multiple independent segments."""
    if not items:
        return {}
    if len(items) == 1:
        return dict(items[0][1])

    weights = np.array([max(float(weight), 0.0) for weight, _ in items], dtype=np.float64)
    if float(weights.sum()) <= 0:
        weights = np.ones(len(items), dtype=np.float64)
    dicts = [summary for _, summary in items]

    def weighted_mean(key: str) -> float:
        numerator = 0.0
        denominator = 0.0
        for weight, summary in zip(weights, dicts):
            value = summary.get(key)
            if isinstance(value, (int, float, np.floating)) and np.isfinite(value):
                numerator += float(weight) * float(value)
                denominator += float(weight)
        return float(numerator / denominator) if denominator > 0 else float("nan")

    def reference_weighted_ratio(key: str) -> float:
        numerator = 0.0
        denominator = 0.0
        for weight, summary in zip(weights, dicts):
            ratio = summary.get(key)
            reference = summary.get("reference_power")
            if (
                isinstance(ratio, (int, float, np.floating))
                and np.isfinite(ratio)
                and isinstance(reference, (int, float, np.floating))
                and np.isfinite(reference)
                and float(reference) > 0
                and float(weight) > 0
            ):
                numerator += float(weight) * float(reference) * float(ratio)
                denominator += float(weight) * float(reference)
        return float(numerator / denominator) if denominator > 0 else float("nan")

    frequencies = [
        int(summary["n_frequencies"])
        for summary in dicts
        if isinstance(summary.get("n_frequencies"), (int, float, np.integer)) and np.isfinite(summary["n_frequencies"])
    ]
    return {
        "total_power": weighted_mean("total_power"),
        "reference_power": weighted_mean("reference_power"),
        "cardiac_power": weighted_mean("cardiac_power"),
        "cardiac_band_ratio": reference_weighted_ratio("cardiac_band_ratio"),
        "respiratory_band_ratio": reference_weighted_ratio("respiratory_band_ratio"),
        "high_band_ratio": reference_weighted_ratio("high_band_ratio"),
        "dominant_frequency_hz": weighted_mean("dominant_frequency_hz"),
        "cardiac_dominant_frequency_hz": weighted_mean("cardiac_dominant_frequency_hz"),
        "spectral_entropy": weighted_mean("spectral_entropy"),
        "n_frequencies": max(frequencies) if frequencies else int(len(dicts)),
    }


def run_single(
    signal_data: SignalData,
    fs_hz: float,
    spec: RunSpec,
    dsp: DSPConfig,
    qc: QCConfig | None = None,
) -> RunOutcome:
    """Apply one benchmark run to one recording, timestamp-aware and gap-safe."""
    if fs_hz <= 0 or not np.isfinite(fs_hz):
        return RunOutcome(status="skipped", skip_reason="invalid_sampling_rate")

    try:
        x_all = build_channel(signal_data, spec.channel)
    except ValueError as exc:
        return RunOutcome(status="skipped", skip_reason=str(exc))

    if x_all.size < 8:
        return RunOutcome(status="skipped", skip_reason="too_few_samples")
    if spec.variant not in KNOWN_VARIANTS:
        return RunOutcome(status="skipped", skip_reason=f"unknown_variant:{spec.variant}")

    qc = qc if qc is not None else QCConfig()
    try:
        timing = timestamp_segments(signal_data, fs_hz, qc)
    except TimestampError as exc:
        return RunOutcome(
            status="skipped",
            skip_reason=f"invalid_timestamps:{exc.reason}",
            notes={"timestamp_error": exc.message},
        )

    notes: dict = {}
    if spec.variant == "V6_motion":
        # Apply motion rejection independently to every gap-free timestamp
        # segment so a rolling motion window never spans a recording gap.
        stacked = signal_data.stacked()
        valid_segments_abs: list[tuple[int, int]] = []
        selected: tuple[int, int] | None = None
        total_samples = 0
        total_rejected = 0
        for seg_start, seg_stop in timing.segments:
            rejection = reject_and_select(
                stacked[seg_start:seg_stop],
                fs_hz,
                window_s=dsp.motion_window_s,
                factor=dsp.motion_factor,
                min_segment_s=dsp.motion_min_segment_s,
            )
            total_samples += int(rejection.mask.size)
            total_rejected += int(np.count_nonzero(rejection.mask))
            for valid_start, valid_stop in rejection.segments:
                absolute = (seg_start + int(valid_start), seg_start + int(valid_stop))
                valid_segments_abs.append(absolute)
                if selected is None or (absolute[1] - absolute[0]) > (selected[1] - selected[0]):
                    selected = absolute
        notes["rejected_fraction"] = (
            float(total_rejected / total_samples) if total_samples else 1.0
        )
        notes["n_valid_segments"] = len(valid_segments_abs)
        if selected is None:
            return RunOutcome(
                status="skipped",
                skip_reason="no_motion_free_segment",
                notes=notes,
            )
        selected_start, selected_stop = selected
        notes["segment_start_sample"] = int(selected_start)
        notes["segment_stop_sample"] = int(selected_stop)
        candidate_segments = [(int(selected_start), int(selected_stop))]
    else:
        candidate_segments = list(timing.segments)

    analysis_segments = [
        (start, stop)
        for start, stop in candidate_segments
        if (stop - start) >= _MIN_SEGMENT_SAMPLES
    ]
    notes["n_gap_segments"] = int(len(timing.segments))
    notes["n_analyzed_segments"] = int(len(analysis_segments))
    if not analysis_segments:
        return RunOutcome(
            status="skipped",
            skip_reason="too_few_samples_after_timestamp_segmentation",
            notes=notes,
        )

    peak_parts: list[tuple[int, PeakResult]] = []
    spectra_parts: list[tuple[float, dict]] = []
    filter_modes: list[str] = []
    n_samples_analyzed = 0
    analyzed_duration_s = 0.0

    try:
        for start, stop in analysis_segments:
            x_segment = x_all[start:stop]
            y, mode, segment_notes = _preprocess_variant(
                x_segment, fs_hz, spec.variant, dsp
            )
            if mode is not None:
                filter_modes.append(mode)
            for key, value in segment_notes.items():
                if key == "wavelet_level_used":
                    notes[key] = max(int(notes.get(key, 0)), int(value))
                elif key == "wavelet_applied":
                    notes[key] = bool(notes.get(key, False) or value)
                else:
                    notes[key] = value
            if y.size < 8:
                continue

            elapsed_segment = timing.elapsed_s[start:stop]
            segment_duration = float(elapsed_segment[-1] - elapsed_segment[0])
            try:
                segment_peaks = detect(
                    y,
                    fs_hz,
                    detector=spec.detector,
                    refractory_s=dsp.refractory_s,
                    k=spec.peak_k,
                    smoothing_s=dsp.smoothing_s,
                    half_window_s=dsp.template_half_window_s,
                    time_axis_s=elapsed_segment,
                )
            except ValueError as exc:
                return RunOutcome(
                    status="error",
                    skip_reason=f"peak_detection:{exc}",
                    notes=notes,
                )
            peak_parts.append((start, segment_peaks))
            n_samples_analyzed += int(y.size)
            analyzed_duration_s += segment_duration

            try:
                segment_spectrum = spectral_summary(y, fs_hz)
            except SpectralError:
                segment_spectrum = {}
            if segment_spectrum:
                spectra_parts.append((segment_duration, segment_spectrum))
    except FilterDesignError as exc:
        return RunOutcome(
            status="skipped", skip_reason=f"filter_design:{exc}", notes=notes
        )
    except MissingDependency as exc:
        return RunOutcome(
            status="skipped", skip_reason=f"missing_dependency:{exc}", notes=notes
        )
    except ValueError as exc:
        return RunOutcome(status="skipped", skip_reason=f"value_error:{exc}", notes=notes)

    if filter_modes:
        unique_modes = sorted(set(filter_modes))
        filter_mode = unique_modes[0] if len(unique_modes) == 1 else f"mixed:{','.join(unique_modes)}"
    else:
        filter_mode = None

    peaks = _merge_segment_peaks(peak_parts, analyzed_duration_s)
    return RunOutcome(
        status="ok",
        filter_mode=filter_mode,
        n_samples_analyzed=int(n_samples_analyzed),
        analyzed_duration_s=float(analyzed_duration_s),
        peaks=peaks,
        spectrum=_merge_spectra(spectra_parts),
        notes=notes,
    )
