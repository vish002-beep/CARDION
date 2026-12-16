"""Reproducible DSP building blocks.

All functions here are pure: arrays in, arrays out, no global state. The only
optional dependency is PyWavelets, used by the offline wavelet variant.
"""

from .artifacts import (
    RejectionResult,
    contiguous_segments,
    reject_and_select,
    rejection_mask,
    slice_segment,
)
from .detrend import (
    detrend_linear,
    detrend_mean,
    detrend_savgol,
    gravity_aligned_axis,
    magnitude_trace,
    remove_gravity,
)
from .filters import (
    Biquad,
    BiquadCascade,
    FilterDesignError,
    apply_sos,
    design_bandpass_sos,
    design_highpass_sos,
    design_lowpass_sos,
    frequency_response,
    measure_passband_gain,
    measure_stopband_gain,
    sos_to_biquads,
    validate_band,
)
from .peaks import (
    PeakResult,
    detect,
    detect_peaks_adaptive,
    detect_peaks_template,
    envelope,
    interval_statistics,
)
from .resample import (
    ResamplingError,
    anti_alias_cutoff,
    effective_rate,
    resample_poly_safe,
)
from .spectral import (
    SpectralError,
    band_power,
    dominant_frequency,
    spectral_entropy,
    spectral_summary,
    welch_psd,
)
from .wavelet import MissingDependency, WaveletResult, max_level, wavelet_denoise

__all__ = [
    "Biquad",
    "BiquadCascade",
    "FilterDesignError",
    "MissingDependency",
    "PeakResult",
    "RejectionResult",
    "ResamplingError",
    "SpectralError",
    "WaveletResult",
    "anti_alias_cutoff",
    "apply_sos",
    "band_power",
    "contiguous_segments",
    "design_bandpass_sos",
    "design_highpass_sos",
    "design_lowpass_sos",
    "detect",
    "detect_peaks_adaptive",
    "detect_peaks_template",
    "detrend_linear",
    "detrend_mean",
    "detrend_savgol",
    "dominant_frequency",
    "effective_rate",
    "envelope",
    "frequency_response",
    "gravity_aligned_axis",
    "interval_statistics",
    "magnitude_trace",
    "max_level",
    "measure_passband_gain",
    "measure_stopband_gain",
    "reject_and_select",
    "rejection_mask",
    "remove_gravity",
    "resample_poly_safe",
    "slice_segment",
    "sos_to_biquads",
    "spectral_entropy",
    "spectral_summary",
    "validate_band",
    "wavelet_denoise",
    "welch_psd",
]
