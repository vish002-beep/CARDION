"""Resampling with an explicit anti-aliasing policy.

Resampling is discouraged in this project. Recordings are analysed at their
native rate wherever possible, because upsampling adds no information and
downsampling discards content that may matter for morphology.

When a fixed analysis rate is genuinely required, only downsampling is
permitted, and a polyphase FIR anti-alias filter is applied by
``scipy.signal.resample_poly``. Naive stride decimation is not provided.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as scipy_signal


class ResamplingError(ValueError):
    """Raised when a resampling request would break the project policy."""


def resample_poly_safe(
    x: np.ndarray,
    fs_in_hz: float,
    fs_out_hz: float,
    max_denominator: int = 1000,
    window: tuple[str, float] = ("kaiser", 5.0),
) -> np.ndarray:
    """Anti-aliased polyphase resampling, downsampling only.

    Parameters
    ----------
    x
        Input samples.
    fs_in_hz, fs_out_hz
        Source and target sampling rates. ``fs_out_hz`` must not exceed
        ``fs_in_hz``: upsampling is refused because it cannot create
        information and would only mask the sampling rate limit.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise ResamplingError("cannot resample an empty signal")
    if not np.isfinite(fs_in_hz) or fs_in_hz <= 0:
        raise ResamplingError(f"fs_in_hz must be positive, got {fs_in_hz!r}")
    if not np.isfinite(fs_out_hz) or fs_out_hz <= 0:
        raise ResamplingError(f"fs_out_hz must be positive, got {fs_out_hz!r}")
    if fs_out_hz > fs_in_hz * (1.0 + 1e-9):
        raise ResamplingError(
            f"upsampling is not permitted ({fs_in_hz:.2f} Hz -> {fs_out_hz:.2f} Hz); "
            "it cannot add information"
        )

    ratio = Fraction(fs_out_hz / fs_in_hz).limit_denominator(max_denominator)
    up, down = ratio.numerator, ratio.denominator
    if up == 0:
        raise ResamplingError("resampling ratio rounded to zero")
    if up == down:
        return x.copy()
    return scipy_signal.resample_poly(x, up, down, window=window)


def effective_rate(fs_in_hz: float, fs_out_hz: float, max_denominator: int = 1000) -> float:
    """The rational approximation of the requested ratio, as actually applied."""
    ratio = Fraction(fs_out_hz / fs_in_hz).limit_denominator(max_denominator)
    return float(fs_in_hz * ratio.numerator / ratio.denominator)


def anti_alias_cutoff(fs_out_hz: float, fraction: float = 0.45) -> float:
    """Recommended anti-alias cutoff for a target rate."""
    if not 0 < fraction <= 0.5:
        raise ResamplingError("fraction must lie in (0, 0.5]")
    return float(fraction * fs_out_hz)
