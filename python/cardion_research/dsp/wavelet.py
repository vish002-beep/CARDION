"""Wavelet denoising, as an offline experiment.

Kept offline deliberately. Wavelet thresholding can distort beat morphology
and shift fiducial timing, and there is no reference signal in this phase
against which to verify that it does not. Its only legitimate role here is as a
comparison variant in the benchmark.

PyWavelets is an optional import: the rest of the pipeline must work without
it, and a missing dependency is reported rather than silently skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class MissingDependency(RuntimeError):
    """Raised when an optional dependency is required but absent."""


@dataclass(frozen=True)
class WaveletResult:
    signal: np.ndarray
    wavelet: str
    level_used: int
    level_requested: int
    threshold_value: float
    sigma: float
    mode: str
    applied: bool


def _pywt():
    try:
        import pywt  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - exercised only without the package
        raise MissingDependency(
            "PyWavelets is required for wavelet denoising; install PyWavelets==1.10.0"
        ) from exc
    return pywt


def max_level(n_samples: int, wavelet: str = "db4") -> int:
    pywt = _pywt()
    return int(pywt.dwt_max_level(int(n_samples), pywt.Wavelet(wavelet).dec_len))


def wavelet_denoise(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int = 5,
    mode: str = "soft",
    threshold: str = "universal",
    boundary: str = "symmetric",
) -> WaveletResult:
    """Threshold wavelet detail coefficients and reconstruct.

    The universal threshold ``sigma * sqrt(2 ln n)`` is used, with ``sigma``
    estimated from the finest-scale detail coefficients via the median
    absolute deviation. ``soft`` thresholding shrinks coefficients smoothly;
    ``hard`` preserves amplitude but creates discontinuities.
    """
    if mode not in {"soft", "hard"}:
        raise ValueError(f"mode must be 'soft' or 'hard', got {mode!r}")
    if threshold not in {"universal"}:
        raise ValueError(f"unsupported threshold rule {threshold!r}")

    pywt = _pywt()
    x = np.asarray(x, dtype=np.float64)
    if x.size < 8:
        return WaveletResult(x.copy(), wavelet, 0, level, 0.0, 0.0, mode, applied=False)

    available = max_level(x.size, wavelet)
    level_used = int(min(level, available))
    if level_used < 1:
        return WaveletResult(x.copy(), wavelet, 0, level, 0.0, 0.0, mode, applied=False)

    coefficients = pywt.wavedec(x, wavelet, mode=boundary, level=level_used)
    detail = coefficients[-1]
    sigma = float(np.median(np.abs(detail)) / 0.6745) if detail.size else 0.0
    # A constant signal leaves floating-point residue (~1e-16) in the detail
    # coefficients. Treat anything below a relative epsilon as no noise at all,
    # rather than running a thresholding step that does nothing but cost time.
    scale = float(np.max(np.abs(x)))
    epsilon = 1e-12 * scale if scale > 0 and np.isfinite(scale) else 0.0
    if not np.isfinite(sigma) or sigma <= epsilon:
        return WaveletResult(x.copy(), wavelet, level_used, level, 0.0, sigma, mode, applied=False)

    threshold_value = float(sigma * np.sqrt(2.0 * np.log(max(x.size, 2))))
    filtered = [coefficients[0]] + [
        pywt.threshold(c, threshold_value, mode=mode) for c in coefficients[1:]
    ]
    reconstructed = pywt.waverec(filtered, wavelet, mode=boundary)
    reconstructed = np.asarray(reconstructed[: x.size], dtype=np.float64)

    return WaveletResult(
        signal=reconstructed,
        wavelet=wavelet,
        level_used=level_used,
        level_requested=level,
        threshold_value=threshold_value,
        sigma=sigma,
        mode=mode,
        applied=True,
    )
