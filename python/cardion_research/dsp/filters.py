"""Butterworth filtering with second-order sections.

Second-order sections are mandatory, not stylistic. At the cutoffs used here
relative to a 100 Hz sampling rate, a single high-order direct-form transfer
function is numerically ill-conditioned and can produce silent instability.

The ``Biquad`` / ``BiquadCascade`` classes implement the exact recurrence that
is intended for the Kotlin implementation in a later phase, so the two
languages can be checked against shared fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as scipy_signal


class FilterDesignError(ValueError):
    """Raised when a filter cannot be designed for the given sampling rate."""


def validate_band(fs_hz: float, low_hz: float, high_hz: float, order: int = 4) -> None:
    """Validate a band-pass specification against Nyquist and ordering."""
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise FilterDesignError(f"sampling rate must be positive, got {fs_hz!r}")
    if not np.isfinite(low_hz) or not np.isfinite(high_hz):
        raise FilterDesignError("cutoff frequencies must be finite")
    if low_hz <= 0:
        raise FilterDesignError(f"low cutoff must be > 0, got {low_hz!r}")
    if high_hz <= low_hz:
        raise FilterDesignError(f"high cutoff ({high_hz}) must exceed low cutoff ({low_hz})")
    nyquist = fs_hz / 2.0
    if high_hz >= nyquist:
        raise FilterDesignError(
            f"high cutoff {high_hz} Hz is at or above Nyquist {nyquist:.3f} Hz for fs={fs_hz:.2f} Hz"
        )
    if order < 1:
        raise FilterDesignError(f"filter order must be >= 1, got {order!r}")


def design_bandpass_sos(fs_hz: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Design a digital Butterworth band-pass as second-order sections."""
    validate_band(fs_hz, low_hz, high_hz, order)
    return scipy_signal.butter(
        order, [low_hz, high_hz], btype="bandpass", fs=fs_hz, output="sos"
    )


def design_highpass_sos(fs_hz: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    if fs_hz <= 0:
        raise FilterDesignError("sampling rate must be positive")
    if cutoff_hz <= 0 or cutoff_hz >= fs_hz / 2.0:
        raise FilterDesignError("high-pass cutoff must lie between 0 and Nyquist")
    return scipy_signal.butter(order, cutoff_hz, btype="highpass", fs=fs_hz, output="sos")


def design_lowpass_sos(fs_hz: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    if fs_hz <= 0:
        raise FilterDesignError("sampling rate must be positive")
    if cutoff_hz <= 0 or cutoff_hz >= fs_hz / 2.0:
        raise FilterDesignError("low-pass cutoff must lie between 0 and Nyquist")
    return scipy_signal.butter(order, cutoff_hz, btype="lowpass", fs=fs_hz, output="sos")


def apply_sos(
    x: np.ndarray,
    sos: np.ndarray,
    zero_phase: bool = True,
) -> tuple[np.ndarray, str]:
    """Apply a second-order-section filter.

    Returns the filtered signal and the mode actually used. Zero-phase
    filtering needs enough samples for its padding; short recordings fall back
    to causal filtering and the fallback is reported rather than hidden.
    """
    x = np.asarray(x, dtype=np.float64)
    sos = np.asarray(sos, dtype=np.float64)
    if x.size == 0:
        raise ValueError("cannot filter an empty signal")
    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError("sos must have shape (n_sections, 6)")

    if not zero_phase:
        return scipy_signal.sosfilt(sos, x), "causal"

    padlen = 3 * (2 * len(sos) + 1 - min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0)))
    if x.size <= padlen + 1:
        return scipy_signal.sosfilt(sos, x), "causal_fallback_short_signal"
    return scipy_signal.sosfiltfilt(sos, x), "zero_phase"


def frequency_response(sos: np.ndarray, fs_hz: float, frequencies: np.ndarray) -> np.ndarray:
    """Complex frequency response at the requested frequencies."""
    if fs_hz <= 0:
        raise ValueError("sampling rate must be positive")
    frequencies = np.asarray(frequencies, dtype=np.float64)
    _, response = scipy_signal.sosfreqz(sos, worN=frequencies, fs=fs_hz)
    return response


def sos_to_biquads(sos: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split SOS rows into normalised ``(b, a)`` coefficient pairs."""
    sos = np.asarray(sos, dtype=np.float64)
    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError("sos must have shape (n_sections, 6)")
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for row in sos:
        b = np.array([row[0], row[1], row[2]], dtype=np.float64)
        a = np.array([1.0, row[4], row[5]], dtype=np.float64)
        gain = row[3]
        if gain != 1.0:
            b = b * gain
        result.append((b, a))
    return result


@dataclass
class Biquad:
    """Second-order section in transposed direct form II.

    This is the recurrence intended for porting to Kotlin:

        y  = b0*x + z1
        z1 = b1*x - a1*y + z2
        z2 = b2*x - a2*y
    """

    b0: float
    b1: float
    b2: float
    a1: float
    a2: float
    z1: float = 0.0
    z2: float = 0.0

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y

    def process_block(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.empty_like(values)
        z1, z2 = self.z1, self.z2
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        for index in range(values.size):
            x = float(values[index])
            y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            out[index] = y
        self.z1, self.z2 = z1, z2
        return out

    @classmethod
    def from_row(cls, b: np.ndarray, a: np.ndarray) -> "Biquad":
        return cls(
            b0=float(b[0]),
            b1=float(b[1]),
            b2=float(b[2]),
            a1=float(a[1]),
            a2=float(a[2]),
        )


class BiquadCascade:
    """A cascade of biquads, matching ``scipy.signal.sosfilt`` (causal)."""

    def __init__(self, sos: np.ndarray) -> None:
        self.sections = [Biquad.from_row(b, a) for b, a in sos_to_biquads(sos)]

    def reset(self) -> None:
        for section in self.sections:
            section.reset()

    def process_block(self, values: np.ndarray) -> np.ndarray:
        out = np.asarray(values, dtype=np.float64)
        for section in self.sections:
            out = section.process_block(out)
        return out


def measure_passband_gain(sos: np.ndarray, fs_hz: float, frequency: float) -> float:
    """Magnitude response at one frequency, for tests and sanity checks."""
    response = frequency_response(sos, fs_hz, np.array([frequency]))
    return float(np.abs(response[0]))


def measure_stopband_gain(sos: np.ndarray, fs_hz: float, frequency: float) -> float:
    return measure_passband_gain(sos, fs_hz, frequency)
