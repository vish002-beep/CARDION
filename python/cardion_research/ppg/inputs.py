"""PPG engine input contract and validation.

This contract is intentionally separate from the SCG input contract. A PPG
input is a single scalar optical-intensity time series with recorded
timestamps, explicit signal units, optional missing-sample masks, and explicit
sensor interruption intervals. It never assumes uniform sampling, never fills
or interpolates missing samples, and preserves all recorded arrays read-only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PPG_SIGNAL_UNITS: tuple[str, ...] = ("counts", "normalized")


class PPGInputError(ValueError):
    """Structured PPG input-contract validation error.

    ``code`` is a stable machine-readable identifier; ``message`` is a
    human-readable description suitable for logs or diagnostics.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class PPGMetadata:
    """Acquisition metadata required to interpret a PPG input.

    Parameters
    ----------
    signal_units:
        Must be one of ``PPG_SIGNAL_UNITS``: ``"counts"`` for arbitrary
        optical sensor counts, or ``"normalized"`` for a dimensionless
        normalized optical-intensity signal. No implicit default is supplied.
    nominal_sampling_rate_hz:
        The sensor's declared/nominal rate, positive and finite. This is
        metadata only; actual sample times always come from ``timestamps_s``.
    channel:
        Optional caller-supplied optical channel label (for example ``"green"``
        or ``"red"``). It is passed through and never inferred.
    sensor_name, platform, session_id, recording_id, subject_id, notes:
        Optional non-empty descriptive strings passed through unchanged.
    """

    signal_units: str
    nominal_sampling_rate_hz: float
    effective_sampling_rate_hz: float | None = None
    channel: str | None = None
    sensor_name: str | None = None
    platform: str | None = None
    session_id: str | None = None
    recording_id: str | None = None
    subject_id: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.signal_units, str) or not self.signal_units.strip():
            raise PPGInputError(
                "invalid_metadata", "signal_units must be a non-empty string"
            )
        if self.signal_units not in PPG_SIGNAL_UNITS:
            raise PPGInputError(
                "invalid_metadata",
                f"signal_units must be one of {PPG_SIGNAL_UNITS!r}",
            )
        if not _finite_positive(self.nominal_sampling_rate_hz):
            raise PPGInputError(
                "invalid_metadata",
                "nominal_sampling_rate_hz must be finite and positive",
            )
        if self.effective_sampling_rate_hz is not None and not _finite_positive(
            self.effective_sampling_rate_hz
        ):
            raise PPGInputError(
                "invalid_metadata",
                "effective_sampling_rate_hz must be finite and positive when set",
            )
        for name in (
            "channel",
            "sensor_name",
            "platform",
            "session_id",
            "recording_id",
            "subject_id",
            "notes",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise PPGInputError(
                    "invalid_metadata", f"{name} must be a non-empty string or None"
                )


@dataclass(frozen=True)
class PPGInterruption:
    """Explicit interval during which PPG acquisition was interrupted.

    Times use the same clock and unit (seconds) as ``PPGInput.timestamps_s``.
    Interruptions are metadata, not data to be filled. The engine must not
    process a segment across an interruption.
    """

    start_time_s: float
    stop_time_s: float
    reason: str

    def __post_init__(self) -> None:
        if not _is_finite_number(self.start_time_s) or not _is_finite_number(
            self.stop_time_s
        ):
            raise PPGInputError(
                "invalid_interruption", "interruption bounds must be finite"
            )
        if self.stop_time_s <= self.start_time_s:
            raise PPGInputError(
                "invalid_interruption",
                "interruption stop_time_s must be greater than start_time_s",
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise PPGInputError(
                "invalid_interruption", "interruption reason must be non-empty"
            )


@dataclass(frozen=True)
class PPGInput:
    """Validated PPG optical signal and its recorded timebase.

    All array fields are copied, converted to ``float64`` / ``bool``, and
    exposed read-only. Recorded timestamps, including irregular spacing and
    gaps, are preserved unchanged.

    Parameters
    ----------
    timestamps_s:
        Shape ``(n,)``. Recorded timestamps in seconds, finite and strictly
        increasing. Values need not be uniformly spaced and may contain gaps.
    signal:
        Shape ``(n,)``. Single-channel optical intensity samples, finite except
        where ``missing_mask`` is ``True``. The channel is not selected,
        inverted, normalized, resampled, or filled by this container.
    metadata:
        :class:`PPGMetadata` with explicit units and nominal sampling rate.
    missing_mask:
        Optional shape ``(n,)`` boolean array where ``True`` marks a missing or
        unusable sample slot. Masked positions remain in place with their
        values unchanged; they are never interpolated.
    interruptions:
        Ordered, non-overlapping :class:`PPGInterruption` intervals on the
        timestamp clock.
    """

    timestamps_s: np.ndarray
    signal: np.ndarray
    metadata: PPGMetadata
    missing_mask: np.ndarray | None = None
    interruptions: tuple[PPGInterruption, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, PPGMetadata):
            raise PPGInputError(
                "invalid_metadata", "metadata must be a PPGMetadata instance"
            )

        timestamps = self._as_1d_float_array(
            self.timestamps_s, "timestamps_s", "invalid_timestamps"
        )
        n = int(timestamps.size)
        if not np.all(np.isfinite(timestamps)):
            raise PPGInputError(
                "non_finite_timestamps", "timestamps_s contains non-finite values"
            )
        if n >= 2:
            dt = np.diff(timestamps)
            if np.any(dt < 0):
                raise PPGInputError(
                    "non_monotonic_timestamps", "timestamps_s must not decrease"
                )
            if np.any(dt == 0):
                raise PPGInputError(
                    "duplicate_timestamps", "timestamps_s must be strictly increasing"
                )

        signal = self._as_1d_float_array(
            self.signal, "signal", "invalid_signal_shape"
        )
        if signal.size != n:
            raise PPGInputError(
                "shape_mismatch",
                f"signal has length {signal.size}, expected {n} to match timestamps_s",
            )

        mask = self._normalise_mask(self.missing_mask, n)
        present = signal[~mask]
        if present.size and not np.all(np.isfinite(present)):
            bad = int(np.count_nonzero(~np.isfinite(present)))
            raise PPGInputError(
                "non_finite_signal",
                f"signal contains {bad} non-finite value(s) not marked in missing_mask",
            )

        interruptions = self._normalise_interruptions(self.interruptions)

        for name, value in (
            ("timestamps_s", timestamps),
            ("signal", signal),
            ("missing_mask", mask),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "interruptions", interruptions)

    @property
    def n_samples(self) -> int:
        """Number of sample slots, including slots marked missing."""
        return int(self.timestamps_s.size)

    @property
    def n_missing(self) -> int:
        """Number of samples explicitly marked missing."""
        return int(np.count_nonzero(self.missing_mask))

    @property
    def time_span_s(self) -> float:
        """Recorded elapsed span between first and last timestamp; 0 if empty."""
        if self.n_samples < 2:
            return 0.0
        return float(self.timestamps_s[-1] - self.timestamps_s[0])

    @staticmethod
    def _as_1d_float_array(
        values: object, field_name: str, code: str
    ) -> np.ndarray:
        try:
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise PPGInputError(
                code, f"{field_name} cannot be converted to a numeric array: {exc}"
            ) from exc
        if array.ndim != 1:
            raise PPGInputError(code, f"{field_name} must be one-dimensional")
        if np.iscomplexobj(array):
            raise PPGInputError(code, f"{field_name} must contain real values")
        try:
            return np.array(array, dtype=np.float64, copy=True, order="C")
        except (TypeError, ValueError) as exc:
            raise PPGInputError(
                code, f"{field_name} must contain numeric values: {exc}"
            ) from exc

    @staticmethod
    def _normalise_mask(values: object, n: int) -> np.ndarray:
        if values is None:
            return np.zeros(n, dtype=np.bool_)
        try:
            mask = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise PPGInputError(
                "invalid_missing_mask", f"missing_mask cannot be interpreted: {exc}"
            ) from exc
        if mask.ndim != 1 or mask.size != n:
            raise PPGInputError(
                "invalid_missing_mask",
                f"missing_mask must have shape ({n},)",
            )
        if mask.dtype != np.bool_:
            raise PPGInputError(
                "invalid_missing_mask", "missing_mask must have boolean dtype"
            )
        return np.array(mask, dtype=np.bool_, copy=True, order="C")

    @staticmethod
    def _normalise_interruptions(
        values: object,
    ) -> tuple[PPGInterruption, ...]:
        try:
            items = tuple(values)
        except TypeError as exc:
            raise PPGInputError(
                "invalid_interruption",
                "interruptions must be a sequence of PPGInterruption values",
            ) from exc
        previous_stop: float | None = None
        for item in items:
            if not isinstance(item, PPGInterruption):
                raise PPGInputError(
                    "invalid_interruption",
                    "interruptions must contain only PPGInterruption values",
                )
            if previous_stop is not None and item.start_time_s < previous_stop:
                raise PPGInputError(
                    "invalid_interruption",
                    "interruptions must be ordered and non-overlapping",
                )
            previous_stop = item.stop_time_s
        return items


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(float(value)))
    )


def _finite_positive(value: object) -> bool:
    return _is_finite_number(value) and float(value) > 0
