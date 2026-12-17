"""SCG engine input contract and validation.

The input contract is intentionally modality-specific but dataset-independent.
It accepts real recorded timestamps, explicit missing-sample masks, and
explicit sensor interruption intervals. It never assumes a uniform sample
interval, never fills missing samples, and never reorders or rewrites samples.

Coordinate frame and units
--------------------------
Axis values are linear acceleration readings in the unit declared by
``SCGMetadata.acceleration_units`` (``m/s^2`` or ``g``). The contract does not
rotate or calibrate axes and does not claim that a particular axis is aligned
with a cardiac vector. A caller supplying data whose units are uncertain must
not silently relabel them as documented units; the uncertainty belongs in
metadata notes and in the resulting diagnostics.

Empty input
-----------
Zero-length arrays are a structurally valid *empty* input so callers can pass
that condition through the same contract. The engine, not this data container,
decides that no estimate is available for an empty recording.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCG_ACCELERATION_UNITS: tuple[str, ...] = ("m/s^2", "g")


class SCGInputError(ValueError):
    """Structured input-contract validation error.

    ``code`` is a stable machine-readable identifier; ``message`` is a
    human-readable description suitable for logs or diagnostics.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class SCGMetadata:
    """Acquisition metadata required to interpret an SCG input.

    Parameters
    ----------
    acceleration_units:
        Must be one of ``SCG_ACCELERATION_UNITS``. No implicit default is
        supplied because sensor units must be stated by the caller.
    nominal_sampling_rate_hz:
        The declared/requested nominal rate, positive and finite. This is
        provenance metadata only; processing uses the timestamp-derived
        effective sampling rate, never an assumed 50 Hz fallback.
    sensor_name, platform, session_id, recording_id, subject_id, notes:
        Optional non-empty descriptive strings. They are passed through as
        caller metadata and are never inferred.
    effective_sampling_rate_hz:
        Optional validated timestamp-derived effective rate. When supplied it
        must be finite and positive and is cross-checked by preprocessing
        against the rate estimated from ``timestamps_s``.
    """

    acceleration_units: str
    nominal_sampling_rate_hz: float
    sensor_name: str | None = None
    platform: str | None = None
    session_id: str | None = None
    recording_id: str | None = None
    subject_id: str | None = None
    notes: str | None = None
    effective_sampling_rate_hz: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.acceleration_units, str) or not self.acceleration_units.strip():
            raise SCGInputError(
                "invalid_metadata", "acceleration_units must be a non-empty string"
            )
        if self.acceleration_units not in SCG_ACCELERATION_UNITS:
            raise SCGInputError(
                "invalid_metadata",
                f"acceleration_units must be one of {SCG_ACCELERATION_UNITS!r}",
            )
        if not _finite_positive(self.nominal_sampling_rate_hz):
            raise SCGInputError(
                "invalid_metadata",
                "nominal_sampling_rate_hz must be finite and positive",
            )
        if self.effective_sampling_rate_hz is not None and not _finite_positive(
            self.effective_sampling_rate_hz
        ):
            raise SCGInputError(
                "invalid_metadata",
                "effective_sampling_rate_hz must be finite and positive or None",
            )
        for name in (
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
                raise SCGInputError(
                    "invalid_metadata", f"{name} must be a non-empty string or None"
                )


@dataclass(frozen=True)
class SensorInterruption:
    """Explicit interval during which acquisition was interrupted.

    Times use the same clock and unit (seconds) as ``SCGInput.timestamps_s``.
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
            raise SCGInputError(
                "invalid_interruption", "interruption bounds must be finite"
            )
        if self.stop_time_s <= self.start_time_s:
            raise SCGInputError(
                "invalid_interruption",
                "interruption stop_time_s must be greater than start_time_s",
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise SCGInputError(
                "invalid_interruption", "interruption reason must be non-empty"
            )


@dataclass(frozen=True)
class SCGInput:
    """Validated SCG samples and their recorded timebase.

    All array fields are copied, converted to ``float64`` / ``bool``, and
    exposed as read-only arrays. This prevents accidental mutation or
    in-place interpolation of caller data.

    Parameters
    ----------
    timestamps_s:
        Shape ``(n,)``. Recorded timestamps in seconds on a monotonic sensor or
        session clock, finite and strictly increasing. Timestamps need not be
        uniformly spaced and may contain large gaps. Values are relative to an
        unspecified origin; the contract preserves them as supplied.
    x, y, z:
        Linear acceleration axes, each shape ``(n,)``, float-convertible.
        Finite except where ``missing_mask`` is ``True``. No axis is silently
        dropped or synthesized.
    metadata:
        :class:`SCGMetadata` with explicit units and nominal sampling rate.
    missing_mask:
        Optional shape ``(n,)`` boolean array where ``True`` marks a missing
        or unusable sample. Masked positions are preserved in place but are
        not valid signal observations; they must not be interpolated. If
        omitted, all samples are treated as present.
    interruptions:
        Ordered, non-overlapping :class:`SensorInterruption` intervals on the
        timestamp clock. They are not filled or treated as continuous data.
    """

    timestamps_s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    metadata: SCGMetadata
    missing_mask: np.ndarray | None = None
    interruptions: tuple[SensorInterruption, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, SCGMetadata):
            raise SCGInputError(
                "invalid_metadata", "metadata must be an SCGMetadata instance"
            )

        timestamps = self._as_1d_float_array(
            self.timestamps_s, "timestamps_s", "invalid_timestamps"
        )
        n = int(timestamps.size)
        if not np.all(np.isfinite(timestamps)):
            raise SCGInputError(
                "non_finite_timestamps", "timestamps_s contains non-finite values"
            )
        if n >= 2:
            dt = np.diff(timestamps)
            if np.any(dt < 0):
                raise SCGInputError(
                    "non_monotonic_timestamps", "timestamps_s must not decrease"
                )
            if np.any(dt == 0):
                raise SCGInputError(
                    "duplicate_timestamps", "timestamps_s must be strictly increasing"
                )

        x = self._as_1d_float_array(self.x, "x", "invalid_signal_shape")
        y = self._as_1d_float_array(self.y, "y", "invalid_signal_shape")
        z = self._as_1d_float_array(self.z, "z", "invalid_signal_shape")
        for name, values in (("x", x), ("y", y), ("z", z)):
            if values.size != n:
                raise SCGInputError(
                    "shape_mismatch",
                    f"{name} has length {values.size}, expected {n} to match timestamps_s",
                )

        mask = self._normalise_mask(self.missing_mask, n)
        for name, values in (("x", x), ("y", y), ("z", z)):
            present = values[~mask]
            if present.size and not np.all(np.isfinite(present)):
                bad = int(np.count_nonzero(~np.isfinite(present)))
                raise SCGInputError(
                    "non_finite_signal",
                    f"{name} contains {bad} non-finite value(s) not marked in missing_mask",
                )

        interruptions = self._normalise_interruptions(self.interruptions)

        for name, value in (
            ("timestamps_s", timestamps),
            ("x", x),
            ("y", y),
            ("z", z),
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

    def axis(self, name: str) -> np.ndarray:
        """Return one recorded acceleration axis without modification."""
        if name == "x":
            return self.x
        if name == "y":
            return self.y
        if name == "z":
            return self.z
        raise SCGInputError("invalid_channel", f"unknown acceleration axis {name!r}")

    @staticmethod
    def _as_1d_float_array(
        values: object, field_name: str, code: str
    ) -> np.ndarray:
        try:
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise SCGInputError(
                code, f"{field_name} cannot be converted to a numeric array: {exc}"
            ) from exc
        if array.ndim != 1:
            raise SCGInputError(code, f"{field_name} must be one-dimensional")
        if np.iscomplexobj(array):
            raise SCGInputError(code, f"{field_name} must contain real values")
        try:
            return np.array(array, dtype=np.float64, copy=True, order="C")
        except (TypeError, ValueError) as exc:
            raise SCGInputError(
                code, f"{field_name} must contain numeric values: {exc}"
            ) from exc

    @staticmethod
    def _normalise_mask(values: object, n: int) -> np.ndarray:
        if values is None:
            return np.zeros(n, dtype=np.bool_)
        try:
            mask = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise SCGInputError(
                "invalid_missing_mask", f"missing_mask cannot be interpreted: {exc}"
            ) from exc
        if mask.ndim != 1 or mask.size != n:
            raise SCGInputError(
                "invalid_missing_mask",
                f"missing_mask must have shape ({n},)",
            )
        if mask.dtype != np.bool_:
            raise SCGInputError(
                "invalid_missing_mask", "missing_mask must have boolean dtype"
            )
        return np.array(mask, dtype=np.bool_, copy=True, order="C")

    @staticmethod
    def _normalise_interruptions(
        values: object,
    ) -> tuple[SensorInterruption, ...]:
        try:
            items = tuple(values)
        except TypeError as exc:
            raise SCGInputError(
                "invalid_interruption",
                "interruptions must be a sequence of SensorInterruption values",
            ) from exc
        previous_stop: float | None = None
        for item in items:
            if not isinstance(item, SensorInterruption):
                raise SCGInputError(
                    "invalid_interruption",
                    "interruptions must contain only SensorInterruption values",
                )
            if previous_stop is not None:
                if item.start_time_s < previous_stop:
                    raise SCGInputError(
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
