"""PPG input-contract tests using synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.ppg.inputs import (
    PPG_SIGNAL_UNITS,
    PPGInput,
    PPGInputError,
    PPGInterruption,
    PPGMetadata,
)


def _metadata(**overrides) -> PPGMetadata:
    values = {
        "signal_units": "counts",
        "nominal_sampling_rate_hz": 50.0,
        "channel": "green",
        "sensor_name": "synthetic",
        "platform": "test",
    }
    values.update(overrides)
    return PPGMetadata(**values)


def _input(
    n: int = 5,
    *,
    timestamps: np.ndarray | None = None,
    metadata: PPGMetadata | None = None,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[PPGInterruption, ...] = (),
) -> PPGInput:
    if timestamps is None:
        timestamps = np.arange(n, dtype=np.float64) / 50.0
    count = timestamps.size
    signal = 1.0 + np.linspace(0.0, 0.4, count)
    return PPGInput(
        timestamps_s=timestamps,
        signal=signal,
        metadata=metadata if metadata is not None else _metadata(),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


def test_valid_input_preserves_recorded_values_and_is_read_only():
    timestamps = np.array([10.0, 10.02, 10.045, 10.060, 10.100])
    signal = np.array([1.0, 1.2, 0.8, 1.1, 0.9])
    data = PPGInput(
        timestamps_s=timestamps,
        signal=signal,
        metadata=_metadata(signal_units="normalized", channel="red"),
    )
    np.testing.assert_array_equal(data.timestamps_s, timestamps)
    np.testing.assert_array_equal(data.signal, signal)
    assert data.n_samples == 5
    assert data.n_missing == 0
    assert data.time_span_s == pytest.approx(0.100)
    assert data.metadata.signal_units == "normalized"
    assert data.metadata.channel == "red"
    assert data.metadata.nominal_sampling_rate_hz == 50.0

    signal[0] = 99.0
    timestamps[0] = 0.0
    assert data.signal[0] == 1.0
    assert data.timestamps_s[0] == 10.0
    with pytest.raises(ValueError):
        data.signal[0] = 42.0
    with pytest.raises(ValueError):
        data.timestamps_s[0] = 0.0
    with pytest.raises(ValueError):
        data.missing_mask[0] = True


def test_metadata_units_are_explicit_and_validated():
    assert PPG_SIGNAL_UNITS == ("counts", "normalized")
    for units in PPG_SIGNAL_UNITS:
        assert _metadata(signal_units=units).signal_units == units
    for bad_units in ("", "  ", "mV", "bpm", None, 3):
        with pytest.raises(PPGInputError) as excinfo:
            _metadata(signal_units=bad_units)
        assert excinfo.value.code == "invalid_metadata"


@pytest.mark.parametrize(
    "overrides",
    [
        {"nominal_sampling_rate_hz": 0.0},
        {"nominal_sampling_rate_hz": -50.0},
        {"nominal_sampling_rate_hz": float("nan")},
        {"nominal_sampling_rate_hz": float("inf")},
        {"nominal_sampling_rate_hz": True},
        {"channel": ""},
        {"channel": "   "},
        {"channel": 5},
        {"sensor_name": ""},
        {"platform": None},
        {"notes": 12},
    ],
)
def test_invalid_metadata_is_rejected(overrides):
    kwargs = dict(overrides)
    if "platform" in kwargs and kwargs["platform"] is None:
        # None is allowed for optional platform; replace with truthy invalid value.
        kwargs["platform"] = 5
    with pytest.raises(PPGInputError) as excinfo:
        _metadata(**kwargs)
    assert excinfo.value.code == "invalid_metadata"


def test_optional_metadata_none_is_allowed():
    metadata = PPGMetadata(
        signal_units="counts",
        nominal_sampling_rate_hz=50.0,
    )
    assert metadata.channel is None
    assert metadata.sensor_name is None
    assert metadata.platform is None
    assert metadata.session_id is None
    assert metadata.recording_id is None
    assert metadata.subject_id is None
    assert metadata.notes is None


def test_empty_input_is_structurally_valid():
    data = PPGInput(
        timestamps_s=np.empty(0, dtype=np.float64),
        signal=np.empty(0, dtype=np.float64),
        metadata=_metadata(),
    )
    assert data.n_samples == 0
    assert data.n_missing == 0
    assert data.time_span_s == 0.0
    assert data.missing_mask.shape == (0,)
    assert data.interruptions == ()


def test_single_sample_boundary_is_valid_but_zero_span():
    data = _input(timestamps=np.array([5.0]))
    assert data.n_samples == 1
    assert data.time_span_s == 0.0


def test_missing_mask_is_explicit_and_not_interpolated():
    timestamps = np.array([0.0, 0.02, 0.04, 0.06, 0.08])
    signal = np.array([1.0, np.nan, 0.9, np.nan, 1.1])
    mask = np.array([False, True, False, True, False])
    data = PPGInput(
        timestamps_s=timestamps,
        signal=signal,
        metadata=_metadata(),
        missing_mask=mask,
    )
    np.testing.assert_array_equal(data.missing_mask, mask)
    np.testing.assert_array_equal(data.signal, signal)
    assert data.n_missing == 2
    assert np.isnan(data.signal[1])
    with pytest.raises(ValueError):
        data.missing_mask[0] = True


def test_all_missing_input_is_structurally_valid():
    n = 10
    mask = np.ones(n, dtype=bool)
    signal = np.full(n, np.nan)
    data = PPGInput(
        timestamps_s=np.arange(n, dtype=np.float64) / 50.0,
        signal=signal,
        metadata=_metadata(),
        missing_mask=mask,
    )
    assert data.n_missing == n
    assert data.n_samples == n


def test_non_finite_signal_outside_mask_is_rejected():
    for bad in (np.nan, np.inf, -np.inf):
        signal = np.array([1.0, bad, 0.9])
        with pytest.raises(PPGInputError) as excinfo:
            PPGInput(
                timestamps_s=np.array([0.0, 0.02, 0.04]),
                signal=signal,
                metadata=_metadata(),
            )
        assert excinfo.value.code == "non_finite_signal"


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.zeros(4, dtype=bool),
        np.zeros((5, 1), dtype=bool),
        np.zeros(5, dtype=int),
        np.zeros(5, dtype=float),
        [0, 1, 0, 0, 0],
    ],
)
def test_invalid_missing_mask_is_rejected(bad_mask):
    with pytest.raises(PPGInputError) as excinfo:
        _input(missing_mask=bad_mask)
    assert excinfo.value.code == "invalid_missing_mask"


@pytest.mark.parametrize(
    "timestamps,expected_code",
    [
        (np.array([0.0, 0.02, 0.02]), "duplicate_timestamps"),
        (np.array([0.0, 0.03, 0.02]), "non_monotonic_timestamps"),
        (np.array([0.0, np.nan, 0.04]), "non_finite_timestamps"),
        (np.array([0.0, np.inf, 0.04]), "non_finite_timestamps"),
        (np.zeros((3, 1)), "invalid_timestamps"),
        (np.array([0.0, 0.02 + 0.0j, 0.04]), "invalid_timestamps"),
    ],
)
def test_invalid_timestamps_are_rejected(timestamps, expected_code):
    with pytest.raises(PPGInputError) as excinfo:
        PPGInput(
            timestamps_s=timestamps,
            signal=np.ones(3),
            metadata=_metadata(),
        )
    assert excinfo.value.code == expected_code


@pytest.mark.parametrize(
    "bad_signal",
    [
        np.ones((3, 1)),
        np.array([1.0, 1.0 + 1.0j, 1.0]),
        np.array(["a", "b", "c"]),
    ],
)
def test_invalid_signal_shape_or_type_is_rejected(bad_signal):
    with pytest.raises(PPGInputError) as excinfo:
        PPGInput(
            timestamps_s=np.array([0.0, 0.02, 0.04]),
            signal=bad_signal,
            metadata=_metadata(),
        )
    assert excinfo.value.code == "invalid_signal_shape"


def test_signal_length_mismatch_is_rejected():
    with pytest.raises(PPGInputError) as excinfo:
        PPGInput(
            timestamps_s=np.array([0.0, 0.02, 0.04]),
            signal=np.ones(4),
            metadata=_metadata(),
        )
    assert excinfo.value.code == "shape_mismatch"


def test_metadata_type_is_validated():
    with pytest.raises(PPGInputError) as excinfo:
        PPGInput(
            timestamps_s=np.array([0.0, 0.02]),
            signal=np.ones(2),
            metadata={"signal_units": "counts"},  # type: ignore[arg-type]
        )
    assert excinfo.value.code == "invalid_metadata"


def test_interruption_valid_values_and_validation_errors():
    item = PPGInterruption(1.0, 2.0, "sensor_pause")
    assert item.start_time_s == 1.0
    assert item.stop_time_s == 2.0
    assert item.reason == "sensor_pause"

    for args, code in [
        ((2.0, 2.0, "pause"), "invalid_interruption"),
        ((3.0, 2.0, "pause"), "invalid_interruption"),
        ((1.0, 2.0, ""), "invalid_interruption"),
        ((1.0, 2.0, "  "), "invalid_interruption"),
        ((np.nan, 2.0, "pause"), "invalid_interruption"),
        ((1.0, np.inf, "pause"), "invalid_interruption"),
        ((True, 2.0, "pause"), "invalid_interruption"),
    ]:
        with pytest.raises(PPGInputError) as excinfo:
            PPGInterruption(*args)
        assert excinfo.value.code == code

    with pytest.raises(PPGInputError) as excinfo:
        _input(interruptions=("not-an-interruption",))  # type: ignore[arg-type]
    assert excinfo.value.code == "invalid_interruption"

    overlapping = (
        PPGInterruption(1.0, 2.0, "a"),
        PPGInterruption(1.5, 3.0, "b"),
    )
    with pytest.raises(PPGInputError) as excinfo:
        _input(interruptions=overlapping)
    assert excinfo.value.code == "invalid_interruption"

    unordered = (
        PPGInterruption(3.0, 4.0, "b"),
        PPGInterruption(1.0, 2.0, "a"),
    )
    with pytest.raises(PPGInputError) as excinfo:
        _input(interruptions=unordered)
    assert excinfo.value.code == "invalid_interruption"

    adjacent = (
        PPGInterruption(1.0, 2.0, "a"),
        PPGInterruption(2.0, 3.0, "b"),
    )
    data = _input(timestamps=np.array([0.0, 0.5, 1.0, 2.5, 4.0]), interruptions=adjacent)
    assert data.interruptions == adjacent


def test_input_error_formats_code_and_message():
    error = PPGInputError("some_code", "some message")
    assert error.code == "some_code"
    assert error.message == "some message"
    assert str(error) == "some_code: some message"
