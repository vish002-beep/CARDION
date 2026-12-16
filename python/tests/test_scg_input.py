"""SCG input-contract tests using synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.scg.inputs import (
    SCGInput,
    SCGInputError,
    SCGMetadata,
    SensorInterruption,
)


def _metadata(**overrides) -> SCGMetadata:
    values = {
        "acceleration_units": "m/s^2",
        "nominal_sampling_rate_hz": 100.0,
        "sensor_name": "synthetic",
        "platform": "test",
    }
    values.update(overrides)
    return SCGMetadata(**values)


def _input(
    n: int = 5,
    *,
    timestamps: np.ndarray | None = None,
    metadata: SCGMetadata | None = None,
    missing_mask: np.ndarray | None = None,
    interruptions: tuple[SensorInterruption, ...] = (),
) -> SCGInput:
    if timestamps is None:
        timestamps = np.arange(n, dtype=np.float64) / 100.0
    count = timestamps.size
    axes = np.column_stack(
        (
            np.linspace(0.0, 0.4, count),
            np.linspace(0.0, -0.2, count),
            np.linspace(0.0, 0.1, count),
        )
    )
    return SCGInput(
        timestamps_s=timestamps,
        x=axes[:, 0],
        y=axes[:, 1],
        z=axes[:, 2],
        metadata=metadata if metadata is not None else _metadata(),
        missing_mask=missing_mask,
        interruptions=interruptions,
    )


def test_valid_input_preserves_recorded_values_and_is_read_only():
    timestamps = np.array([10.0, 10.011, 10.025, 10.030, 10.061])
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    y = np.array([-0.1, -0.2, -0.3, -0.4, -0.5])
    z = np.array([1.0, 1.1, 0.9, 1.2, 0.8])
    data = SCGInput(
        timestamps_s=timestamps,
        x=x,
        y=y,
        z=z,
        metadata=_metadata(),
    )
    np.testing.assert_array_equal(data.timestamps_s, timestamps)
    np.testing.assert_array_equal(data.x, x)
    np.testing.assert_array_equal(data.y, y)
    np.testing.assert_array_equal(data.z, z)
    assert data.n_samples == 5
    assert data.n_missing == 0
    assert data.time_span_s == pytest.approx(0.061)
    np.testing.assert_array_equal(data.axis("x"), x)
    with pytest.raises(ValueError):
        data.axis("magnitude")

    # Caller arrays are copied and the contract arrays are read-only.
    x[0] = 99.0
    assert data.x[0] == 0.1
    with pytest.raises(ValueError):
        data.x[0] = 42.0
    with pytest.raises(ValueError):
        data.timestamps_s[0] = 0.0
    with pytest.raises(ValueError):
        data.missing_mask[0] = True


def test_empty_input_is_structurally_valid():
    data = SCGInput(
        timestamps_s=np.empty(0, dtype=np.float64),
        x=np.empty(0),
        y=np.empty(0),
        z=np.empty(0),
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
    timestamps = np.array([0.0, 0.01, 0.02, 0.03, 0.04])
    x = np.array([0.1, np.nan, 0.3, np.nan, 0.5])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    mask = np.array([False, True, False, True, False])
    data = SCGInput(
        timestamps_s=timestamps,
        x=x,
        y=y,
        z=z,
        metadata=_metadata(),
        missing_mask=mask,
    )
    assert data.n_missing == 2
    np.testing.assert_array_equal(data.missing_mask, mask)
    assert np.isnan(data.x[1]) and np.isnan(data.x[3])
    # Present samples are untouched; the masked slots remain in place.
    assert data.x[0] == 0.1 and data.x[2] == 0.3 and data.x[4] == 0.5


def test_all_missing_boundary_is_accepted_by_input_contract():
    timestamps = np.array([0.0, 0.01])
    data = SCGInput(
        timestamps_s=timestamps,
        x=np.array([np.nan, np.nan]),
        y=np.array([np.nan, np.nan]),
        z=np.array([np.nan, np.nan]),
        metadata=_metadata(),
        missing_mask=np.array([True, True]),
    )
    assert data.n_missing == 2


def test_nonfinite_signal_without_missing_flag_is_rejected():
    with pytest.raises(SCGInputError) as info:
        SCGInput(
            timestamps_s=np.array([0.0, 0.01]),
            x=np.array([0.0, np.nan]),
            y=np.array([0.0, 0.0]),
            z=np.array([0.0, 0.0]),
            metadata=_metadata(),
        )
    assert info.value.code == "non_finite_signal"


def test_invalid_missing_mask_dtype_and_shape_are_rejected():
    with pytest.raises(SCGInputError) as info:
        _input(missing_mask=np.array([0, 0, 0, 0, 0], dtype=np.int64))
    assert info.value.code == "invalid_missing_mask"
    with pytest.raises(SCGInputError) as info:
        _input(missing_mask=np.array([False, False, True]))
    assert info.value.code == "invalid_missing_mask"


def test_irregular_and_gapped_timestamps_are_preserved_without_resampling():
    timestamps = np.array([0.0, 0.013, 0.017, 0.08, 4.0, 4.011, 4.5])
    data = _input(timestamps=timestamps)
    np.testing.assert_array_equal(data.timestamps_s, timestamps)
    assert data.time_span_s == pytest.approx(4.5)
    assert np.max(np.diff(data.timestamps_s)) == pytest.approx(4.0 - 0.08)
    assert np.min(np.diff(data.timestamps_s)) == pytest.approx(0.004)


def test_interruptions_are_preserved_and_validated():
    interruption = SensorInterruption(1.0, 2.0, "sensor_paused")
    data = _input(
        timestamps=np.array([0.0, 0.5, 2.5, 3.0]),
        interruptions=(interruption, SensorInterruption(4.0, 4.5, "unrelated")),
    )
    assert data.interruptions == (
        interruption,
        SensorInterruption(4.0, 4.5, "unrelated"),
    )

    with pytest.raises(SCGInputError) as info:
        SensorInterruption(2.0, 2.0, "bad")
    assert info.value.code == "invalid_interruption"
    with pytest.raises(SCGInputError) as info:
        SensorInterruption(float("nan"), 2.0, "bad")
    assert info.value.code == "invalid_interruption"
    with pytest.raises(SCGInputError) as info:
        SensorInterruption(1.0, 2.0, "")
    assert info.value.code == "invalid_interruption"
    with pytest.raises(SCGInputError) as info:
        _input(
            interruptions=(
                SensorInterruption(2.0, 3.0, "b"),
                SensorInterruption(1.0, 2.5, "a"),
            )
        )
    assert info.value.code == "invalid_interruption"
    with pytest.raises(SCGInputError) as info:
        _input(interruptions=(object(),))  # type: ignore[arg-type]
    assert info.value.code == "invalid_interruption"


@pytest.mark.parametrize(
    "timestamps,code",
    [
        ([0.0, np.nan], "non_finite_timestamps"),
        ([0.0, np.inf], "non_finite_timestamps"),
        ([0.0, 0.02, 0.01], "non_monotonic_timestamps"),
        ([0.0, 0.01, 0.01], "duplicate_timestamps"),
    ],
)
def test_invalid_timestamps_have_stable_codes(timestamps, code):
    with pytest.raises(SCGInputError) as info:
        _input(timestamps=np.asarray(timestamps, dtype=np.float64))
    assert info.value.code == code


@pytest.mark.parametrize(
    "overrides",
    [
        {"x": [0.0, 0.1, 0.2, 0.3]},
        {"y": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]},
    ],
)
def test_axis_length_mismatch_is_rejected(overrides):
    timestamps = np.arange(5, dtype=np.float64) / 100.0
    values = {
        "timestamps_s": timestamps,
        "x": np.zeros(5),
        "y": np.zeros(5),
        "z": np.zeros(5),
        "metadata": _metadata(),
    }
    values.update(overrides)
    with pytest.raises(SCGInputError) as info:
        SCGInput(**values)
    assert info.value.code == "shape_mismatch"


def test_non_1d_complex_and_non_numeric_signal_are_rejected():
    timestamps = np.arange(3, dtype=np.float64) / 100.0
    base = {
        "timestamps_s": timestamps,
        "x": np.zeros(3),
        "y": np.zeros(3),
        "z": np.zeros(3),
        "metadata": _metadata(),
    }
    with pytest.raises(SCGInputError) as info:
        SCGInput(**{**base, "x": np.zeros((3, 1))})
    assert info.value.code == "invalid_signal_shape"
    with pytest.raises(SCGInputError) as info:
        SCGInput(**{**base, "x": np.zeros(3, dtype=np.complex128)})
    assert info.value.code == "invalid_signal_shape"
    with pytest.raises(SCGInputError) as info:
        SCGInput(**{**base, "x": ["a", "b", "c"]})
    assert info.value.code == "invalid_signal_shape"


def test_timestamp_dimension_is_rejected():
    with pytest.raises(SCGInputError) as info:
        SCGInput(
            timestamps_s=np.zeros((2, 2)),
            x=np.zeros(2),
            y=np.zeros(2),
            z=np.zeros(2),
            metadata=_metadata(),
        )
    assert info.value.code == "invalid_timestamps"


def test_metadata_units_are_explicit_and_g_is_supported():
    assert _metadata(acceleration_units="g").acceleration_units == "g"
    with pytest.raises(SCGInputError) as info:
        _metadata(acceleration_units="")
    assert info.value.code == "invalid_metadata"
    with pytest.raises(SCGInputError) as info:
        _metadata(acceleration_units="counts")
    assert info.value.code == "invalid_metadata"


@pytest.mark.parametrize("value", [0.0, -100.0, float("nan"), float("inf"), True])
def test_invalid_nominal_sampling_rate_is_rejected(value):
    with pytest.raises(SCGInputError) as info:
        _metadata(nominal_sampling_rate_hz=value)
    assert info.value.code == "invalid_metadata"


def test_empty_optional_metadata_strings_and_wrong_metadata_type_are_rejected():
    with pytest.raises(SCGInputError) as info:
        _metadata(sensor_name="   ")
    assert info.value.code == "invalid_metadata"
    with pytest.raises(SCGInputError) as info:
        SCGInput(
            timestamps_s=np.arange(2, dtype=np.float64),
            x=np.zeros(2),
            y=np.zeros(2),
            z=np.zeros(2),
            metadata={"acceleration_units": "m/s^2"},  # type: ignore[arg-type]
        )
    assert info.value.code == "invalid_metadata"


def test_saturated_like_values_pass_through_unchanged_for_quality_stage():
    # The input contract preserves data and does not pretend to assess quality.
    timestamps = np.arange(6, dtype=np.float64) / 100.0
    data = SCGInput(
        timestamps_s=timestamps,
        x=np.full(6, 2.0),
        y=np.array([2.0, 2.0, 2.0, 2.0, 2.0, 1.0]),
        z=np.linspace(-1.0, 1.0, 6),
        metadata=_metadata(),
    )
    np.testing.assert_array_equal(data.x, np.full(6, 2.0))
    np.testing.assert_array_equal(data.y, np.array([2.0, 2.0, 2.0, 2.0, 2.0, 1.0]))
