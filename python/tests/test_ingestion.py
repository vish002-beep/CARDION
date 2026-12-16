"""CSV ingestion: strict parsing, explicit failure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardion_research.io.csv_reader import SignalFormatError, read_header, read_signal_csv

from .conftest import synthetic_scg, uniform_timestamps, write_scg_csv


def test_reads_expected_columns(tmp_path: Path):
    xyz = synthetic_scg(duration_s=5.0)
    path = write_scg_csv(tmp_path / "scg.csv", xyz)
    data = read_signal_csv(path)
    assert data.n == xyz.shape[0]
    assert data.columns == ("time", "seconds_elapsed", "x", "y", "z")
    assert np.allclose(data.x, xyz[:, 0])
    assert np.allclose(data.z, xyz[:, 2])


def test_magnitude_channel_matches_manual_computation(tmp_path: Path):
    xyz = synthetic_scg(duration_s=3.0)
    path = write_scg_csv(tmp_path / "scg.csv", xyz)
    data = read_signal_csv(path)
    expected = np.sqrt(data.x**2 + data.y**2 + data.z**2)
    assert np.allclose(data.channel("mag"), expected)


def test_unknown_channel_raises(tmp_path: Path):
    path = write_scg_csv(tmp_path / "scg.csv", synthetic_scg(duration_s=2.0))
    data = read_signal_csv(path)
    with pytest.raises(ValueError, match="unknown channel"):
        data.channel("w")


def test_missing_column_is_reported(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text("time,seconds_elapsed,x,y\n1,0,0,0\n", encoding="utf-8")
    with pytest.raises(SignalFormatError, match="missing required column"):
        read_signal_csv(path)


def test_empty_file_is_reported(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(SignalFormatError, match="empty"):
        read_signal_csv(path)


def test_header_only_is_reported(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text("time,seconds_elapsed,x,y,z\n", encoding="utf-8")
    with pytest.raises(SignalFormatError, match="no data rows"):
        read_signal_csv(path)


def test_non_finite_value_is_reported(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text(
        "time,seconds_elapsed,x,y,z\n"
        "1700000000000000000,0.0,1.0,0.0,0.0\n"
        "1700000000010000000,0.01,nan,0.0,0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SignalFormatError, match="non-finite"):
        read_signal_csv(path)


def test_non_epoch_time_is_reported(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text(
        "time,seconds_elapsed,x,y,z\n"
        "0,0.0,1.0,0.0,0.0\n"
        "10000000,0.01,1.0,0.0,0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SignalFormatError):
        read_signal_csv(path)


def test_utf8_bom_header_is_accepted(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text(
        "\ufefftime,seconds_elapsed,x,y,z\n"
        "1700000000000000000,0.0,1.0,2.0,3.0\n"
        "1700000000010000000,0.01,1.0,2.0,3.0\n",
        encoding="utf-8",
    )
    data = read_signal_csv(path)
    assert data.n == 2
    assert data.columns[0] == "time"


def test_extra_columns_are_ignored(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text(
        "time,seconds_elapsed,x,y,z,comment\n"
        "1700000000000000000,0.0,1.0,2.0,3.0,note\n"
        "1700000000010000000,0.01,1.0,2.0,3.0,note\n",
        encoding="utf-8",
    )
    data = read_signal_csv(path)
    assert data.n == 2


def test_read_header_returns_stripped_names(tmp_path: Path):
    path = tmp_path / "scg.csv"
    path.write_text(" time , seconds_elapsed ,x,y,z\n1,0,0,0,0\n", encoding="utf-8")
    assert read_header(path) == ["time", "seconds_elapsed", "x", "y", "z"]


def test_stacked_shape(tmp_path: Path):
    xyz = synthetic_scg(duration_s=2.0)
    path = write_scg_csv(tmp_path / "scg.csv", xyz)
    data = read_signal_csv(path)
    assert data.stacked().shape == (xyz.shape[0], 3)


def test_time_values_round_trip_exactly(tmp_path: Path):
    xyz = synthetic_scg(duration_s=2.0)
    time_ns = uniform_timestamps(xyz.shape[0], 100.0)
    path = write_scg_csv(tmp_path / "scg.csv", xyz, time_ns)
    data = read_signal_csv(path)
    assert np.array_equal(data.time_ns, time_ns)
