"""Safe CSV ingestion for SCG recordings.

The reader is deliberately strict: anything that would silently change the
meaning of the data (missing columns, unparsable numbers, non-finite values)
raises ``SignalFormatError`` so the caller can record the reason instead of
dropping the recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_REQUIRED_COLUMNS: tuple[str, ...] = ("time", "seconds_elapsed", "x", "y", "z")
_MIN_VALID_EPOCH_NS = 10**17  # ~1973; guards against seconds/us/ms unit mix-ups


class SignalFormatError(ValueError):
    """Raised when a signal CSV cannot be interpreted as expected."""

    def __init__(self, message: str, path: Path | None = None) -> None:
        self.message = message
        self.path = Path(path) if path is not None else None
        prefix = f"{self.path.name}: " if self.path is not None else ""
        super().__init__(f"{prefix}{message}")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.args[0]


@dataclass(frozen=True)
class SignalData:
    """Column-oriented representation of one SCG recording."""

    time_ns: np.ndarray
    seconds_elapsed: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    columns: tuple[str, ...]
    path: Path | None = None

    @property
    def n(self) -> int:
        return int(self.time_ns.size)

    def stacked(self) -> np.ndarray:
        """Return an ``(n, 3)`` array of the accelerometer axes."""
        return np.column_stack((self.x, self.y, self.z))

    def channel(self, name: str) -> np.ndarray:
        if name == "x":
            return self.x
        if name == "y":
            return self.y
        if name == "z":
            return self.z
        if name == "mag":
            return np.sqrt(self.x**2 + self.y**2 + self.z**2)
        raise ValueError(f"unknown channel {name!r}")


def read_header(path: Path) -> list[str]:
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            line = handle.readline()
    except FileNotFoundError as exc:
        raise SignalFormatError("file not found", path) from exc
    except UnicodeDecodeError as exc:
        raise SignalFormatError(f"not valid UTF-8 text: {exc}", path) from exc
    if not line.strip():
        raise SignalFormatError("file is empty", path)
    return [part.strip() for part in line.rstrip("\r\n").split(",")]


def read_signal_csv(
    path: Path,
    required_columns: tuple[str, ...] = DEFAULT_REQUIRED_COLUMNS,
) -> SignalData:
    """Read one SCG CSV into arrays.

    Raises
    ------
    SignalFormatError
        On empty files, missing columns, unparsable values, non-finite values,
        or timestamps that are obviously not nanosecond epochs.
    """
    path = Path(path)
    header = read_header(path)
    missing = [name for name in required_columns if name not in header]
    if missing:
        raise SignalFormatError(f"missing required column(s): {missing}", path)

    dtypes = {
        "time": "int64",
        "seconds_elapsed": "float64",
        "x": "float64",
        "y": "float64",
        "z": "float64",
    }
    try:
        frame = pd.read_csv(
            path,
            usecols=list(required_columns),
            dtype={name: dtypes[name] for name in required_columns if name in dtypes},
            encoding="utf-8-sig",
        )
    except (ValueError, TypeError) as exc:
        raise SignalFormatError(f"could not parse columns: {exc}", path) from exc
    except pd.errors.EmptyDataError as exc:
        raise SignalFormatError("file contains no data rows", path) from exc

    if frame.empty:
        raise SignalFormatError("file contains no data rows", path)

    time_ns = frame["time"].to_numpy(dtype=np.int64, copy=False)
    seconds = frame["seconds_elapsed"].to_numpy(dtype=np.float64, copy=False)
    x = frame["x"].to_numpy(dtype=np.float64, copy=False)
    y = frame["y"].to_numpy(dtype=np.float64, copy=False)
    z = frame["z"].to_numpy(dtype=np.float64, copy=False)

    for name, values in (
        ("seconds_elapsed", seconds),
        ("x", x),
        ("y", y),
        ("z", z),
    ):
        bad = int(np.count_nonzero(~np.isfinite(values)))
        if bad:
            raise SignalFormatError(f"column {name!r} contains {bad} non-finite value(s)", path)

    if int(time_ns.min()) <= 0:
        raise SignalFormatError("time column contains non-positive values", path)
    if int(time_ns.max()) < _MIN_VALID_EPOCH_NS:
        raise SignalFormatError(
            "time column is not in nanosecond epoch units (values too small)", path
        )

    return SignalData(
        time_ns=time_ns,
        seconds_elapsed=seconds,
        x=x,
        y=y,
        z=z,
        columns=tuple(required_columns),
        path=path,
    )
