"""Metadata readers for the MSCardio dataset.

Two things matter here:

* The recording timestamp is used only to derive an *estimated* session
  cluster, so that participant grouping can be joined by session as well as by
  subject. MSCardio does not provide a session identifier.
* Demographics are read for the participant table only. They are never copied
  into per-recording tables or into the report, to limit quasi-identifiers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd


class MetadataError(ValueError):
    """Raised when a metadata file exists but cannot be interpreted."""


@dataclass(frozen=True)
class RecordingMeta:
    recording_time_raw: str | None = None
    recording_timezone: str | None = None
    start_utc: datetime | None = None


def _load_json(path: Path) -> dict:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise MetadataError(f"metadata file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MetadataError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise MetadataError(f"expected a JSON object in {path}")
    return data


def read_recording_metadata(path: Path) -> RecordingMeta:
    data = _load_json(path)
    info = data.get("recording_info", {})
    if not isinstance(info, dict):
        raise MetadataError(f"recording_info is not an object in {path}")
    raw_time = info.get("recording_time")
    tz_name = info.get("recording_timezone")
    start_utc: datetime | None = None
    if isinstance(raw_time, str):
        parsed = _parse_recording_time(raw_time)
        if parsed is not None:
            start_utc = _to_utc(parsed, tz_name if isinstance(tz_name, str) else None)
    return RecordingMeta(
        recording_time_raw=raw_time if isinstance(raw_time, str) else None,
        recording_timezone=tz_name if isinstance(tz_name, str) else None,
        start_utc=start_utc,
    )


def _parse_recording_time(value: str) -> datetime | None:
    text = value.strip()
    for fmt in ("%Y-%m-%d_%H-%M-%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _to_utc(naive: datetime, tz_name: str | None) -> datetime | None:
    if tz_name:
        try:
            return naive.replace(tzinfo=ZoneInfo(tz_name)).astimezone(timezone.utc)
        except (ZoneInfoNotFoundError, ValueError):
            return None
    return None


def read_general_metadata(path: Path) -> dict:
    """Return a normalised participant/device record.

    Height and weight are kept as raw strings because the dataset mixes units
    and contains clearly invalid values. Normalising them here would hide that.
    """
    data = _load_json(path)
    info = data.get("general_info", {})
    if not isinstance(info, dict):
        raise MetadataError(f"general_info is not an object in {path}")

    def _text(key: str) -> str | None:
        value = info.get(key)
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    age_raw = info.get("Age")
    try:
        age = float(age_raw) if age_raw is not None else None
    except (TypeError, ValueError):
        age = None

    return {
        "sex": _text("Sex"),
        "race": _text("Race"),
        "age_years": age,
        "height_raw": _text("Height"),
        "weight_raw": _text("Weight"),
        "device_name": _text("device_name"),
        "platform": (_text("platform") or "").lower() or None,
    }


def read_subject_table(path: Path) -> pd.DataFrame:
    """Read the consolidated subject table, if present.

    Used only for cross-checking discovery against the dataset's own counts.
    """
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [c.strip() for c in frame.columns]
    return frame
