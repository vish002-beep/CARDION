"""Read-only dataset access: discovery, CSV parsing, metadata, hashing, manifest."""

from .csv_reader import SignalData, SignalFormatError, read_header, read_signal_csv
from .discovery import (
    DatasetNotFound,
    RecordingRef,
    discover_recordings,
    find_dataset_root,
    scan_unexpected,
)
from .metadata import MetadataError, RecordingMeta, read_general_metadata, read_recording_metadata

__all__ = [
    "DatasetNotFound",
    "MetadataError",
    "RecordingMeta",
    "RecordingRef",
    "SignalData",
    "SignalFormatError",
    "discover_recordings",
    "find_dataset_root",
    "read_general_metadata",
    "read_header",
    "read_recording_metadata",
    "read_signal_csv",
    "scan_unexpected",
]
