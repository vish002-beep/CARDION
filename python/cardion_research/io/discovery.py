"""Dataset and recording discovery.

Paths are discovered and validated, never assumed. A candidate root is only
accepted when it actually contains subject directories matching the expected
layout.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..config import BaseConfig


class DatasetNotFound(RuntimeError):
    """Raised when no candidate path looks like the MSCardio dataset."""


@dataclass(frozen=True)
class RecordingRef:
    """One recording folder in the dataset."""

    recording_key: str
    subject_id: str
    recording_id: str
    directory: Path
    scg_path: Path | None
    uncal_path: Path | None
    recording_meta_path: Path | None
    general_meta_path: Path | None

    @property
    def has_scg(self) -> bool:
        return self.scg_path is not None


def find_dataset_root(
    project_root: Path,
    base: BaseConfig,
    override: str | Path | None = None,
) -> Path:
    """Locate the dataset root, validating each candidate.

    Raises DatasetNotFound listing every candidate tried, so a missing dataset
    is reported rather than silently producing an empty pipeline.
    """
    project_root = Path(project_root)
    tried: list[str] = []

    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    env = os.environ.get("CARDION_DATASET_ROOT")
    if env:
        candidates.append(Path(env))
    for rel in base.dataset_candidates:
        candidates.append(project_root / rel)

    for candidate in candidates:
        resolved = candidate if candidate.is_absolute() else (project_root / candidate)
        tried.append(str(resolved))
        if not resolved.is_dir():
            continue
        subjects = [
            entry
            for entry in resolved.iterdir()
            if entry.is_dir() and entry.name.startswith(base.required_subdir_prefix)
        ]
        if len(subjects) >= base.min_subject_dirs:
            return resolved

    raise DatasetNotFound(
        "No MSCardio-like dataset root found. Candidates tried:\n  "
        + "\n  ".join(tried)
        + "\nSet --dataset-root or CARDION_DATASET_ROOT to override."
    )


def discover_recordings(dataset_root: Path, base: BaseConfig) -> list[RecordingRef]:
    """Enumerate every recording folder under the dataset root.

    Discovery is deterministic (sorted) and does not filter anything out.
    Missing files are represented as ``None`` so the manifest can record them.
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise DatasetNotFound(f"dataset root is not a directory: {dataset_root}")

    refs: list[RecordingRef] = []
    subject_dirs = sorted(
        entry
        for entry in dataset_root.iterdir()
        if entry.is_dir() and entry.name.startswith(base.required_subdir_prefix)
    )
    for subject_dir in subject_dirs:
        subject_id = subject_dir.name
        general_meta = subject_dir / base.general_metadata
        recording_dirs = sorted(
            entry
            for entry in subject_dir.iterdir()
            if entry.is_dir() and entry.name.startswith("Recording_")
        )
        for recording_dir in recording_dirs:
            scg = recording_dir / base.primary_file
            uncal = recording_dir / base.raw_file
            rec_meta = recording_dir / base.recording_metadata
            refs.append(
                RecordingRef(
                    recording_key=f"{subject_id}/{recording_dir.name}",
                    subject_id=subject_id,
                    recording_id=recording_dir.name,
                    directory=recording_dir,
                    scg_path=scg if scg.is_file() else None,
                    uncal_path=uncal if uncal.is_file() else None,
                    recording_meta_path=rec_meta if rec_meta.is_file() else None,
                    general_meta_path=general_meta if general_meta.is_file() else None,
                )
            )
    return refs


def scan_unexpected(dataset_root: Path, base: BaseConfig) -> list[Path]:
    """Return entries that do not match the documented dataset layout.

    Used for reporting only; nothing is deleted or moved.
    """
    dataset_root = Path(dataset_root)
    unexpected: list[Path] = []
    if not dataset_root.is_dir():
        return unexpected

    for entry in sorted(dataset_root.iterdir()):
        if entry.is_dir() and entry.name.startswith(base.required_subdir_prefix):
            continue
        unexpected.append(entry)

    for subject_dir in sorted(
        p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith(base.required_subdir_prefix)
    ):
        for entry in sorted(subject_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("Recording_"):
                for child in sorted(entry.iterdir()):
                    if child.name not in {
                        base.primary_file,
                        base.raw_file,
                        base.recording_metadata,
                    }:
                        unexpected.append(child)
            elif entry.name == base.general_metadata:
                continue
            else:
                unexpected.append(entry)
    return unexpected


def subject_directories(dataset_root: Path, base: BaseConfig) -> Iterable[Path]:
    return sorted(
        entry
        for entry in Path(dataset_root).iterdir()
        if entry.is_dir() and entry.name.startswith(base.required_subdir_prefix)
    )
