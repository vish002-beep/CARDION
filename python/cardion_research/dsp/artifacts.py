"""Motion-artifact rejection experiments.

Rejection rather than removal is the deliberate choice. Without an independent
noise reference, adaptive cancellation can delete the cardiac signal along with
the motion. Discarding a corrupted segment is honest; recovering one is not.

The consequence must be reported: rejection trades accuracy for coverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..qc.motion import longest_valid_segment, motion_mask, valid_segments


@dataclass(frozen=True)
class RejectionResult:
    mask: np.ndarray
    rejected_fraction: float
    segments: list[tuple[int, int]]
    selected: tuple[int, int] | None


def rejection_mask(
    xyz: np.ndarray,
    fs_hz: float,
    window_s: float = 0.5,
    factor: float = 3.0,
) -> np.ndarray:
    """``True`` where the sample is classified as motion and should be rejected."""
    return motion_mask(xyz, fs_hz, window_s=window_s, factor=factor)


def reject_and_select(
    xyz: np.ndarray,
    fs_hz: float,
    window_s: float = 0.5,
    factor: float = 3.0,
    min_segment_s: float = 10.0,
) -> RejectionResult:
    """Classify motion, then choose the longest usable contiguous segment."""
    mask = rejection_mask(xyz, fs_hz, window_s=window_s, factor=factor)
    min_samples = max(1, int(round(min_segment_s * fs_hz)))
    segments = valid_segments(mask, min_samples=min_samples)
    selected = longest_valid_segment(mask, min_samples=min_samples)
    rejected = float(np.count_nonzero(mask) / mask.size) if mask.size else 1.0
    return RejectionResult(
        mask=mask,
        rejected_fraction=rejected,
        segments=segments,
        selected=selected,
    )


def slice_segment(x: np.ndarray, segment: tuple[int, int] | None) -> np.ndarray:
    if segment is None:
        return np.empty(0, dtype=np.float64)
    start, stop = segment
    return np.asarray(x, dtype=np.float64)[start:stop]


def contiguous_segments(mask: np.ndarray, min_samples: int = 1) -> list[tuple[int, int]]:
    """Public alias for the segment finder, for readability at call sites."""
    return valid_segments(mask, min_samples=min_samples)
