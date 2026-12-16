"""Tests for the QC measurement helpers around motion."""

from __future__ import annotations

import numpy as np
import pytest

from cardion_research.qc.motion import (
    longest_valid_segment,
    motion_mask,
    motion_profile,
    valid_segments,
)


def test_motion_profile_flags_a_burst():
    fs = 100.0
    rng = np.random.default_rng(3)
    xyz = rng.normal(0.0, 0.02, size=(6000, 3))
    xyz[2000:2400] *= 40.0

    profile = motion_profile(xyz, fs, window_s=0.5, factor=3.0)
    assert profile.rms.size == xyz.shape[0]
    assert 0.0 < profile.motion_fraction < 0.3
    assert profile.motion_threshold > 0


def test_motion_mask_is_boolean_and_aligned():
    xyz = np.random.default_rng(4).normal(size=(3000, 3))
    mask = motion_mask(xyz, 100.0)
    assert mask.dtype == bool
    assert mask.size == 3000


@pytest.mark.parametrize("shape", [(10, 2), (10, 4)])
def test_motion_profile_rejects_wrong_shape(shape):
    with pytest.raises(ValueError, match="\\(n, 3\\)"):
        motion_profile(np.zeros(shape), 100.0)


def test_motion_profile_rejects_bad_rate():
    with pytest.raises(ValueError, match="fs_hz"):
        motion_profile(np.zeros((100, 3)), 0.0)


def test_valid_segments_returns_half_open_bounds():
    mask = np.array([True, False, False, True, False])
    assert valid_segments(mask) == [(1, 3), (4, 5)]


def test_valid_segments_respects_minimum_length():
    mask = np.array([True, False, True, False, False, False])
    assert valid_segments(mask) == [(1, 2), (3, 6)]
    assert valid_segments(mask, min_samples=2) == [(3, 6)]


def test_valid_segments_of_empty_mask():
    assert valid_segments(np.empty(0, dtype=bool)) == []


def test_longest_valid_segment_selection():
    mask = np.zeros(100, dtype=bool)
    mask[10:20] = True
    mask[40:80] = True
    assert longest_valid_segment(mask) == (20, 40)


def test_longest_valid_segment_none_when_all_motion():
    assert longest_valid_segment(np.ones(50, dtype=bool)) is None
