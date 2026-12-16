"""Plot helpers.

Only selection and robustness logic is asserted here. Figures are not compared
pixel-wise. The point of these tests is that the recording shown in a figure is
derived from the data, never hard-coded, and that an empty benchmark table does
not raise.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from cardion_research.plots.dataset_plots import (
    candidate_rate_by_run,
    run_spread_example,
    widest_spread_recording,
)

RUN_IDS = ["V0_raw@mag", "V2_bandpass@mag", "V7_template@mag"]


def _runs() -> pd.DataFrame:
    rows = []
    for key, values in {
        "Subject_0001/Recording_001": [10.0, 12.0, 11.0],
        "Subject_0002/Recording_001": [20.0, 90.0, 55.0],
    }.items():
        for run_id, rate in zip(RUN_IDS, values):
            rows.append(
                {
                    "recording_key": key,
                    "run_id": run_id,
                    "status": "ok",
                    "candidate_peak_rate_per_min": rate,
                }
            )
    return pd.DataFrame(rows)


def test_widest_spread_recording_is_chosen_from_the_data():
    key, rows = widest_spread_recording(_runs())
    assert key == "Subject_0002/Recording_001"
    assert rows["candidate_peak_rate_per_min"].tolist() == [20.0, 55.0, 90.0]


def test_widest_spread_recording_ignores_skipped_runs():
    runs = _runs()
    runs.loc[runs["recording_key"] == "Subject_0002/Recording_001", "status"] = "skipped"
    key, _ = widest_spread_recording(runs)
    assert key == "Subject_0001/Recording_001"


def test_widest_spread_recording_prefers_recordings_with_all_runs():
    runs = _runs()
    extra = pd.DataFrame(
        [
            {
                "recording_key": "Subject_0003/Recording_001",
                "run_id": "V0_raw@mag",
                "status": "ok",
                "candidate_peak_rate_per_min": 1.0,
            },
            {
                "recording_key": "Subject_0003/Recording_001",
                "run_id": "V2_bandpass@mag",
                "status": "ok",
                "candidate_peak_rate_per_min": 190.0,
            },
        ]
    )
    key, rows = widest_spread_recording(pd.concat([runs, extra], ignore_index=True))
    assert key == "Subject_0002/Recording_001"
    assert len(rows) == len(RUN_IDS)


def test_empty_benchmark_tables_still_produce_a_figure(tmp_path):
    empty = pd.DataFrame()
    spread = run_spread_example(empty, tmp_path / "spread.png")
    rates = candidate_rate_by_run(empty, tmp_path / "rates.png")
    for path in (spread, rates):
        assert path.is_file()
        assert path.stat().st_size > 0


def test_run_spread_example_writes_a_figure(tmp_path):
    path = run_spread_example(_runs(), tmp_path / "spread.png")
    assert path.is_file()
    assert path.stat().st_size > 0


def test_missing_columns_yield_an_empty_selection():
    key, rows = widest_spread_recording(
        pd.DataFrame({"recording_key": ["a"], "run_id": ["r"]})
    )
    assert key == ""
    assert rows.empty
