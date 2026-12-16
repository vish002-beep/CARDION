"""Plot styling.

A single, quiet visual system: no decorative elements, no colour used for
emphasis in place of labels, and every figure carries an explicit note that it
is exploratory.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic

import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "ios": "#2b6cb0",
    "android": "#b7791f",
    "raw": "#718096",
    "filtered": "#2f855a",
    "variant_a": "#805ad5",
    "variant_b": "#c05621",
    "accent": "#c53030",
    "grid": "#cbd5e0",
    "ink": "#1a202c",
}

EXPLORATORY_NOTE = "Exploratory analysis. Not a validated heartbeat measurement."


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": "#4a5568",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_exploratory_note(fig: plt.Figure, note: str = EXPLORATORY_NOTE) -> None:
    fig.text(
        0.005,
        0.005,
        note,
        fontsize=6.5,
        color="#718096",
        ha="left",
        va="bottom",
    )


def save_figure(fig: plt.Figure, path: Path, note: str | None = EXPLORATORY_NOTE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if note:
        add_exploratory_note(fig, note)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "CARDION Phase 3"})
    plt.close(fig)
    return path
