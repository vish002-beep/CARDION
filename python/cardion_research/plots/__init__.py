"""Figure generation.

All figures are rendered with the non-interactive Agg backend and carry an
explicit note that the analysis is exploratory.
"""

from .dataset_plots import (
    amplitude_vs_rate,
    candidate_rate_by_run,
    coverage_by_run,
    disposition_counts,
    duration_distribution,
    flag_counts,
    runtime_by_run,
    sample_count_distribution,
    sampling_rate_distribution,
)
from .signal_plots import (
    causal_vs_zero_phase,
    duplicate_sample_evidence,
    gap_evidence,
    make_signal_figures,
    preprocessing_chain,
    select_exemplars,
    spectrum_comparison,
    variant_comparison,
)
from .style import EXPLORATORY_NOTE, apply_style, save_figure

__all__ = [
    "EXPLORATORY_NOTE",
    "amplitude_vs_rate",
    "apply_style",
    "candidate_rate_by_run",
    "causal_vs_zero_phase",
    "coverage_by_run",
    "disposition_counts",
    "duplicate_sample_evidence",
    "duration_distribution",
    "flag_counts",
    "gap_evidence",
    "make_signal_figures",
    "preprocessing_chain",
    "runtime_by_run",
    "sample_count_distribution",
    "sampling_rate_distribution",
    "save_figure",
    "select_exemplars",
    "spectrum_comparison",
    "variant_comparison",
]
