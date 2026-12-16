"""Command orchestration.

Each stage writes its own artefacts and its own ``run_metadata.json``. Nothing
is computed in memory that is not also persisted, so a later stage can be
re-run from disk without repeating earlier work.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from .analysis.benchmark import run_benchmark, write_benchmark
from .analysis.recording import KNOWN_VARIANTS
from .analysis.summaries import manifest_overview, markdown_table, write_summaries
from .config import Config, ConfigError, load_config
from .io.discovery import (
    DatasetNotFound,
    discover_recordings,
    find_dataset_root,
    scan_unexpected,
    subject_directories,
)
from .io.hashing import tree_signature
from .io.manifest import build_manifest, manifest_digest, read_manifest, write_manifest
from .io.metadata import MetadataError, read_general_metadata
from .plots.dataset_plots import (
    amplitude_vs_rate,
    candidate_rate_by_run,
    coverage_by_run,
    disposition_counts,
    duration_distribution,
    flag_counts,
    runtime_by_run,
    run_spread_example,
    sample_count_distribution,
    sampling_rate_distribution,
)
from .plots.signal_plots import make_signal_figures
from .runmeta import capture, write_run_metadata


class PipelineError(RuntimeError):
    """Raised when a stage cannot run because a prerequisite is missing."""


@dataclass(frozen=True)
class Paths:
    project_root: Path
    python_root: Path
    configs_dir: Path
    artifacts: Path
    figures: Path

    @property
    def manifests(self) -> Path:
        return self.artifacts / "manifests"

    @property
    def qc(self) -> Path:
        return self.artifacts / "qc"

    @property
    def benchmark(self) -> Path:
        return self.artifacts / "benchmark"

    @property
    def plots(self) -> Path:
        return self.artifacts / "plots"

    @property
    def logs(self) -> Path:
        return self.artifacts / "logs"


def resolve_paths(python_root: Path, config: Config) -> Paths:
    python_root = Path(python_root).resolve()
    project_root = python_root.parent
    return Paths(
        project_root=project_root,
        python_root=python_root,
        configs_dir=python_root / "configs",
        artifacts=project_root / config.base.artifacts_dir,
        figures=project_root / config.base.figures_dir,
    )


def _progress(label: str, every: int = 25) -> Callable[[int, int, str], None]:
    def report(position: int, total: int, key: str) -> None:
        if position == 1 or position == total or position % every == 0:
            print(f"  {label} {position}/{total}  {key}", flush=True)

    return report


def _dataset_state(dataset_root: Path) -> dict:
    """Content signature over the whole dataset tree.

    Used to prove the run did not modify the dataset. Recomputed at the end of
    a command rather than trusted.
    """
    signature = tree_signature(dataset_root, include_content=True)
    signature["path"] = str(dataset_root)
    return signature


def _subject_table(manifest: pd.DataFrame, config: Config, dataset_root: Path) -> pd.DataFrame:
    """Participant-level table, joined from manifest and general metadata.

    Height and weight are retained as raw strings because the dataset mixes
    units; normalising them silently would create a false precision.
    """
    rows: dict[str, dict] = {}
    for ref in discover_recordings(dataset_root, config.base):
        if ref.subject_id in rows or ref.general_meta_path is None:
            continue
        try:
            general = read_general_metadata(ref.general_meta_path)
        except MetadataError:
            rows[ref.subject_id] = {"subject_id": ref.subject_id, "metadata_error": True}
            continue
        rows[ref.subject_id] = {
            "subject_id": ref.subject_id,
            "metadata_error": False,
            **general,
        }

    for subject_id in manifest["subject_id"].unique():
        rows.setdefault(subject_id, {"subject_id": subject_id, "metadata_error": True})

    frame = pd.DataFrame(list(rows.values())).sort_values("subject_id", kind="stable")
    counts = manifest.groupby("subject_id").agg(
        recordings=("recording_key", "size"),
        sessions=("session_id", "nunique"),
    )
    return frame.merge(counts, left_on="subject_id", right_index=True, how="left").reset_index(drop=True)


def stage_manifest(paths: Paths, config: Config, dataset_root: Path, hash_files: bool = True) -> pd.DataFrame:
    paths.manifests.mkdir(parents=True, exist_ok=True)

    before = _dataset_state(dataset_root)
    refs = discover_recordings(dataset_root, config.base)
    print(f"Manifest: {len(refs)} recording folders discovered", flush=True)

    frame, diagnostics = build_manifest(
        refs,
        config.base,
        config.qc,
        hash_files=hash_files,
        progress=_progress("hashed", every=25),
    )
    written = write_manifest(frame, paths.manifests)

    subjects = _subject_table(frame, config, dataset_root)
    subjects_path = paths.manifests / "subjects.parquet"
    subjects.to_parquet(subjects_path, index=False)
    subjects.to_csv(paths.manifests / "subjects.csv", index=False, encoding="utf-8")

    after = _dataset_state(dataset_root)
    unexpected = scan_unexpected(dataset_root, config.base)
    overview = manifest_overview(frame)

    payload = capture(
        paths.project_root,
        extra={
            "stage": "manifest",
            "dataset_root": str(dataset_root),
            "dataset_signature_before": before,
            "dataset_signature_after": after,
            "dataset_unchanged": before["digest"] == after["digest"],
            "config_digest": config.digest(),
            "config": config.to_dict(),
            "manifest_digest": manifest_digest(frame),
            "overview": overview,
            "diagnostics": diagnostics,
            "unexpected_entries": [str(p) for p in unexpected[:200]],
            "n_unexpected_entries": len(unexpected),
            "outputs": {name: str(path) for name, path in written.items()},
            "subjects_table": str(subjects_path),
            "hash_files": hash_files,
        },
    )
    write_run_metadata(paths.logs / "manifest_run_metadata.json", payload)

    if before["digest"] != after["digest"]:
        raise PipelineError(
            "dataset content changed during the manifest stage; refusing to continue"
        )

    print(f"Manifest written: {written['parquet']}", flush=True)
    print(f"  recordings={overview['n_recordings']} subjects={overview['n_subjects']} "
          f"excluded={overview['n_excluded']}", flush=True)
    return frame


def load_manifest_or_fail(paths: Paths) -> pd.DataFrame:
    path = paths.manifests / "recordings.parquet"
    if not path.is_file():
        raise PipelineError(
            f"manifest not found at {path}; run the 'manifest' command first"
        )
    return read_manifest(path)


def stage_qc(paths: Paths, config: Config, manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    paths.qc.mkdir(parents=True, exist_ok=True)
    tables = write_summaries(manifest, pd.DataFrame(), paths.qc)
    overview = manifest_overview(manifest)

    payload = capture(
        paths.project_root,
        extra={
            "stage": "qc",
            "config_digest": config.digest(),
            "qc_config": config.to_dict()["qc"],
            "overview": overview,
            "manifest_digest": manifest_digest(manifest),
            "n_excluded": int((manifest["disposition"] == "excluded").sum()),
            "exclusion_reasons": (
                manifest.loc[manifest["disposition"] == "excluded", "exclusion_reason"]
                .value_counts()
                .to_dict()
            ),
            "outputs": {name: str(paths.qc / f"{name}.csv") for name in tables},
        },
    )
    write_run_metadata(paths.logs / "qc_run_metadata.json", payload)

    print(f"QC tables written to {paths.qc}", flush=True)
    print(markdown_table(tables["disposition"]), flush=True)
    return tables


def stage_benchmark(paths: Paths, config: Config, manifest: pd.DataFrame) -> pd.DataFrame:
    unknown = sorted({spec.variant for spec in config.runs} - set(KNOWN_VARIANTS))
    if unknown:
        raise ConfigError(f"benchmark grid names unknown variants: {unknown}")

    paths.benchmark.mkdir(parents=True, exist_ok=True)
    analyzable = int((manifest["disposition"] != "excluded").sum())
    print(
        f"Benchmark: {len(config.runs)} runs x {analyzable} analyzable recordings "
        f"= {len(config.runs) * analyzable} evaluations",
        flush=True,
    )

    frame = run_benchmark(manifest, config, progress=_progress("recordings", every=25))
    written = write_benchmark(frame, paths.benchmark)

    status_counts = frame["status"].value_counts().to_dict()
    payload = capture(
        paths.project_root,
        extra={
            "stage": "benchmark",
            "config_digest": config.digest(),
            "dsp_config": config.to_dict()["dsp"],
            "runs": [spec.__dict__ for spec in config.runs],
            "n_evaluations": int(len(frame)),
            "status_counts": status_counts,
            "manifest_digest": manifest_digest(manifest),
            "outputs": {name: str(path) for name, path in written.items()},
        },
    )
    write_run_metadata(paths.logs / "benchmark_run_metadata.json", payload)

    print(f"Benchmark written: {written['parquet']}", flush=True)
    print(f"  status counts: {status_counts}", flush=True)
    return frame


def stage_plots(
    paths: Paths,
    config: Config,
    manifest: pd.DataFrame,
    benchmark: pd.DataFrame | None,
) -> dict[str, Path]:
    paths.plots.mkdir(parents=True, exist_ok=True)
    tables = write_summaries(
        manifest,
        benchmark if benchmark is not None else pd.DataFrame(),
        paths.qc,
        paths.benchmark,
    )

    produced: dict[str, Path] = {}
    produced["sampling_rate_distribution"] = sampling_rate_distribution(
        manifest, paths.plots / "sampling_rate_distribution.png"
    )
    produced["duration_distribution"] = duration_distribution(
        manifest, paths.plots / "duration_distribution.png"
    )
    produced["sample_count_distribution"] = sample_count_distribution(
        manifest, paths.plots / "sample_count_distribution.png"
    )
    produced["disposition_counts"] = disposition_counts(manifest, paths.plots / "disposition_counts.png")
    produced["flag_counts"] = flag_counts(tables["flags"], manifest, paths.plots / "flag_counts.png")
    produced["amplitude_vs_rate"] = amplitude_vs_rate(manifest, paths.plots / "amplitude_vs_rate.png")

    if "variant" in tables and not tables["variant"].empty:
        produced["candidate_rate_by_run"] = candidate_rate_by_run(
            tables["variant"], paths.plots / "candidate_rate_by_run.png"
        )
        produced["runtime_by_run"] = runtime_by_run(tables["variant"], paths.plots / "runtime_by_run.png")
        produced["coverage_by_run"] = coverage_by_run(tables["variant"], paths.plots / "coverage_by_run.png")

    if benchmark is not None and not benchmark.empty:
        produced["run_spread_example"] = run_spread_example(
            benchmark, paths.plots / "run_spread_example.png"
        )

    produced.update(
        make_signal_figures(
            manifest,
            config,
            paths.plots,
            paths.plots / "exemplar_selection.json",
        )
    )

    # Curated copies for the report. Kept separate from the regenerable pool.
    paths.figures.mkdir(parents=True, exist_ok=True)
    curated = {
        "sampling_rate_distribution",
        "duration_distribution",
        "disposition_counts",
        "flag_counts",
        "candidate_rate_by_run",
        "run_spread_example",
        "preprocessing_chain",
        "variant_comparison",
        "spectrum_comparison",
        "duplicated_samples",
        "gap_evidence",
        "causal_vs_zero_phase",
        "sample_count_distribution",
    }
    copied: dict[str, str] = {}
    for name, path in produced.items():
        if name not in curated:
            continue
        target = paths.figures / Path(path).name
        shutil.copyfile(path, target)
        copied[name] = str(target)

    payload = capture(
        paths.project_root,
        extra={
            "stage": "plots",
            "config_digest": config.digest(),
            "figures": {name: str(path) for name, path in produced.items()},
            "curated_figures": copied,
            "manifest_digest": manifest_digest(manifest),
        },
    )
    write_run_metadata(paths.logs / "plots_run_metadata.json", payload)

    print(f"Figures written to {paths.plots} ({len(produced)})", flush=True)
    print(f"Curated copies in {paths.figures} ({len(copied)})", flush=True)
    return produced


def stage_verify(paths: Paths, config: Config, dataset_root: Path) -> dict:
    """Recompute the dataset signature, compare it with the manifest run, persist the check.

    A mismatch is fatal: the metadata is written first so the failed check is
    auditable, then ``PipelineError`` is raised (the CLI maps this to exit code
    4). Verification is read-only with respect to the dataset and the manifest.
    """
    paths.logs.mkdir(parents=True, exist_ok=True)
    log_path = paths.logs / "manifest_run_metadata.json"
    metadata_path = paths.logs / "verify_run_metadata.json"

    if not log_path.is_file():
        message = "no manifest run metadata found; run the 'manifest' command first"
        payload = capture(
            paths.project_root,
            extra={
                "stage": "verify",
                "config_digest": config.digest(),
                "config": config.to_dict(),
                "dataset_root": str(dataset_root),
                "manifest_run_metadata_path": str(log_path),
                "verification_outcome": "error",
                "unchanged": False,
                "error": message,
                "outputs": {"metadata": str(metadata_path)},
            },
        )
        write_run_metadata(metadata_path, payload)
        raise PipelineError(message)

    with log_path.open("r", encoding="utf-8") as handle:
        stored = json.load(handle)

    current = _dataset_state(dataset_root)
    recorded = stored.get("dataset_signature_before", {}) or {}
    unchanged = current["digest"] == recorded.get("digest")
    outcome = "passed" if unchanged else "failed"
    failure_message = None
    if not unchanged:
        failure_message = (
            "dataset integrity verification failed: current tree digest "
            f"{current['digest']} does not match manifest digest "
            f"{recorded.get('digest')}; refusing to report success"
        )
    result = {
        "dataset_root": str(dataset_root),
        "recorded_digest": recorded.get("digest"),
        "current_digest": current["digest"],
        "digest_matches": unchanged,
        "unchanged": unchanged,
        "verification_outcome": outcome,
        "n_files_recorded": recorded.get("n_files"),
        "n_files_current": current["n_files"],
        "n_directories_recorded": recorded.get("n_dirs"),
        "n_directories_current": current["n_dirs"],
        "total_bytes_recorded": recorded.get("total_bytes"),
        "total_bytes_current": current["total_bytes"],
        "manifest_run_metadata_path": str(log_path),
        "manifest_run_timestamp_utc": stored.get("timestamp_utc"),
        "recorded_manifest_digest": stored.get("manifest_digest"),
        "hash_algorithm": "sha256",
        "check_method": (
            "SHA-256 tree signature over relative paths, sizes and file contents "
            "compared with dataset_signature_before in manifest_run_metadata.json"
        ),
        "error": failure_message,
    }
    payload = capture(
        paths.project_root,
        extra={
            "stage": "verify",
            "config_digest": config.digest(),
            "config": config.to_dict(),
            **result,
            "outputs": {"metadata": str(metadata_path)},
        },
    )
    write_run_metadata(metadata_path, payload)

    print(f"Dataset unchanged since manifest: {unchanged}", flush=True)
    if not unchanged:
        print(f"  recorded: {result['recorded_digest']}", flush=True)
        print(f"  current : {result['current_digest']}", flush=True)
        print(f"  verification metadata written to {metadata_path}", flush=True)
        raise PipelineError(failure_message)
    print(f"  verification metadata written to {metadata_path}", flush=True)
    return result


def load_all_config(python_root: Path) -> Config:
    configs_dir = Path(python_root) / "configs"
    return load_config(configs_dir)


__all__ = [
    "DatasetNotFound",
    "Paths",
    "PipelineError",
    "load_all_config",
    "load_manifest_or_fail",
    "resolve_paths",
    "stage_benchmark",
    "stage_manifest",
    "stage_plots",
    "stage_qc",
    "stage_verify",
]
