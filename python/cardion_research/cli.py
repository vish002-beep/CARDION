"""Command-line entry point.

    python -m cardion_research <command> [options]

Commands are deliberately separate so a stage can be re-run without repeating
the expensive ones. Every command writes its own execution metadata.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .io.discovery import DatasetNotFound, find_dataset_root
from .io.manifest import read_manifest
from .pipeline import (
    PipelineError,
    load_manifest_or_fail,
    resolve_paths,
    stage_benchmark,
    stage_manifest,
    stage_plots,
    stage_qc,
    stage_verify,
)

DISCLAIMER = (
    "CARDION Phase 3 - experimental, non-medical research harness.\n"
    "Candidate peaks are not heartbeats. Nothing here is a clinical measurement."
)

COMMANDS = ("manifest", "qc", "benchmark", "plots", "all", "verify")


def _python_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cardion_research",
        description="CARDION Phase 3 signal-processing research pipeline (non-medical).",
    )
    parser.add_argument("command", choices=COMMANDS, help="stage to run")
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="explicit MSCardio dataset root; discovered automatically when omitted",
    )
    parser.add_argument(
        "--configs-dir",
        default=None,
        help="directory containing base.yaml, qc.yaml and dsp_variants.yaml",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="skip per-file content hashing in the manifest (much faster, weaker provenance)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress the research disclaimer banner",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.quiet:
        print(DISCLAIMER, flush=True)
        print("", flush=True)

    python_root = _python_root()
    configs_dir = Path(args.configs_dir).resolve() if args.configs_dir else python_root / "configs"

    try:
        config = load_config(configs_dir)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr, flush=True)
        return 2

    paths = resolve_paths(python_root, config)
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    paths.logs.mkdir(parents=True, exist_ok=True)

    try:
        dataset_root = find_dataset_root(paths.project_root, config.base, args.dataset_root)
    except DatasetNotFound as exc:
        print(f"dataset error: {exc}", file=sys.stderr, flush=True)
        return 3

    print(f"dataset root : {dataset_root}", flush=True)
    print(f"artefacts    : {paths.artifacts}", flush=True)
    print(f"config digest: {config.digest()[:16]}", flush=True)
    print("", flush=True)

    try:
        if args.command == "manifest":
            stage_manifest(paths, config, dataset_root, hash_files=not args.no_hash)
            return 0

        if args.command == "qc":
            manifest = load_manifest_or_fail(paths)
            stage_qc(paths, config, manifest)
            return 0

        if args.command == "benchmark":
            manifest = load_manifest_or_fail(paths)
            stage_benchmark(paths, config, manifest)
            return 0

        if args.command == "plots":
            manifest = load_manifest_or_fail(paths)
            benchmark_path = paths.benchmark / "benchmark_runs.parquet"
            benchmark = read_manifest(benchmark_path) if benchmark_path.is_file() else None
            if benchmark is None:
                print("note: benchmark results not found; plots will omit variant figures", flush=True)
            stage_plots(paths, config, manifest, benchmark)
            return 0

        if args.command == "verify":
            stage_verify(paths, config, dataset_root)
            return 0

        if args.command == "all":
            manifest = stage_manifest(paths, config, dataset_root, hash_files=not args.no_hash)
            stage_qc(paths, config, manifest)
            benchmark = stage_benchmark(paths, config, manifest)
            stage_plots(paths, config, manifest, benchmark)
            stage_verify(paths, config, dataset_root)
            print("", flush=True)
            print("All stages complete. Review documentation/PHASE_3_SIGNAL_PROCESSING_REPORT.md.",
                  flush=True)
            return 0

    except PipelineError as exc:
        print(f"pipeline error: {exc}", file=sys.stderr, flush=True)
        return 4
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr, flush=True)
        return 2

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
