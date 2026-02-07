"""
Configuration and CLI argument parsing for training and serving.

Keeps all CLI-specific options and defaults in one place; callers receive
dataclasses and do not depend on argparse.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


def _infer_tuning_parallelism(
    num_threads: int | None,
    parallel_trials: int | None,
) -> tuple[int, int]:
    """Infer num_threads and parallel_trials from CPU count when not set."""
    total = os.cpu_count() or 32
    if num_threads is not None and parallel_trials is not None:
        return num_threads, parallel_trials
    if num_threads is None and parallel_trials is None:
        # Use ~4 parallel trials and give remaining cores to each trial
        num_threads = max(1, total // 4)
        parallel_trials = max(1, total // num_threads)
        return num_threads, parallel_trials
    if num_threads is None:
        num_threads = max(1, total // parallel_trials)
        return num_threads, parallel_trials
    parallel_trials = max(1, total // num_threads)
    return num_threads, parallel_trials


@dataclass(frozen=True)
class TrainConfig:
    """Immutable training run configuration."""

    data_path: Path
    output_dir: Path
    report_path: Path
    num_trials: int
    pivot_quantile: float
    num_trees: int
    num_threads: int
    parallel_trials: int
    hyperparameter_template: str | None

    @property
    def model_path(self) -> Path:
        return self.output_dir / "model.pkl"

    @property
    def preprocessor_path(self) -> Path:
        return self.output_dir / "preprocessor.pkl"


@dataclass(frozen=True)
class ServeConfig:
    """Immutable serve run configuration."""

    model_path: Path
    preprocessor_path: Path
    host: str
    port: int


def parse_train_args(argv: list[str] | None = None) -> TrainConfig:
    """Parse training CLI arguments into TrainConfig."""
    p = argparse.ArgumentParser(
        description="Train a YDF probability-of-default model with auto-tuning.",
    )
    p.add_argument("--data", type=Path, required=True, help="Path to training CSV.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for model.pkl and preprocessor.pkl.",
    )
    p.add_argument(
        "--num-trials",
        type=int,
        default=30,
        help="Hyperparameter tuning trials.",
    )
    p.add_argument(
        "--pivot-quantile",
        type=float,
        default=0.8,
        help="Quantile of loan_issue_date for leakage-free split pivot.",
    )
    p.add_argument(
        "--num-trees",
        type=int,
        default=200,
        help="Number of trees for GradientBoostedTreesLearner.",
    )
    p.add_argument(
        "--num-threads",
        type=int,
        default=None,
        metavar="N",
        help="Threads per trial (total ≈ parallel_trials × num_threads). Default: inferred from CPU count.",
    )
    p.add_argument(
        "--parallel-trials",
        type=int,
        default=None,
        metavar="N",
        help="Tuning trials to run in parallel. Default: inferred from CPU count.",
    )
    p.add_argument(
        "--template",
        type=str,
        default=None,
        metavar="NAME",
        choices=["better_defaultv1", "benchmark_rank1v1"],
        help="Use a YDF hyperparameter template (no tuning). better_defaultv1 or benchmark_rank1v1.",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Path for HTML evaluation report (default: <output-dir>/evaluation_report.html).",
    )
    args = p.parse_args(argv)

    num_threads, parallel_trials = _infer_tuning_parallelism(
        args.num_threads,
        args.parallel_trials,
    )
    report_path = args.report if args.report is not None else args.output_dir / "evaluation_report.html"
    return TrainConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        report_path=report_path,
        num_trials=args.num_trials,
        pivot_quantile=args.pivot_quantile,
        num_trees=args.num_trees,
        num_threads=num_threads,
        parallel_trials=parallel_trials,
        hyperparameter_template=args.template,
    )


def parse_serve_args(argv: list[str] | None = None) -> ServeConfig:
    """Parse serve CLI arguments into ServeConfig."""
    p = argparse.ArgumentParser(
        description="Serve the probability-of-default model via FastAPI.",
    )
    p.add_argument("--model", type=Path, required=True, help="Path to model.pkl.")
    p.add_argument("--preprocessor", type=Path, required=True, help="Path to preprocessor.pkl.")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    p.add_argument("--port", type=int, default=8000, help="Bind port.")
    args = p.parse_args(argv)

    return ServeConfig(
        model_path=args.model,
        preprocessor_path=args.preprocessor,
        host=args.host,
        port=args.port,
    )
