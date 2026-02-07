"""
Training orchestration: load data, split, preprocess, train, report, save.

CLI entry point: main() parses args and delegates to run_train().
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import ydf

from probability_of_default import config
from probability_of_default.artifacts import save_artifacts
from probability_of_default.preprocessing import make_preprocessor, preprocess
from probability_of_default.report import run_ydf_analysis, write_evaluation_report
from probability_of_default.split import leakage_free_split


def run_train(cfg: config.TrainConfig) -> int:
    """Run a full training pipeline and write artifacts."""
    if not cfg.data_path.exists():
        print(f"Error: data file not found: {cfg.data_path}", file=sys.stderr)
        return 1

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg.data_path)
    print(f"Loaded {len(raw):,} rows from {cfg.data_path}")

    raw_train, raw_val = leakage_free_split(raw, pivot_quantile=cfg.pivot_quantile)
    print(f"Split: train {len(raw_train):,}, val {len(raw_val):,}")

    train_df, val_df = _prepare_datasets(raw_train, raw_val)
    if "default" not in train_df.columns:
        print("Error: preprocessing did not add 'default' label.", file=sys.stderr)
        return 1

    model = _train_model(train_df, cfg)
    print("Training finished.")

    preprocessor = make_preprocessor(passthrough_key="loan_id", add_default_label=False)

    if len(val_df) > 0:
        _log_validation_metrics(model, val_df)
        _write_reports(model, val_df, cfg)

    save_artifacts(model, preprocessor, cfg.output_dir)
    print(f"Saved model and preprocessor to {cfg.output_dir}")
    return 0


def _prepare_datasets(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preprocess train/val and return DataFrames ready for YDF (label int, no loan_id)."""
    train_df = preprocess(raw_train, passthrough_key=None, add_default_label=True)
    val_df = preprocess(raw_val, passthrough_key=None, add_default_label=True)
    train_df["default"] = train_df["default"].astype(int)
    val_df["default"] = val_df["default"].astype(int)
    for df in (train_df, val_df):
        if "loan_id" in df.columns:
            df.drop(columns=["loan_id"], inplace=True)
    return train_df, val_df


def _train_model(train_df: pd.DataFrame, cfg: config.TrainConfig) -> object:
    """Build and train YDF GradientBoostedTrees with optional tuning or a hyperparameter template."""
    if cfg.hyperparameter_template is not None:
        templates = ydf.GradientBoostedTreesLearner.hyperparameter_templates()
        if cfg.hyperparameter_template not in templates:
            raise ValueError(
                f"Unknown template {cfg.hyperparameter_template!r}. "
                f"Available: {list(templates.keys())}"
            )
        template = templates[cfg.hyperparameter_template]
        params = dict(template.parameters)
        params["label"] = "default"
        params["num_threads"] = cfg.num_threads
        params["num_trees"] = cfg.num_trees
        learner = ydf.GradientBoostedTreesLearner(**params)
        print(f"Training with YDF template {cfg.hyperparameter_template!r} ({cfg.num_threads} threads).")
        return learner.train(train_df)
    print(
        f"Tuning with {cfg.num_threads} threads/trial × {cfg.parallel_trials} parallel trials "
        f"({cfg.num_threads * cfg.parallel_trials} total threads)."
    )
    tuner = ydf.RandomSearchTuner(
        num_trials=cfg.num_trials,
        automatic_search_space=True,
        parallel_trials=cfg.parallel_trials,
    )
    learner = ydf.GradientBoostedTreesLearner(
        label="default",
        num_trees=cfg.num_trees,
        num_threads=cfg.num_threads,
        tuner=tuner,
    )
    return learner.train(train_df)


def _log_validation_metrics(model: object, val_df: pd.DataFrame) -> None:
    """Print YDF evaluation on validation set."""
    result = model.evaluate(val_df)
    if hasattr(result, "items"):
        print("Validation metrics:")
        for key, value in result.items():
            if key not in ("confusion_matrix", "num_examples", "num_examples (weighted)"):
                print(f"  {key}: {value}")
    else:
        print("Validation:", result)


def _write_reports(model: object, val_df: pd.DataFrame, cfg: config.TrainConfig) -> None:
    """Write HTML evaluation report and optional YDF analysis."""
    X_val = val_df.drop(columns=["default"])
    y_true = val_df["default"].values
    y_prob = np.asarray(model.predict(X_val)).ravel()

    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    ydf_filename = None
    ydf_path = cfg.report_path.parent / (cfg.report_path.stem + "_ydf.html")
    print("Running YDF model analysis...")
    ydf_filename = run_ydf_analysis(
        model,
        val_df,
        ydf_path,
        sampling=0.2,
        maximum_duration_seconds=120,
    )
    if ydf_filename:
        print(f"  Saved YDF analysis to {ydf_path}")
    else:
        print("  YDF analysis skipped (see stderr for errors)", file=sys.stderr)

    print(f"Writing evaluation report to {cfg.report_path}")
    write_evaluation_report(
        y_true,
        y_prob,
        cfg.report_path,
        ydf_report_filename=ydf_filename,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for training."""
    cfg = config.parse_train_args(argv)
    return run_train(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
