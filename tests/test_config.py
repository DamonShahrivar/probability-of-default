"""Tests for probability_of_default.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from probability_of_default import config


def test_parse_train_args_minimal() -> None:
    cfg = config.parse_train_args(["--data", "/path/to/data.csv"])
    assert cfg.data_path == Path("/path/to/data.csv")
    assert cfg.output_dir == Path("artifacts")
    assert cfg.report_path == Path("artifacts/evaluation_report.html")
    assert cfg.num_trials == 30
    assert cfg.pivot_quantile == 0.8
    assert cfg.num_trees == 200
    assert cfg.hyperparameter_template is None
    assert cfg.num_threads >= 1
    assert cfg.parallel_trials >= 1


def test_parse_train_args_full() -> None:
    argv = [
        "--data", "/data/train.csv",
        "--output-dir", "/out",
        "--num-trials", "5",
        "--pivot-quantile", "0.75",
        "--num-trees", "50",
        "--report", "/out/custom_report.html",
    ]
    cfg = config.parse_train_args(argv)
    assert cfg.data_path == Path("/data/train.csv")
    assert cfg.output_dir == Path("/out")
    assert cfg.report_path == Path("/out/custom_report.html")
    assert cfg.num_trials == 5
    assert cfg.pivot_quantile == 0.75
    assert cfg.num_trees == 50


def test_parse_train_args_template() -> None:
    cfg = config.parse_train_args(["--data", "/d.csv", "--template", "better_defaultv1"])
    assert cfg.hyperparameter_template == "better_defaultv1"


def test_train_config_model_paths() -> None:
    cfg = config.parse_train_args(["--data", "/d.csv", "--output-dir", "/artifacts"])
    assert cfg.model_path == Path("/artifacts/model.pkl")
    assert cfg.preprocessor_path == Path("/artifacts/preprocessor.pkl")


def test_parse_serve_args_minimal() -> None:
    cfg = config.parse_serve_args(["--model", "/m.pkl", "--preprocessor", "/p.pkl"])
    assert cfg.model_path == Path("/m.pkl")
    assert cfg.preprocessor_path == Path("/p.pkl")
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000


def test_parse_serve_args_full() -> None:
    argv = ["--model", "/m.pkl", "--preprocessor", "/p.pkl", "--host", "0.0.0.0", "--port", "9000"]
    cfg = config.parse_serve_args(argv)
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9000


def test_infer_tuning_parallelism_both_set() -> None:
    num_threads, parallel_trials = config._infer_tuning_parallelism(4, 2)
    assert num_threads == 4
    assert parallel_trials == 2


def test_infer_tuning_parallelism_both_none() -> None:
    num_threads, parallel_trials = config._infer_tuning_parallelism(None, None)
    assert num_threads >= 1
    assert parallel_trials >= 1
    # Total parallelism should be sensible
    assert num_threads * parallel_trials >= 1


def test_infer_tuning_parallelism_only_parallel_trials() -> None:
    num_threads, parallel_trials = config._infer_tuning_parallelism(None, 4)
    assert parallel_trials == 4
    assert num_threads >= 1


def test_infer_tuning_parallelism_only_num_threads() -> None:
    num_threads, parallel_trials = config._infer_tuning_parallelism(2, None)
    assert num_threads == 2
    assert parallel_trials >= 1
