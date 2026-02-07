"""Tests for probability_of_default.train."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from probability_of_default import config
from probability_of_default.train import main, run_train


def test_run_train_missing_data_returns_1(tmp_path: Path) -> None:
    cfg = config.TrainConfig(
        data_path=tmp_path / "nonexistent.csv",
        output_dir=tmp_path / "out",
        report_path=tmp_path / "out" / "report.html",
        num_trials=1,
        pivot_quantile=0.8,
        num_trees=2,
        num_threads=1,
        parallel_trials=1,
        hyperparameter_template=None,
    )
    assert run_train(cfg) == 1


def test_run_train_success_creates_artifacts(tmp_path: Path) -> None:
    data_path = tmp_path / "train.csv"
    _write_minimal_csv(data_path, n_rows=30)
    cfg = config.TrainConfig(
        data_path=data_path,
        output_dir=tmp_path / "artifacts",
        report_path=tmp_path / "artifacts" / "evaluation_report.html",
        num_trials=1,
        pivot_quantile=0.8,
        num_trees=2,
        num_threads=1,
        parallel_trials=1,
        hyperparameter_template="better_defaultv1",
    )
    exit_code = run_train(cfg)
    assert exit_code == 0
    assert (tmp_path / "artifacts" / "model.pkl").exists()
    assert (tmp_path / "artifacts" / "preprocessor.pkl").exists()
    assert (tmp_path / "artifacts" / "evaluation_report.html").exists()


def test_run_train_with_template(tmp_path: Path) -> None:
    data_path = tmp_path / "train.csv"
    _write_minimal_csv(data_path, n_rows=20)
    cfg = config.TrainConfig(
        data_path=data_path,
        output_dir=tmp_path / "artifacts",
        report_path=tmp_path / "artifacts" / "evaluation_report.html",
        num_trials=1,
        pivot_quantile=0.8,
        num_trees=2,
        num_threads=1,
        parallel_trials=1,
        hyperparameter_template="better_defaultv1",
    )
    exit_code = run_train(cfg)
    assert exit_code == 0
    assert (tmp_path / "artifacts" / "model.pkl").exists()


def test_main_parses_args_and_runs(tmp_path: Path) -> None:
    data_path = tmp_path / "train.csv"
    _write_minimal_csv(data_path)
    argv = [
        "--data", str(data_path),
        "--output-dir", str(tmp_path / "out"),
        "--num-trials", "1",
        "--num-trees", "2",
        "--template", "better_defaultv1",
    ]
    exit_code = main(argv)
    assert exit_code == 0
    assert (tmp_path / "out" / "model.pkl").exists()


def _write_minimal_csv(path: Path, n_rows: int = 15) -> None:
    """Write a minimal training CSV with required columns for split and preprocessing."""
    base = pd.to_datetime("2023-01-01")
    dates = [base + pd.Timedelta(days=i) for i in range(n_rows)]
    df = pd.DataFrame({
        "loan_id": [f"id{i}" for i in range(n_rows)],
        "loan_issue_date": dates,
        "loan_amount": [1000.0 + i * 100 for i in range(n_rows)],
        "amount_outstanding_14d": [0.0] * (n_rows - 2) + [50.0, 0.0],
        "amount_outstanding_21d": [0.0] * (n_rows - 2) + [50.0, 100.0],
        "card_expiry_month": [6.0] * n_rows,
        "card_expiry_year": [2026.0] * n_rows,
        "existing_klarna_debt": [0.0] * n_rows,
        "num_active_loans": [0] * n_rows,
        "days_since_first_loan": [-1] * n_rows,
        "new_exposure_7d": [0.0] * n_rows,
        "new_exposure_14d": [0.0] * n_rows,
        "num_confirmed_payments_3m": [0] * n_rows,
        "num_confirmed_payments_6m": [0] * n_rows,
        "num_failed_payments_3m": [0] * n_rows,
        "num_failed_payments_6m": [0] * n_rows,
        "num_failed_payments_1y": [0] * n_rows,
        "amount_repaid_14d": [0.0] * n_rows,
        "amount_repaid_1m": [0.0] * n_rows,
        "amount_repaid_3m": [0.0] * n_rows,
        "amount_repaid_6m": [0.0] * n_rows,
        "amount_repaid_1y": [0.0] * n_rows,
        "merchant_group": ["G"] * n_rows,
        "merchant_category": ["C"] * n_rows,
    })
    df.to_csv(path, index=False)
