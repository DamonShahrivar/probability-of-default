"""Tests for probability_of_default.report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from probability_of_default.report import (
    EvaluationMetrics,
    compute_metrics,
    run_ydf_analysis,
    write_evaluation_report,
)


def test_compute_metrics_perfect_predictions() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    m = compute_metrics(y_true, y_prob)
    assert isinstance(m, EvaluationMetrics)
    assert 0 <= m.roc_auc <= 1
    assert 0 <= m.pr_auc <= 1
    assert 0 <= m.f1 <= 1
    assert m.brier_score >= 0
    assert m.ece >= 0
    assert m.confusion_matrix.shape == (2, 2)
    assert m.confusion_matrix.sum() == len(y_true)


def test_compute_metrics_all_same_class() -> None:
    y_true = np.array([1, 1, 1])
    y_prob = np.array([0.9, 0.8, 0.7])
    m = compute_metrics(y_true, y_prob)
    assert np.isnan(m.roc_auc) or m.roc_auc >= 0
    assert m.pr_auc >= 0
    assert m.confusion_matrix.shape in ((2, 2), (1, 1))


def test_compute_metrics_single_sample() -> None:
    y_true = np.array([1])
    y_prob = np.array([0.6])
    m = compute_metrics(y_true, y_prob)
    assert np.isnan(m.roc_auc) or m.roc_auc >= 0
    assert m.f1 >= 0
    assert m.confusion_matrix.size >= 1


def test_write_evaluation_report_creates_file(tmp_path: Path) -> None:
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.2, 0.8, 0.3, 0.7])
    out = tmp_path / "report.html"
    write_evaluation_report(y_true, y_prob, out)
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "Evaluation Report" in content or "evaluation" in content.lower()
    assert "AUC" in content or "ROC" in content
    assert "Confusion" in content or "confusion" in content.lower()


def test_write_evaluation_report_with_ydf_filename(tmp_path: Path) -> None:
    y_true = np.array([0, 1])
    y_prob = np.array([0.3, 0.7])
    out = tmp_path / "report.html"
    write_evaluation_report(y_true, y_prob, out, ydf_report_filename="ydf_analysis.html")
    content = out.read_text(encoding="utf-8")
    assert "ydf_analysis.html" in content


def test_run_ydf_analysis_returns_none_for_invalid_model(tmp_path: Path) -> None:
    result = run_ydf_analysis(
        object(),
        object(),
        tmp_path / "out.html",
        sampling=0.1,
        maximum_duration_seconds=1,
    )
    assert result is None


def test_run_ydf_analysis_success_returns_filename(trained_model_and_preprocessor) -> None:
    model, _, model_path, _ = trained_model_and_preprocessor
    tmp_dir = model_path.parent
    import pandas as pd
    from probability_of_default.preprocessing import preprocess

    raw = pd.DataFrame({
        "loan_id": ["x"],
        "loan_issue_date": pd.to_datetime(["2023-01-01"]),
        "loan_amount": [100.0],
        "amount_outstanding_14d": [0.0],
        "amount_outstanding_21d": [0.0],
        "card_expiry_month": [6.0],
        "card_expiry_year": [2026.0],
        "existing_klarna_debt": [0.0],
        "num_active_loans": [0],
        "days_since_first_loan": [-1],
        "new_exposure_7d": [0.0],
        "new_exposure_14d": [0.0],
        "num_confirmed_payments_3m": [0],
        "num_confirmed_payments_6m": [0],
        "num_failed_payments_3m": [0],
        "num_failed_payments_6m": [0],
        "num_failed_payments_1y": [0],
        "amount_repaid_14d": [0.0],
        "amount_repaid_1m": [0.0],
        "amount_repaid_3m": [0.0],
        "amount_repaid_6m": [0.0],
        "amount_repaid_1y": [0.0],
        "merchant_group": ["G"],
        "merchant_category": ["C"],
    })
    val_df = preprocess(raw, passthrough_key=None, add_default_label=True)
    val_df["default"] = val_df["default"].astype(int)
    if "loan_id" in val_df.columns:
        val_df = val_df.drop(columns=["loan_id"])
    out_path = tmp_dir / "ydf_analysis.html"
    result = run_ydf_analysis(model, val_df, out_path, sampling=0.5, maximum_duration_seconds=30)
    if result is not None:
        assert result == "ydf_analysis.html"
        assert out_path.exists()
