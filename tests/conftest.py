"""Shared pytest fixtures for probability_of_default tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


# CSV columns expected by preprocessing/split (matches PROJECT_DATA_DICTIONARY).
RAW_CSV_COLUMNS = [
    "loan_id",
    "loan_issue_date",
    "loan_amount",
    "amount_outstanding_14d",
    "amount_outstanding_21d",
    "card_expiry_month",
    "card_expiry_year",
    "existing_klarna_debt",
    "num_active_loans",
    "days_since_first_loan",
    "new_exposure_7d",
    "new_exposure_14d",
    "num_confirmed_payments_3m",
    "num_confirmed_payments_6m",
    "num_failed_payments_3m",
    "num_failed_payments_6m",
    "num_failed_payments_1y",
    "amount_repaid_14d",
    "amount_repaid_1m",
    "amount_repaid_3m",
    "amount_repaid_6m",
    "amount_repaid_1y",
    "merchant_group",
    "merchant_category",
]


@pytest.fixture
def raw_loan_df() -> pd.DataFrame:
    """Minimal raw loan DataFrame (schema of training CSV) for preprocessing/split tests."""
    return pd.DataFrame({
        "loan_id": ["id1", "id2", "id3"],
        "loan_issue_date": pd.to_datetime(["2023-01-01", "2023-01-15", "2023-02-01"]),
        "loan_amount": [1000.0, 2000.0, 1500.0],
        "amount_outstanding_14d": [0.0, 500.0, 0.0],
        "amount_outstanding_21d": [0.0, 500.0, 100.0],
        "card_expiry_month": [6.0, 12.0, 3.0],
        "card_expiry_year": [2026.0, 2027.0, 2025.0],
        "existing_klarna_debt": [0.0, 100.0, 0.0],
        "num_active_loans": [0, 1, 0],
        "days_since_first_loan": [-1, 100, -1],
        "new_exposure_7d": [0.0, 0.0, 0.0],
        "new_exposure_14d": [0.0, 0.0, 0.0],
        "num_confirmed_payments_3m": [0, 5, 0],
        "num_confirmed_payments_6m": [0, 10, 0],
        "num_failed_payments_3m": [0, 0, 0],
        "num_failed_payments_6m": [0, 0, 0],
        "num_failed_payments_1y": [0, 0, 0],
        "amount_repaid_14d": [0.0, 0.0, 0.0],
        "amount_repaid_1m": [0.0, 0.0, 0.0],
        "amount_repaid_3m": [0.0, 0.0, 0.0],
        "amount_repaid_6m": [0.0, 0.0, 0.0],
        "amount_repaid_1y": [0.0, 0.0, 0.0],
        "merchant_group": ["A", "B", "A"],
        "merchant_category": ["X", "Y", "X"],
    })


@pytest.fixture
def trained_model_and_preprocessor(tmp_path: Path):
    """
    Train a minimal YDF model and preprocessor on tiny data; save to tmp_path.
    Returns (model, preprocessor, model_path, preprocessor_path).
    """
    import ydf
    from probability_of_default.preprocessing import make_preprocessor, preprocess
    from probability_of_default.artifacts import save_artifacts

    raw = pd.DataFrame({
        "loan_id": ["a", "b", "c", "d"],
        "loan_issue_date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"]),
        "loan_amount": [100.0, 200.0, 300.0, 400.0],
        "amount_outstanding_14d": [0.0, 0.0, 50.0, 0.0],
        "amount_outstanding_21d": [0.0, 0.0, 50.0, 100.0],
        "card_expiry_month": [6.0, 6.0, 12.0, 12.0],
        "card_expiry_year": [2026.0, 2026.0, 2027.0, 2027.0],
        "existing_klarna_debt": [0.0, 0.0, 0.0, 0.0],
        "num_active_loans": [0, 0, 1, 0],
        "days_since_first_loan": [-1, -1, 0, 10],
        "new_exposure_7d": [0.0, 0.0, 0.0, 0.0],
        "new_exposure_14d": [0.0, 0.0, 0.0, 0.0],
        "num_confirmed_payments_3m": [0, 0, 0, 0],
        "num_confirmed_payments_6m": [0, 0, 0, 0],
        "num_failed_payments_3m": [0, 0, 0, 0],
        "num_failed_payments_6m": [0, 0, 0, 0],
        "num_failed_payments_1y": [0, 0, 0, 0],
        "amount_repaid_14d": [0.0, 0.0, 0.0, 0.0],
        "amount_repaid_1m": [0.0, 0.0, 0.0, 0.0],
        "amount_repaid_3m": [0.0, 0.0, 0.0, 0.0],
        "amount_repaid_6m": [0.0, 0.0, 0.0, 0.0],
        "amount_repaid_1y": [0.0, 0.0, 0.0, 0.0],
        "merchant_group": ["G1", "G1", "G2", "G2"],
        "merchant_category": ["C1", "C1", "C2", "C2"],
    })
    train_df = preprocess(raw, passthrough_key=None, add_default_label=True)
    train_df["default"] = train_df["default"].astype(int)
    if "loan_id" in train_df.columns:
        train_df = train_df.drop(columns=["loan_id"])

    learner = ydf.GradientBoostedTreesLearner(
        label="default",
        num_trees=2,
        num_threads=1,
    )
    model = learner.train(train_df)
    preprocessor = make_preprocessor(passthrough_key="loan_id", add_default_label=False)
    save_artifacts(model, preprocessor, tmp_path)
    return model, preprocessor, tmp_path / "model.pkl", tmp_path / "preprocessor.pkl"
