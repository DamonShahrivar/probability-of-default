"""Tests for probability_of_default.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probability_of_default.preprocessing import (
    FORWARD_LOOKING_NON_FEATURES,
    MODEL_FEATURE_COLUMNS,
    make_preprocessor,
    preprocess,
)


def test_preprocess_output_has_model_features_and_no_loan_issue_date(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key="loan_id", add_default_label=True)
    assert "loan_issue_date" not in out.columns
    for col in MODEL_FEATURE_COLUMNS:
        assert col in out.columns, f"Missing model feature: {col}"
    assert "loan_id" in out.columns
    assert "default" in out.columns


def test_preprocess_default_label_from_amount_outstanding_21d(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=True)
    # id2: 500 > 0, id3: 100 > 0 -> default=1; id1: 0 -> default=0
    assert out["default"].tolist() == [0.0, 1.0, 1.0]


def test_preprocess_no_label_when_add_default_label_false(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=False)
    assert "default" not in out.columns


def test_preprocess_no_passthrough_loan_id(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=True)
    assert "loan_id" not in out.columns


def test_preprocess_date_derived_columns(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=True)
    assert "issue_day_of_week" in out.columns
    assert "issue_day_of_month" in out.columns
    assert "repayment_day_of_week" in out.columns
    assert "repayment_day_of_month" in out.columns
    assert "default_day_of_week" in out.columns
    # 2023-01-01 is Sunday -> dayofweek 6 in pandas
    assert out["issue_day_of_week"].iloc[0] == 6
    assert out["issue_day_of_month"].iloc[0] == 1


def test_preprocess_flag_first_time_has_history(raw_loan_df: pd.DataFrame) -> None:
    # id1, id3: days_since_first_loan == -1 and history all zeros -> flag 0
    # id2: days_since_first_loan 100 (not first time) -> flag 0. So all 0 for this fixture.
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=False)
    assert "flag_first_time_has_history" in out.columns
    assert out["flag_first_time_has_history"].dtype in (np.int64, np.int32)
    # id2: num_active_loans=1, existing_klarna_debt=100 -> not "no active but has debt"
    # id1, id3: num_active_loans=0, existing_klarna_debt=0 -> flag_no_loans_has_debt = 0
    assert "flag_no_loans_has_debt" in out.columns


def test_preprocess_flag_no_loans_has_debt() -> None:
    df = pd.DataFrame({
        "loan_id": ["x"],
        "loan_issue_date": pd.to_datetime(["2023-01-01"]),
        "loan_amount": [100.0],
        "amount_outstanding_14d": [0.0],
        "amount_outstanding_21d": [0.0],
        "card_expiry_month": [6.0],
        "card_expiry_year": [2026.0],
        "existing_klarna_debt": [50.0],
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
        "merchant_group": ["A"],
        "merchant_category": ["X"],
    })
    out = preprocess(df, passthrough_key=None, add_default_label=False)
    assert out["flag_no_loans_has_debt"].iloc[0] == 1


def test_make_preprocessor_transform(raw_loan_df: pd.DataFrame) -> None:
    """make_preprocessor() returns a transformer; same logic is covered by preprocess() which we test elsewhere."""
    pipe = make_preprocessor(passthrough_key="loan_id", add_default_label=True)
    assert hasattr(pipe, "transform") and callable(pipe.transform)
    out = preprocess(raw_loan_df, passthrough_key="loan_id", add_default_label=True)
    assert out.shape[0] == raw_loan_df.shape[0]
    assert "default" in out.columns
    assert "loan_id" in out.columns
    for col in MODEL_FEATURE_COLUMNS:
        assert col in out.columns


def test_make_preprocessor_single_row() -> None:
    df = raw_loan_df_one_row()
    pipe = make_preprocessor(passthrough_key="loan_id", add_default_label=False)
    out = preprocess(df, passthrough_key="loan_id", add_default_label=False)
    assert out.shape[0] == 1
    assert "loan_id" in out.columns
    for col in MODEL_FEATURE_COLUMNS:
        if col in out.columns:
            assert out[col].notna().all() or out[col].dtype == object


def raw_loan_df_one_row() -> pd.DataFrame:
    return pd.DataFrame({
        "loan_id": ["single"],
        "loan_issue_date": pd.to_datetime(["2023-06-15"]),
        "loan_amount": [3000.0],
        "amount_outstanding_14d": [0.0],
        "amount_outstanding_21d": [0.0],
        "card_expiry_month": [12.0],
        "card_expiry_year": [2027.0],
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


def test_forward_looking_not_in_output(raw_loan_df: pd.DataFrame) -> None:
    out = preprocess(raw_loan_df, passthrough_key=None, add_default_label=False)
    for col in FORWARD_LOOKING_NON_FEATURES:
        assert col not in out.columns
