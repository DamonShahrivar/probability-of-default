"""Tests for probability_of_default.split."""

from __future__ import annotations

import pandas as pd
import pytest

from probability_of_default.split import OBSERVATION_DAYS, leakage_free_split


def test_observation_days_constant() -> None:
    assert OBSERVATION_DAYS == 21


def test_leakage_free_split_returns_two_dataframes() -> None:
    df = _minimal_df()
    train_df, test_df = leakage_free_split(df, pivot_quantile=0.8)
    assert isinstance(train_df, pd.DataFrame)
    assert isinstance(test_df, pd.DataFrame)
    assert "_repayment_date" not in train_df.columns
    assert "_default_date" not in train_df.columns
    assert "_repayment_date" not in test_df.columns
    assert "_default_date" not in test_df.columns


def test_leakage_free_split_no_overlap() -> None:
    df = _minimal_df()
    train_df, test_df = leakage_free_split(df, pivot_quantile=0.5)
    train_ids = set(train_df.index) if train_df.index.name != "loan_id" else set(train_df.get("loan_id", train_df.index))
    test_ids = set(test_df.index) if test_df.index.name != "loan_id" else set(test_df.get("loan_id", test_df.index))
    assert train_ids.isdisjoint(test_ids)


def test_leakage_free_split_parses_loan_issue_date() -> None:
    df = pd.DataFrame({
        "loan_issue_date": ["2023-01-01", "2023-06-01"],
        "amount_outstanding_14d": [0.0, 0.0],
    })
    train_df, test_df = leakage_free_split(df, pivot_quantile=0.8)
    assert pd.api.types.is_datetime64_any_dtype(train_df["loan_issue_date"]) or len(train_df) == 0
    assert pd.api.types.is_datetime64_any_dtype(test_df["loan_issue_date"]) or len(test_df) == 0


def test_leakage_free_split_drops_na_loan_issue_date() -> None:
    df = pd.DataFrame({
        "loan_issue_date": ["2023-01-01", None, "2023-06-01"],
        "amount_outstanding_14d": [0.0, 0.0, 0.0],
    })
    train_df, test_df = leakage_free_split(df, pivot_quantile=0.8)
    total = len(train_df) + len(test_df)
    assert total <= 2


def _minimal_df() -> pd.DataFrame:
    return pd.DataFrame({
        "loan_issue_date": pd.to_datetime([
            "2023-01-01",
            "2023-02-01",
            "2023-03-01",
            "2023-04-01",
            "2023-05-01",
            "2023-06-01",
        ]),
        "amount_outstanding_14d": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    })
