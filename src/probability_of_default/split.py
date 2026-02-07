"""
Leakage-free time-based train/test split.

A loan's default is known only after the observation window (21 days).
Splits so that no future information is used for training.
"""

from __future__ import annotations

import pandas as pd

OBSERVATION_DAYS = 21


def leakage_free_split(
    df: pd.DataFrame,
    *,
    pivot_quantile: float = 0.8,
    observation_days: int = OBSERVATION_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train and test by observable outcome date (no label leakage).

    For pivot date T = quantile(loan_issue_date, pivot_quantile) + observation_days:
    - Train: loans whose outcome is known by T (full 21d window closed, or early
      settlement with amount_outstanding_14d == 0).
    - Test: remaining loans with observed outcomes.

    Expects columns: loan_issue_date, amount_outstanding_14d.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["loan_issue_date"]):
        df["loan_issue_date"] = pd.to_datetime(df["loan_issue_date"], errors="coerce")
    df = df.dropna(subset=["loan_issue_date"]).copy()

    df["_repayment_date"] = df["loan_issue_date"] + pd.to_timedelta(14, unit="D")
    df["_default_date"] = df["loan_issue_date"] + pd.to_timedelta(observation_days, unit="D")

    pivot = df["loan_issue_date"].quantile(pivot_quantile) + pd.Timedelta(days=observation_days)
    if hasattr(pivot, "normalize"):
        pivot = pivot.normalize()

    settled_by_pivot = (df["_repayment_date"] <= pivot) & (df["amount_outstanding_14d"] == 0)
    window_closed_by_pivot = df["_default_date"] <= pivot
    train_mask = settled_by_pivot | window_closed_by_pivot

    train_df = df[train_mask].drop(columns=["_repayment_date", "_default_date"]).copy()
    test_df = df[~train_mask].drop(columns=["_repayment_date", "_default_date"]).copy()
    return train_df, test_df
