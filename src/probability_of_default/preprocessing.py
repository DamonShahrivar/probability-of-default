"""
Scikit-learn preprocessing for the probability-of-default model.

Replicates the feature engineering from the notebook (date-derived features and
data-quality flags). Uses FunctionTransformer to embed custom logic. Outputs only
model-ready features (no raw dates or IDs) except optional loan_id passthrough
for joining or YDF training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer


# -----------------------------------------------------------------------------
# Feature definition: single source of truth for columns passed to the model.
# Excludes forward-looking fields (not available at inference) and non-features.
# -----------------------------------------------------------------------------

# Columns that are forward-looking: only known after the observation window.
# Must never be used as model features (used only for label construction at train time).
FORWARD_LOOKING_NON_FEATURES = frozenset({
    "amount_outstanding_14d",
    "amount_outstanding_21d",
})

# Ordered list of column names that the model receives as features (no label, no loan_id).
# Used to filter and order pipeline output so training and inference use the same schema.
MODEL_FEATURE_COLUMNS = (
    "loan_amount",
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
    "issue_day_of_week",
    "issue_day_of_month",
    "repayment_day_of_week",
    "repayment_day_of_month",
    "default_day_of_week",
    "flag_first_time_has_history",
    "flag_no_loans_has_debt",
)

HISTORY_FIELDS = (
    "existing_klarna_debt",
    "num_active_loans",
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
)

# Consumed by transform — not forwarded to output.
CONSUMED_COLUMNS = frozenset({"loan_issue_date"})

# Non-feature columns dropped from output (unless passthrough).
DROP_COLUMNS = frozenset({
    "loan_repayment_date",
    "loan_default_date",
    "issue_month",
    "repayment_month",
    "default_month",
})


def _ensure_datetime(ser: pd.Series) -> pd.Series:
    """Parse to datetime if not already."""
    if pd.api.types.is_datetime64_any_dtype(ser):
        return ser
    return pd.to_datetime(ser, errors="coerce")


def _add_date_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add issue/repayment/default day-of-week and day-of-month from loan_issue_date."""
    if "loan_issue_date" not in X.columns:
        return X

    out = X.copy()
    issue = _ensure_datetime(out["loan_issue_date"])
    repayment = issue + pd.to_timedelta(14, unit="D")
    default_dt = issue + pd.to_timedelta(21, unit="D")

    out["issue_day_of_week"] = issue.dt.dayofweek
    out["issue_day_of_month"] = issue.dt.day
    out["repayment_day_of_week"] = repayment.dt.dayofweek
    out["repayment_day_of_month"] = repayment.dt.day
    out["default_day_of_week"] = default_dt.dt.dayofweek

    return out


def _add_flag_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add flag_first_time_has_history (R1) and flag_no_loans_has_debt (R6)."""
    out = X.copy()

    # R1: days_since_first_loan == -1 (no prior loan) but any history field != 0
    first_time = out["days_since_first_loan"] == -1
    history_filled = out.reindex(columns=list(HISTORY_FIELDS)).fillna(0)
    any_history = (history_filled != 0).any(axis=1)
    out["flag_first_time_has_history"] = (first_time & any_history).astype(np.int64)

    # R6: num_active_loans == 0 and existing_klarna_debt != 0
    no_active = out["num_active_loans"] == 0
    has_debt = out["existing_klarna_debt"].fillna(0) != 0
    out["flag_no_loans_has_debt"] = (no_active & has_debt).astype(np.int64)

    return out


def _add_default_label(X: pd.DataFrame) -> pd.DataFrame:
    """Add default label (amount_outstanding_21d > 0) if not present."""
    if "default" in X.columns:
        return X
    out = X.copy()
    out["default"] = (out["amount_outstanding_21d"] > 0).astype(np.float64)
    return out


def _drop_non_feature_columns(
    X: pd.DataFrame,
    *,
    passthrough_key: str | None = "loan_id",
    add_default_label: bool = False,
) -> pd.DataFrame:
    """Drop consumed, forward-looking, and non-feature columns; keep only MODEL_FEATURE_COLUMNS (+ optional key/label)."""
    out = X.copy()
    to_drop = (
        set(CONSUMED_COLUMNS)
        | set(DROP_COLUMNS)
        | set(FORWARD_LOOKING_NON_FEATURES)
    )
    if passthrough_key is None:
        to_drop.add("loan_id")
    else:
        to_drop.discard(passthrough_key)
    if not add_default_label:
        to_drop.add("default")
    existing = [c for c in to_drop if c in out.columns]
    out = out.drop(columns=existing, errors="ignore")
    # Restrict to model features (and optional passthrough/label) so schema is explicit
    keep = [c for c in MODEL_FEATURE_COLUMNS if c in out.columns]
    if passthrough_key and passthrough_key in out.columns:
        keep.append(passthrough_key)
    if add_default_label and "default" in out.columns:
        keep.append("default")
    return out.reindex(columns=keep)


def _engineer_features(
    X: pd.DataFrame,
    passthrough_key: str | None = "loan_id",
    add_default_label: bool = True,
) -> pd.DataFrame:
    """
    Single function that runs all feature engineering and column filtering.

    - Parses loan_issue_date and adds issue/repayment/default day-of-week and
      day-of-month (loan_issue_date is then dropped).
    - Adds flag_first_time_has_history and flag_no_loans_has_debt.
    - Optionally adds default label from amount_outstanding_21d.
    - Drops consumed and non-feature columns; keeps passthrough_key if set.
    """
    out = _add_date_features(X)
    out = _add_flag_features(out)
    if add_default_label:
        out = _add_default_label(out)
    out = _drop_non_feature_columns(
        out,
        passthrough_key=passthrough_key,
        add_default_label=add_default_label,
    )
    return out


def make_preprocessor(
    passthrough_key: str | None = "loan_id",
    add_default_label: bool = True,
) -> FunctionTransformer:
    """
    Build a scikit-learn FunctionTransformer that applies the full feature pipeline.

    Parameters
    ----------
    passthrough_key : str or None
        Column name to keep in the output (e.g. "loan_id" for joining or YDF).
        If None, loan_id is dropped like other non-feature columns.
    add_default_label : bool
        If True, add "default" = (amount_outstanding_21d > 0) so the output
        is ready for YDF with label="default".

    Returns
    -------
    FunctionTransformer
        Transformer that accepts a DataFrame and returns a DataFrame with
        only model features (and optional key). No garbage columns.
    """
    def transform(X: pd.DataFrame) -> pd.DataFrame:
        return _engineer_features(
            X,
            passthrough_key=passthrough_key,
            add_default_label=add_default_label,
        )

    return FunctionTransformer(
        transform,
        feature_names_out="one-to-one",
        validate=False,
    )


def preprocess(
    df: pd.DataFrame,
    passthrough_key: str | None = "loan_id",
    add_default_label: bool = True,
) -> pd.DataFrame:
    """
    Apply feature engineering and drop non-feature columns (convenience function).

    Use this for one-off transforms; use make_preprocessor() when you need a
    fitted transformer (e.g. in a Pipeline or for consistency with fit/transform).
    """
    return _engineer_features(df, passthrough_key=passthrough_key, add_default_label=add_default_label)
