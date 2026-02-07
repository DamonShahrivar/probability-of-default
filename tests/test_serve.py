"""Tests for probability_of_default.serve."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from probability_of_default.preprocessing import make_preprocessor, preprocess
from probability_of_default.serve import create_app, predict_loans


@pytest.fixture
def mock_model():
    """Model that returns fixed probabilities."""
    m = MagicMock()
    m.predict = MagicMock(side_effect=lambda X: np.array([0.25, 0.75]) if len(X) == 2 else np.array([0.5]))
    return m


@pytest.fixture
def preprocessor():
    return make_preprocessor(passthrough_key="loan_id", add_default_label=False)


def test_create_app_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_app_score_empty(client: TestClient) -> None:
    response = client.post("/score", json=[])
    assert response.status_code == 200
    assert response.json() == {"predictions": []}


def test_create_app_score_one_loan(client: TestClient) -> None:
    loan = _one_loan("lid1")
    response = client.post("/score", json=[loan])
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["loan_id"] == "lid1"
    assert "probability_of_default" in data["predictions"][0]
    assert 0 <= data["predictions"][0]["probability_of_default"] <= 1


def test_create_app_score_two_loans(client: TestClient) -> None:
    loans = [_one_loan("a"), _one_loan("b")]
    response = client.post("/score", json=loans)
    assert response.status_code == 200
    preds = response.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["loan_id"] == "a"
    assert preds[1]["loan_id"] == "b"


def test_predict_loans_returns_loan_id_and_probability(mock_model, preprocessor) -> None:
    loans = [_one_loan("x"), _one_loan("y")]
    result = predict_loans(mock_model, preprocessor, loans)
    assert len(result) == 2
    assert result[0]["loan_id"] == "x"
    assert result[0]["probability_of_default"] == 0.25
    assert result[1]["loan_id"] == "y"
    assert result[1]["probability_of_default"] == 0.75


def test_predict_loans_single_row(mock_model, preprocessor) -> None:
    result = predict_loans(mock_model, preprocessor, [_one_loan("single")])
    assert len(result) == 1
    assert result[0]["loan_id"] == "single"
    assert result[0]["probability_of_default"] == 0.5


def test_predict_loans_invalid_records_raises(preprocessor) -> None:
    model = MagicMock()
    with pytest.raises(ValueError, match="Invalid loan records"):
        predict_loans(model, preprocessor, "not a list of dicts")


def test_predict_loans_missing_required_columns_raises(mock_model, preprocessor) -> None:
    with pytest.raises(ValueError, match="Preprocessing failed"):
        predict_loans(mock_model, preprocessor, [{"loan_id": "x"}])  # missing columns


def test_real_model_integration(trained_model_and_preprocessor) -> None:
    model, preprocessor, _, _ = trained_model_and_preprocessor
    loans = [_one_loan("real")]
    result = predict_loans(model, preprocessor, loans)
    assert len(result) == 1
    assert result[0]["loan_id"] == "real"
    assert 0 <= result[0]["probability_of_default"] <= 1


def _one_loan(loan_id: str) -> dict:
    return {
        "loan_id": loan_id,
        "loan_issue_date": "2023-06-15",
        "loan_amount": 3000.0,
        "amount_outstanding_14d": 0.0,
        "amount_outstanding_21d": 0.0,
        "card_expiry_month": 12.0,
        "card_expiry_year": 2027.0,
        "existing_klarna_debt": 0.0,
        "num_active_loans": 0,
        "days_since_first_loan": -1,
        "new_exposure_7d": 0.0,
        "new_exposure_14d": 0.0,
        "num_confirmed_payments_3m": 0,
        "num_confirmed_payments_6m": 0,
        "num_failed_payments_3m": 0,
        "num_failed_payments_6m": 0,
        "num_failed_payments_1y": 0,
        "amount_repaid_14d": 0.0,
        "amount_repaid_1m": 0.0,
        "amount_repaid_3m": 0.0,
        "amount_repaid_6m": 0.0,
        "amount_repaid_1y": 0.0,
        "merchant_group": "G",
        "merchant_category": "C",
    }


@pytest.fixture
def client(trained_model_and_preprocessor):
    model, preprocessor, _, _ = trained_model_and_preprocessor
    app = create_app(model, preprocessor)
    return TestClient(app)
