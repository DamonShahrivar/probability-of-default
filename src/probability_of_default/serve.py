"""
Serving: FastAPI app and prediction logic.

Model and preprocessor are loaded by the CLI; this module only builds the app
and runs predictions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from probability_of_default.artifacts import load_artifacts
from probability_of_default.preprocessing import preprocess


def create_app(model: Any, preprocessor: Any):  # noqa: ANN201
    """Build FastAPI app with /health and /score endpoints."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse

    app = FastAPI(
        title="Probability of Default API",
        description="Score loans with a trained PD model.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score")
    def score(loans: list[dict[str, Any]]) -> JSONResponse:
        """Score loans; body is list of loan dicts (training CSV schema). Returns predictions with probability_of_default."""
        if not loans:
            return JSONResponse(content={"predictions": []})
        try:
            predictions = predict_loans(model, preprocessor, loans)
            return JSONResponse(content={"predictions": predictions})
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    return app


def predict_loans(
    model: Any,
    preprocessor: Any,
    loans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Run preprocessing and model prediction on a list of loan records.

    Returns list of {"loan_id": ..., "probability_of_default": float}.
    Raises ValueError for invalid input or preprocessing; RuntimeError for prediction failure.
    """
    try:
        df = pd.DataFrame(loans)
    except Exception as e:
        raise ValueError(f"Invalid loan records: {e}") from e

    try:
        # Use preprocess() directly so single-row (and any) requests avoid sklearn
        # FunctionTransformer single-sample / 0-d array issues.
        X = preprocess(df, passthrough_key="loan_id", add_default_label=False)
    except Exception as e:
        raise ValueError(f"Preprocessing failed: {e}") from e

    if "loan_id" in X.columns:
        loan_ids = X["loan_id"].tolist()
        X = X.drop(columns=["loan_id"])
    else:
        loan_ids = [None] * len(X)

    try:
        probs = model.predict(X)
    except Exception as e:
        raise RuntimeError(f"Model prediction failed: {e}") from e

    # YDF can return a 0-d array for a single row; ravel().tolist() avoids "iteration over a 0-d array".
    probs = np.asarray(probs).ravel().tolist()

    return [
        {"loan_id": lid, "probability_of_default": float(p)}
        for lid, p in zip(loan_ids, probs)
    ]
