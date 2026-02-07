"""Tests for probability_of_default.endpoint (CLI)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from probability_of_default.endpoint import main


def test_main_missing_artifacts_returns_1() -> None:
    argv = ["--model", "/nonexistent/model.pkl", "--preprocessor", "/nonexistent/preprocessor.pkl"]
    assert main(argv) == 1


def test_main_success_exits_0(trained_model_and_preprocessor) -> None:
    model_path, preprocessor_path = trained_model_and_preprocessor[2], trained_model_and_preprocessor[3]
    argv = ["--model", str(model_path), "--preprocessor", str(preprocessor_path), "--port", "18999"]
    with patch("uvicorn.run") as mock_run:
        exit_code = main(argv)
    assert exit_code == 0
    mock_run.assert_called_once()
    call_kw = mock_run.call_args[1]
    assert call_kw["host"] == "127.0.0.1"
    assert call_kw["port"] == 18999
