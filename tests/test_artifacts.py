"""Tests for probability_of_default.artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from probability_of_default.artifacts import (
    load_artifacts,
    load_model,
    load_preprocessor,
    save_artifacts,
    save_model,
    save_preprocessor,
)


def test_save_and_load_model(tmp_path: Path) -> None:
    obj = {"a": 1, "b": [2, 3]}
    path = tmp_path / "model.pkl"
    save_model(obj, path)
    assert path.exists()
    loaded = load_model(path)
    assert loaded == obj


def test_save_and_load_preprocessor(tmp_path: Path) -> None:
    obj = {"preprocessor": "sklearn"}
    path = tmp_path / "preprocessor.pkl"
    save_preprocessor(obj, path)
    assert path.exists()
    loaded = load_preprocessor(path)
    assert loaded == obj


def test_load_model_missing_raises(tmp_path: Path) -> None:
    path = tmp_path / "nonexistent.pkl"
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model(path)


def test_load_preprocessor_missing_raises(tmp_path: Path) -> None:
    path = tmp_path / "nonexistent.pkl"
    with pytest.raises(FileNotFoundError, match="Preprocessor file not found"):
        load_preprocessor(path)


def test_save_artifacts_creates_dir_and_both_files(tmp_path: Path) -> None:
    out_dir = tmp_path / "artifacts"
    save_artifacts({"model": 1}, {"preprocessor": 2}, out_dir)
    assert (out_dir / "model.pkl").exists()
    assert (out_dir / "preprocessor.pkl").exists()


def test_load_artifacts_returns_both(tmp_path: Path) -> None:
    save_artifacts({"m": 1}, {"p": 2}, tmp_path)
    model, preprocessor = load_artifacts(tmp_path / "model.pkl", tmp_path / "preprocessor.pkl")
    assert model == {"m": 1}
    assert preprocessor == {"p": 2}


def test_load_artifacts_missing_model_raises(tmp_path: Path) -> None:
    save_preprocessor({"p": 1}, tmp_path / "preprocessor.pkl")
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_artifacts(tmp_path / "model.pkl", tmp_path / "preprocessor.pkl")


def test_load_artifacts_missing_preprocessor_raises(tmp_path: Path) -> None:
    save_model({"m": 1}, tmp_path / "model.pkl")
    with pytest.raises(FileNotFoundError, match="Preprocessor file not found"):
        load_artifacts(tmp_path / "model.pkl", tmp_path / "preprocessor.pkl")
