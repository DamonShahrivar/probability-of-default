"""
Load and save model and preprocessor artifacts (dill).

Single place for serialization format and paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dill


def load_model(path: Path) -> Any:
    """Load a serialized model from path."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        return dill.load(f)


def load_preprocessor(path: Path) -> Any:
    """Load a serialized preprocessor from path."""
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {path}")
    with open(path, "rb") as f:
        return dill.load(f)


def load_artifacts(model_path: Path, preprocessor_path: Path) -> tuple[Any, Any]:
    """Load model and preprocessor; raise FileNotFoundError if either is missing."""
    return load_model(model_path), load_preprocessor(preprocessor_path)


def save_model(model: Any, path: Path) -> None:
    """Serialize model to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        dill.dump(model, f)


def save_preprocessor(preprocessor: Any, path: Path) -> None:
    """Serialize preprocessor to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        dill.dump(preprocessor, f)


def save_artifacts(model: Any, preprocessor: Any, output_dir: Path) -> None:
    """Write model.pkl and preprocessor.pkl under output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, output_dir / "model.pkl")
    save_preprocessor(preprocessor, output_dir / "preprocessor.pkl")
