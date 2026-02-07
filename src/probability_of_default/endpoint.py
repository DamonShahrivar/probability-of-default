"""
CLI entry point for serving the model.

Parses args, loads artifacts, and runs the FastAPI app with uvicorn.
"""

from __future__ import annotations

import sys

from probability_of_default import config
from probability_of_default.artifacts import load_artifacts
from probability_of_default.serve import create_app


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for serving."""
    cfg = config.parse_serve_args(argv)
    try:
        model, preprocessor = load_artifacts(cfg.model_path, cfg.preprocessor_path)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    try:
        import uvicorn
    except ImportError:
        print("Install uvicorn to run the server: uv add uvicorn", file=sys.stderr)
        return 1

    app = create_app(model, preprocessor)
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
