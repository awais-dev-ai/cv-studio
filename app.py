"""CV Studio — FastAPI application entry point."""

from __future__ import annotations

import os

import uvicorn

from cv_builder.config import load_config
from cv_builder.logging_setup import configure_logging
from cv_builder.ui.server import create_app

configure_logging(load_config())
app = create_app()


def main() -> None:
    """Start the local CV Studio web server."""
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run("app:app", host=host, port=port)


if __name__ == "__main__":
    main()
