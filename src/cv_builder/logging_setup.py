"""Centralized rotating file logging configuration for CV Studio."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from cv_builder.config import resolve_path

_LOGGER_NAME = "cv_builder"
_MAX_BYTES = 2 * 1024 * 1024
_BACKUP_COUNT = 3
_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(config: dict[str, Any] | None = None, *, log_path: Path | None = None) -> Path:
    """Attach a rotating UTF-8 file handler to the cv_builder logger idempotently."""
    target = (
        Path(log_path)
        if log_path is not None
        else resolve_path(str((config or {}).get("paths", {}).get("log_file", "logs/app.log")))
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    resolved = str(target.resolve())
    for handler in logger.handlers:
        if isinstance(handler, RotatingFileHandler) and getattr(handler, "baseFilename", "") == resolved:
            return target

    file_handler = RotatingFileHandler(
        target,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(file_handler)
    return target
