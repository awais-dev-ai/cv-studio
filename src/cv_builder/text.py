"""Shared text helpers."""

from __future__ import annotations

import re
from typing import Any

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: Any) -> str:
    """Convert a value to display text without XML/HTML control characters."""
    if value is None:
        return ""
    return _CONTROL_CHARS_RE.sub("", str(value)).strip()


def flatten_text(value: Any) -> str:
    """Return every non-empty string in a nested JSON value as newline text."""
    parts: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str) and node.strip():
            parts.append(node.strip())

    walk(value)
    return "\n".join(parts)
