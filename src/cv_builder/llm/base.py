"""Shared contracts and errors for LLM providers."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class LLMError(RuntimeError):
    """Raised when a provider call cannot produce usable structured output."""


class ProviderConfigError(LLMError):
    """Raised when the selected provider is missing required configuration."""


class RequestCancelled(Exception):
    """Raised when the caller cancels an in-flight LLM request."""


_SECRET_PATTERN = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,})", re.IGNORECASE
)


def sanitize_log_detail(text: Any, limit: int = 160) -> str:
    """Return a single-line, secret-scrubbed summary suitable for diagnostic logs."""
    cleaned = " ".join(str(text or "").split())
    cleaned = _SECRET_PATTERN.sub("[REDACTED]", cleaned)
    return cleaned[:limit]


def check_cancelled(cancel_event: threading.Event | None) -> None:
    """Raise RequestCancelled immediately when the caller event is set."""
    if cancel_event is not None and cancel_event.is_set():
        raise RequestCancelled("Request cancelled.")


def sleep_with_cancel(
    seconds: float,
    sleeper: Callable[[float], None],
    cancel_event: threading.Event | None,
) -> None:
    """Sleep in short slices so cancellation stops retry backoff immediately."""
    if cancel_event is None or sleeper is not time.sleep:
        check_cancelled(cancel_event)
        sleeper(seconds)
        check_cancelled(cancel_event)
        return
    if cancel_event.wait(timeout=max(0.0, seconds)):
        raise RequestCancelled("Request cancelled.")


@dataclass
class LLMResult:
    """A structured provider response plus call metadata."""

    payload: dict[str, Any]
    provider: str
    model: str
    cached: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    """Contract implemented by every LLM backend."""

    name: str
    model: str

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        on_chunk: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> LLMResult:
        """Return a JSON object conforming to the supplied schema."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating markdown code fences."""
    import json

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise LLMError(
            "The AI model returned an incomplete or unreadable response. Please try again or choose another model in Settings."
        ) from error
    if not isinstance(payload, dict):
        raise LLMError(
            "The AI model returned an unexpected response format. Please try again or choose another model in Settings."
        )
    return payload
