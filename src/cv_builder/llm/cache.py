"""Disk cache for deterministic provider responses."""

from __future__ import annotations

import hashlib
import inspect
import json
import threading
from pathlib import Path
from typing import Any, Callable

from cv_builder.llm.base import LLMProvider, LLMResult, check_cancelled


class ResponseCache:
    """Store and retrieve provider responses keyed by request content."""

    def __init__(self, directory: Path, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled

    def key(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        schema: dict[str, Any],
    ) -> str:
        """Build a stable cache key for one request."""
        material = json.dumps(
            {
                "provider": provider,
                "model": model,
                "system": system,
                "user": user,
                "schema": schema,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a cached payload, or None when absent or disabled."""
        if not self.enabled:
            return None
        path = self.directory / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, result: LLMResult) -> None:
        """Persist one provider result; failures never break the pipeline."""
        if not self.enabled:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            entry = {
                "payload": result.payload,
                "provider": result.provider,
                "model": result.model,
                "usage": result.usage,
            }
            (self.directory / f"{key}.json").write_text(
                json.dumps(entry, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            return


def _call_provider(
    provider: LLMProvider,
    system: str,
    user: str,
    schema: dict[str, Any],
    on_chunk: Callable[[str], None] | None,
    cancel_event: threading.Event | None,
) -> LLMResult:
    kwargs: dict[str, Any] = {}
    if on_chunk is not None:
        kwargs["on_chunk"] = on_chunk
    if cancel_event is not None:
        try:
            params = inspect.signature(provider.complete_json).parameters
        except (TypeError, ValueError):
            params = {}
        if "cancel_event" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            kwargs["cancel_event"] = cancel_event
    return provider.complete_json(system, user, schema, **kwargs)


def complete_json(
    provider: LLMProvider,
    system: str,
    user: str,
    schema: dict[str, Any],
    cache: ResponseCache | None = None,
    on_chunk: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> LLMResult:
    """Call a provider through the cache, if one is configured."""
    check_cancelled(cancel_event)
    if cache is None:
        return _call_provider(provider, system, user, schema, on_chunk, cancel_event)
    key = cache.key(provider.name, provider.model, system, user, schema)
    cached = cache.get(key)
    if cached is not None:
        if on_chunk is not None:
            on_chunk(json.dumps(cached["payload"], indent=2, ensure_ascii=False))
        return LLMResult(
            payload=cached["payload"],
            provider=str(cached.get("provider", provider.name)),
            model=str(cached.get("model", provider.model)),
            cached=True,
            usage=dict(cached.get("usage", {})),
        )
    result = _call_provider(provider, system, user, schema, on_chunk, cancel_event)
    cache.set(key, result)
    return result
