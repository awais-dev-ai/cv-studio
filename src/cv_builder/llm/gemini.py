"""Google Gemini provider using the official google-genai SDK."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from cv_builder.llm.base import (
    LLMError,
    LLMResult,
    check_cancelled,
    parse_json_object,
    sanitize_log_detail,
    sleep_with_cancel,
)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_NO_THINKING_BUDGET_MODELS: set[str] = set()
_THINKING_CACHE_LOCK = threading.Lock()
_LOG = logging.getLogger("cv_builder.llm.gemini")


def _status_code(error: Exception) -> int | None:
    for attribute in ("code", "status_code", "http_status"):
        value = getattr(error, attribute, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _uses_thinking_budget_zero(model: str) -> bool:
    with _THINKING_CACHE_LOCK:
        return model not in _NO_THINKING_BUDGET_MODELS


def _mark_thinking_budget_unsupported(model: str) -> None:
    with _THINKING_CACHE_LOCK:
        first_seen = model not in _NO_THINKING_BUDGET_MODELS
        _NO_THINKING_BUDGET_MODELS.add(model)
    if first_seen:
        _LOG.info("gemini_thinking_fallback model=%s", model)


def _is_thinking_config_error(error: Exception) -> bool:
    return _status_code(error) == 400


def _finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", None)
    return str(reason) if reason else ""


class GeminiProvider:
    """Structured-output Gemini client with retries, thinking disable, and clear errors."""

    name = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout_sec: int = 45,
        max_output_tokens: int = 8192,
        temperature: float = 0.2,
        retries: int = 1,
        client: Any = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.retries = retries
        self._client = client
        self._sleeper = sleeper

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.timeout_sec * 1000),
            )
        return self._client

    def _config(
        self, system: str, schema: dict[str, Any], disable_thinking: bool = True
    ) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "response_json_schema": schema,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if disable_thinking and hasattr(types, "ThinkingConfig"):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _build_config(
        self, system: str, schema: dict[str, Any], disable_thinking: bool
    ) -> Any:
        if not disable_thinking:
            try:
                return self._config(system, schema, disable_thinking=False)
            except TypeError:
                return self._config(system, schema)
        return self._config(system, schema)

    def _invoke(
        self,
        client: Any,
        user: str,
        config: Any,
        on_chunk: Callable[[str], None] | None,
        cancel_event: threading.Event | None,
    ) -> tuple[str, Any]:
        if on_chunk is not None and hasattr(client.models, "generate_content_stream"):
            chunks: list[str] = []
            last_resp: Any = None
            for chunk in client.models.generate_content_stream(
                model=self.model, contents=user, config=config
            ):
                check_cancelled(cancel_event)
                last_resp = chunk
                piece = getattr(chunk, "text", None) or ""
                if piece:
                    chunks.append(piece)
                    on_chunk(piece)
            return "".join(chunks), last_resp
        response = client.models.generate_content(
            model=self.model, contents=user, config=config
        )
        return getattr(response, "text", None) or "", response

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        on_chunk: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> LLMResult:
        """Generate one structured response, retrying transient failures."""
        client = self._get_client()
        disable_thinking = _uses_thinking_budget_zero(self.model)
        config = self._build_config(system, schema, disable_thinking)
        last_error: Exception | None = None
        retried_thinking = False
        attempt = 0

        while attempt <= self.retries:
            check_cancelled(cancel_event)
            try:
                text, response = self._invoke(client, user, config, on_chunk, cancel_event)
            except Exception as error:  # noqa: BLE001 - SDK raises provider-specific types
                last_error = error
                if disable_thinking and not retried_thinking and _is_thinking_config_error(error):
                    retried_thinking = True
                    disable_thinking = False
                    _mark_thinking_budget_unsupported(self.model)
                    config = self._build_config(system, schema, False)
                    continue
                status = _status_code(error)
                _LOG.warning(
                    "gemini_error model=%s status=%s exc=%s detail=%s attempt=%d",
                    self.model,
                    status,
                    type(error).__name__,
                    sanitize_log_detail(error),
                    attempt + 1,
                )
                if status in _RETRYABLE_STATUS and attempt < self.retries:
                    attempt += 1
                    sleep_with_cancel(2 ** (attempt - 1), self._sleeper, cancel_event)
                    continue
                raise LLMError(_friendly_error(error)) from error

            reason = _finish_reason(response)
            if not text:
                if reason:
                    _LOG.warning("gemini_empty model=%s finish_reason=%s", self.model, reason)
                raise LLMError("Gemini returned an empty response.")
            if "MAX_TOKENS" in reason.upper():
                _LOG.warning("gemini_truncated model=%s finish_reason=%s", self.model, reason)
                raise LLMError(
                    "Gemini response was cut off before finishing. Try a shorter CV or another model."
                )
            payload = parse_json_object(text)
            return LLMResult(
                payload=payload,
                provider=self.name,
                model=self.model,
                usage=_usage(response),
            )
        raise LLMError(_friendly_error(last_error)) from last_error


def _usage(response: Any) -> dict[str, Any]:
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return {}
    return {
        "prompt_tokens": getattr(metadata, "prompt_token_count", None),
        "output_tokens": getattr(metadata, "candidates_token_count", None),
        "total_tokens": getattr(metadata, "total_token_count", None),
    }


def _friendly_error(error: Exception | None) -> str:
    if error is None:
        return "Google Gemini request failed."
    status = _status_code(error)
    msg = str(error).lower()
    if status == 401:
        return "Google Gemini rejected the API key. Check GEMINI_API_KEY in Settings."
    if status == 403:
        return "Google Gemini denied access to this model. Check your API key permissions in Settings."
    if status == 404:
        if "no longer available" in msg:
            return "This Gemini model is no longer available for your account. Choose another model in Settings."
        return "Selected Google Gemini model was not found. Choose another model in Settings."
    if status == 429:
        return "Google Gemini rate limit or quota exceeded. Wait a moment and try again."
    if status == 503:
        return "Google Gemini is temporarily busy (HTTP 503). Try again in a moment or pick another model in Settings."
    if status == 504:
        return "Google Gemini timed out. Try again or pick a faster model in Settings."
    return "Google Gemini request failed. Check your API key, model, and internet connection."
