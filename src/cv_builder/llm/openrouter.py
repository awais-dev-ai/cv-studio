"""OpenRouter provider using its OpenAI-compatible chat completions API."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable

import requests

from cv_builder.llm.base import (
    LLMError,
    LLMResult,
    check_cancelled,
    parse_json_object,
    sanitize_log_detail,
    sleep_with_cancel,
)
from cv_builder.llm.schema import to_strict_schema

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_SCHEMA_REJECTED_STATUS = {400, 422}
_NO_JSON_SCHEMA_MODELS: set[tuple[str, str]] = set()
_SCHEMA_CACHE_LOCK = threading.Lock()
_LOG = logging.getLogger("cv_builder.llm.openrouter")


def _uses_json_schema(base_url: str, model: str) -> bool:
    with _SCHEMA_CACHE_LOCK:
        return (base_url, model) not in _NO_JSON_SCHEMA_MODELS


def _mark_json_schema_unsupported(base_url: str, model: str, status: int) -> None:
    key = (base_url, model)
    with _SCHEMA_CACHE_LOCK:
        first_seen = key not in _NO_JSON_SCHEMA_MODELS
        _NO_JSON_SCHEMA_MODELS.add(key)
    if first_seen:
        _LOG.info("openrouter_schema_fallback model=%s status=%d", model, status)


class OpenRouterProvider:
    """Structured-output OpenRouter client with schema fallback and retries."""

    name = "openrouter"

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_sec: int = 90,
        max_output_tokens: int = 8192,
        temperature: float = 0.2,
        retries: int = 2,
        http_referer: str = "",
        app_title: str = "CV Studio",
        session: requests.Session | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set.")
        if not model:
            raise LLMError(
                "OPENROUTER_MODEL is not set. Copy a structured-output model ID "
                "from https://openrouter.ai/models into .env."
            )
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.retries = retries
        self.http_referer = http_referer
        self.app_title = app_title
        self._session = session or requests.Session()
        self._sleeper = sleeper

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.app_title:
            headers["X-OpenRouter-Title"] = self.app_title
        return headers

    def _body(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        use_json_schema: bool,
        stream: bool = False,
    ) -> dict[str, Any]:
        system_text = system
        response_format: dict[str, Any]
        if use_json_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "cv_payload",
                    "strict": True,
                    "schema": to_strict_schema(schema),
                },
            }
        else:
            system_text = (
                f"{system}\n\nRespond with a single JSON object that conforms to this schema:\n"
                f"{json.dumps(schema, ensure_ascii=False)}"
            )
            response_format = {"type": "json_object"}
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": response_format,
        }
        if stream:
            body["stream"] = True
        return body

    def _post(
        self,
        body: dict[str, Any],
        stream: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> requests.Response:
        url = f"{self.base_url}/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            check_cancelled(cancel_event)
            try:
                kwargs: dict[str, Any] = {
                    "json": body,
                    "headers": self._headers(),
                    "timeout": self.timeout_sec,
                }
                if stream:
                    kwargs["stream"] = True
                response = self._session.post(url, **kwargs)
            except requests.RequestException as error:
                last_error = error
                _LOG.warning(
                    "openrouter_network_error model=%s attempt=%d err=%s",
                    self.model,
                    attempt + 1,
                    sanitize_log_detail(type(error).__name__),
                )
                if attempt < self.retries:
                    sleep_with_cancel(2**attempt, self._sleeper, cancel_event)
                    continue
                raise LLMError(
                    "Could not reach OpenRouter. Check your internet connection and try again."
                ) from error
            if response.status_code in _RETRYABLE_STATUS and attempt < self.retries:
                _LOG.info(
                    "openrouter_retry model=%s status=%d attempt=%d",
                    self.model,
                    response.status_code,
                    attempt + 1,
                )
                _close_quietly(response)
                sleep_with_cancel(2**attempt, self._sleeper, cancel_event)
                continue
            return response
        raise LLMError("OpenRouter request failed after retries. Please try again.") from last_error

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        on_chunk: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> LLMResult:
        """Generate one structured response, falling back to JSON mode if needed."""
        stream = on_chunk is not None
        use_schema = _uses_json_schema(self.base_url, self.model)
        response = self._post(self._body(system, user, schema, use_schema, stream), stream, cancel_event)
        if use_schema and response.status_code in _SCHEMA_REJECTED_STATUS:
            _mark_json_schema_unsupported(self.base_url, self.model, response.status_code)
            _close_quietly(response)
            response = self._post(self._body(system, user, schema, False, stream), stream, cancel_event)
        try:
            _raise_for_status(response, self.model)
            if stream and on_chunk is not None:
                text, usage = _read_sse_text(response, on_chunk, self.model, cancel_event), {}
            else:
                text, usage = _message_text(response), _usage(response)
        finally:
            _close_quietly(response)
        return LLMResult(payload=parse_json_object(text), provider=self.name, model=self.model, usage=usage)


def _close_quietly(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - best-effort socket cleanup
            pass


def _raise_for_status(response: requests.Response, model: str = "") -> None:
    status = response.status_code
    if response.ok:
        return
    detail = ""
    try:
        detail = sanitize_log_detail(response.json().get("error", ""))
    except (ValueError, AttributeError):
        detail = sanitize_log_detail(getattr(response, "text", ""))
    _LOG.warning(
        "openrouter_error model=%s status=%d detail=%s", model or "unknown", status, detail
    )
    if status == 401:
        raise LLMError("OpenRouter rejected the API key. Check OPENROUTER_API_KEY in Settings.")
    if status == 402:
        raise LLMError("OpenRouter account has insufficient credits.")
    if status == 404:
        raise LLMError(
            "Selected OpenRouter model was not found. Choose another model in Settings."
        )
    if status == 429:
        raise LLMError("OpenRouter rate limit exceeded. Wait a moment and try again.")
    raise LLMError(f"OpenRouter request failed (HTTP {status}). Please try again or pick another model.")


def _read_sse_text(
    response: requests.Response,
    on_chunk: Callable[[str], None],
    model: str = "",
    cancel_event: threading.Event | None = None,
) -> str:
    chunks: list[str] = []
    for raw_line in response.iter_lines(decode_unicode=True):
        check_cancelled(cancel_event)
        if not raw_line or not raw_line.startswith("data:"):
            continue
        data_str = raw_line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            event = json.loads(data_str)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("error"):
            detail = sanitize_log_detail(event["error"])
            _LOG.warning("openrouter_stream_error model=%s detail=%s", model or "unknown", detail)
            raise LLMError(
                "OpenRouter returned an error while generating the CV. Please try again or pick another model."
            )
        try:
            delta = event["choices"][0]["delta"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
        if delta:
            chunks.append(delta)
            on_chunk(delta)
    text = "".join(chunks).strip()
    if not text:
        raise LLMError("OpenRouter returned an empty streamed response.")
    return text


def _message_text(response: requests.Response) -> str:
    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LLMError("OpenRouter returned an unexpected response shape.") from error
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise LLMError("OpenRouter returned an empty response.")
    return content


def _usage(response: requests.Response) -> dict[str, Any]:
    try:
        usage = response.json().get("usage") or {}
    except ValueError:
        return {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
