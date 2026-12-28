"""Tests for provider construction, adapters, and error handling."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from conftest import isolate_env
from cv_builder.llm.base import LLMError, ProviderConfigError, parse_json_object
from cv_builder.llm.factory import build_provider, describe_provider, provider_name
from cv_builder.llm.gemini import GeminiProvider
from cv_builder.llm.openrouter import OpenRouterProvider, _message_text, _raise_for_status


def test_provider_name_resolution(monkeypatch):
    isolate_env(monkeypatch)

    assert provider_name({}) == "gemini"
    assert provider_name({"llm": {"provider": "openrouter"}}) == "openrouter"
    assert provider_name({}, override="gemini") == "gemini"

    with pytest.raises(ProviderConfigError, match="Unknown provider"):
        provider_name({}, override="bedrock")


def test_build_provider_requires_keys(monkeypatch):
    isolate_env(monkeypatch)

    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
        build_provider({}, override="gemini")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    with pytest.raises(ProviderConfigError, match="OPENROUTER_MODEL"):
        build_provider({"llm": {"openrouter": {"model": ""}}}, override="openrouter")


def test_build_provider_builds_both_backends(monkeypatch):
    isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gemini = build_provider({"llm": {"gemini": {"model": "gemini-test"}}}, "gemini")
    assert isinstance(gemini, GeminiProvider)
    assert gemini.model == "gemini-test"

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/model")
    openrouter = build_provider({}, "openrouter")
    assert isinstance(openrouter, OpenRouterProvider)
    assert openrouter.model == "vendor/model"


def test_build_provider_accepts_session_overrides_without_environment(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    provider = build_provider(
        {"llm": {"gemini": {"model": "configured-default"}}},
        "gemini",
        api_key_override="session-key",
        model_override="session-model",
    )

    assert provider.api_key == "session-key"
    assert provider.model == "session-model"
    assert "GEMINI_API_KEY" not in os.environ


def test_describe_provider_reports_readiness(monkeypatch):
    isolate_env(monkeypatch)

    status = describe_provider({"llm": {"gemini": {"model": ""}}})

    assert status["name"] == "gemini"
    assert status["ready"] is False
    assert status["model"] == ""
    assert "Settings" in status["message"]

    with_key_no_model = describe_provider(
        {"llm": {"gemini": {"model": ""}}}, api_key_override="session-key"
    )
    assert with_key_no_model["has_key"] is True
    assert with_key_no_model["model"] == ""
    assert with_key_no_model["ready"] is False
    assert "Select a model" in with_key_no_model["message"]


def test_describe_provider_uses_session_key_only_when_provided(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    status = describe_provider(
        {"llm": {"gemini": {"model": "configured-default"}}},
        api_key_override="session-key",
        model_override="session-model",
    )

    assert status["ready"] is True
    assert status["has_key"] is True
    assert status["model"] == "session-model"


def test_configured_model_takes_precedence_over_default_model(monkeypatch):
    isolate_env(monkeypatch)
    monkeypatch.setattr(
        "cv_builder.config._runtime_dotenv_values",
        {"GEMINI_API_KEY": "env-key", "GEMINI_MODEL": "gemini-3.5-flash"},
    )
    cfg = {
        "llm": {
            "gemini": {
                "model": "",
                "preferred_models": ["gemini-3.1-flash-lite", "gemini-3.5-flash"],
            }
        }
    }
    status = describe_provider(cfg, "gemini")
    assert status["model"] == "gemini-3.5-flash"
    assert status["curated_models"] == ["gemini-3.1-flash-lite", "gemini-3.5-flash"]

    provider = build_provider(cfg, "gemini")
    assert provider.model == "gemini-3.5-flash"

    overridden = build_provider(cfg, "gemini", model_override="gemini-2.5-pro")
    assert overridden.model == "gemini-2.5-pro"


def test_parse_json_object_handles_code_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('{"a": 1}') == {"a": 1}

    with pytest.raises(LLMError, match="incomplete or unreadable"):
        parse_json_object("{not json")
    with pytest.raises(LLMError, match="unexpected response format"):
        parse_json_object("[1, 2]")


class _FakeGeminiClient:
    def __init__(self, response):
        self.response = response
        self.models = SimpleNamespace(generate_content=self._generate)
        self.requests = []

    def _generate(self, **kwargs):
        self.requests.append(kwargs)
        return self.response


def test_gemini_returns_payload_and_usage():
    client = _FakeGeminiClient(
        SimpleNamespace(
            text='{"summary": "ok"}',
            usage_metadata=SimpleNamespace(
                prompt_token_count=10, candidates_token_count=4, total_token_count=14
            ),
        )
    )
    provider = GeminiProvider(
        model="gemini-test", api_key="test-key", client=client
    )

    result = provider.complete_json("system", "user", {"type": "object"})

    assert result.payload == {"summary": "ok"}
    assert result.usage["total_tokens"] == 14
    assert client.requests[0]["model"] == "gemini-test"
    assert client.requests[0]["config"].response_mime_type == "application/json"


def test_gemini_rejects_missing_key_and_empty_text():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiProvider(model="m", api_key="")

    provider = GeminiProvider(
        model="m", api_key="k", client=_FakeGeminiClient(SimpleNamespace(text=""))
    )
    with pytest.raises(LLMError, match="empty"):
        provider.complete_json("s", "u", {"type": "object"})


class _FakeResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)
        self.ok = 200 <= status_code < 300

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.bodies = []

    def post(self, url, json, headers, timeout):
        self.bodies.append(json)
        return self.responses.pop(0)


def _chat_response(content: str) -> _FakeResponse:
    return _FakeResponse(
        200,
        {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


def test_openrouter_falls_back_to_json_object_mode():
    session = _FakeSession(
        [
            _FakeResponse(400, {"error": "schema unsupported"}),
            _chat_response('{"summary": "ok"}'),
            _chat_response('{"summary": "second"}'),
        ]
    )
    provider = OpenRouterProvider(
        model="vendor/no-schema-model", api_key="key", session=session
    )

    first = provider.complete_json("system", "user", {"type": "object"})
    second = provider.complete_json("system", "user", {"type": "object"})

    assert first.payload == {"summary": "ok"}
    assert first.usage["total_tokens"] == 7
    assert second.payload == {"summary": "second"}
    assert [b["response_format"]["type"] for b in session.bodies] == [
        "json_schema",
        "json_object",
        "json_object",
    ]
    assert first.warnings == []


def test_openrouter_raises_actionable_errors():
    provider = OpenRouterProvider(
        model="vendor/model",
        api_key="key",
        session=_FakeSession([_FakeResponse(401, {"error": "bad key"})]),
    )

    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        provider.complete_json("s", "u", {"type": "object"})


def test_openrouter_requires_model_and_key():
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        OpenRouterProvider(model="m", api_key="")
    with pytest.raises(LLMError, match="OPENROUTER_MODEL"):
        OpenRouterProvider(model="", api_key="k")


def test_message_text_handles_content_parts():
    response = _FakeResponse(
        200, {"choices": [{"message": {"content": [{"text": "{\"a\": "}, {"text": "1}"}]}}]}
    )
    assert _message_text(response) == '{"a": 1}'

    with pytest.raises(LLMError, match="unexpected response shape"):
        _message_text(_FakeResponse(200, {}))


def test_raise_for_status_maps_common_errors():
    _raise_for_status(_FakeResponse(200, {}))

    with pytest.raises(LLMError, match="insufficient credits"):
        _raise_for_status(_FakeResponse(402, {"error": "no funds"}))
    with pytest.raises(LLMError, match="not found"):
        _raise_for_status(_FakeResponse(404, {"error": "missing"}))


def test_openrouter_stream_error_and_close_on_retry():
    import threading
    from cv_builder.llm.base import RequestCancelled

    closed = []

    class _ClosingResponse(_FakeResponse):
        def __init__(self, status_code: int, payload, lines=None):
            super().__init__(status_code, payload)
            self._lines = lines or []

        def iter_lines(self, decode_unicode=True):
            yield from self._lines

        def close(self):
            closed.append(self.status_code)

    class _StreamSession:
        def __init__(self, responses):
            self.responses = list(responses)

        def post(self, *args, **kwargs):
            return self.responses.pop(0)

    session = _StreamSession(
        [
            _ClosingResponse(503, {"error": "busy"}),
            _ClosingResponse(
                200,
                {},
                lines=['data: {"error": {"message": "upstream failed"}}'],
            ),
        ]
    )
    provider = OpenRouterProvider(
        model="vendor/sse-err",
        api_key="key",
        session=session,
        retries=1,
        sleeper=lambda _: None,
    )
    with pytest.raises(LLMError, match="error while generating"):
        provider.complete_json("s", "u", {"type": "object"}, on_chunk=lambda _: None)
    assert closed == [503, 200]

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RequestCancelled):
        provider.complete_json(
            "s", "u", {"type": "object"}, cancel_event=cancel
        )


def test_gemini_disables_thinking_and_caches_fallback():
    import threading
    from cv_builder.llm.base import RequestCancelled

    class _ThinkingError(Exception):
        code = 400

    class _FallbackClient:
        def __init__(self):
            self.configs = []
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs):
            cfg = kwargs["config"]
            self.configs.append(cfg)
            if len(self.configs) == 1:
                raise _ThinkingError("thinking_budget is not supported for this model")
            return SimpleNamespace(
                text='{"ok": true}',
                candidates=[],
                usage_metadata=None,
            )

    client = _FallbackClient()
    provider = GeminiProvider(
        model="gemini-no-think-test", api_key="test-key", client=client
    )
    first = provider.complete_json("s", "u", {"type": "object"})
    second = provider.complete_json("s", "u", {"type": "object"})

    assert first.payload == {"ok": True}
    assert second.payload == {"ok": True}
    assert client.configs[0].thinking_config.thinking_budget == 0
    assert client.configs[1].thinking_config is None
    assert client.configs[2].thinking_config is None

    # Generic 400 INVALID_ARGUMENT (without "thinking" in text) must also fall back.
    class _GenericFallbackClient:
        def __init__(self):
            self.configs = []
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs):
            self.configs.append(kwargs["config"])
            if len(self.configs) == 1:
                raise _ThinkingError("Request contains an invalid argument.")
            return SimpleNamespace(text='{"ok": true}', candidates=[], usage_metadata=None)

    generic_client = _GenericFallbackClient()
    generic_provider = GeminiProvider(
        model="gemini-generic-400-test", api_key="test-key", client=generic_client
    )
    assert generic_provider.complete_json("s", "u", {"type": "object"}).payload == {"ok": True}
    assert generic_client.configs[0].thinking_config.thinking_budget == 0
    assert generic_client.configs[1].thinking_config is None

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RequestCancelled):
        provider.complete_json("s", "u", {"type": "object"}, cancel_event=cancel)
