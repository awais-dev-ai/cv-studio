"""Unit tests for dynamic model discovery, error surfacing, and streaming."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from cv_builder.llm.base import LLMError
from cv_builder.llm.gemini import GeminiProvider
from cv_builder.llm.models import list_provider_models
from cv_builder.llm.openrouter import OpenRouterProvider
from cv_builder.ui.errors import user_facing_error


def test_user_facing_error_preserves_llm_error() -> None:
    err = LLMError("Gemini rate limit or quota exceeded.")
    assert user_facing_error(err, "build") == "Gemini rate limit or quota exceeded."


def test_openrouter_lists_only_free_models() -> None:
    from cv_builder.llm.models import clear_models_cache

    clear_models_cache()
    config = {
        "llm": {
            "openrouter": {
                "preferred_models": ["google/gemma-4-26b-a4b-it:free"],
                "exclude_ids": ["openrouter/free"],
            }
        }
    }
    fake_resp = MagicMock(
        ok=True,
        json=lambda: {
            "data": [
                {
                    "id": "google/gemma-4-26b-a4b-it:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format"],
                },
                {
                    "id": "z-ai/glm-5.3:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format", "structured_outputs"],
                },
                {
                    "id": "google/lyria-4",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text", "audio"]},
                    "supported_parameters": ["response_format"],
                },
                {
                    "id": "~z-ai/glm-latest:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format", "structured_outputs"],
                },
                {
                    "id": "nvidia/nemotron-3.5-lightning:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["temperature"],
                },
                {
                    "id": "openai/gpt-4o",
                    "pricing": {"prompt": "0.005", "completion": "0.015"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format", "structured_outputs"],
                },
                {
                    "id": "openrouter/free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format", "structured_outputs"],
                },
                {
                    "id": "recursive/flint-v1.1:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"output_modalities": ["text"]},
                    "supported_parameters": ["response_format"],
                },
            ]
        },
    )
    with patch("cv_builder.llm.models.requests.get", return_value=fake_resp) as mock_get:
        models = list_provider_models("openrouter", "sk-or-test", config=config)
        cached = list_provider_models("openrouter", "sk-or-test", config=config)
    assert models == [
        "google/gemma-4-26b-a4b-it:free",
        "z-ai/glm-5.3:free",
        "recursive/flint-v1.1:free",
    ]
    assert cached == models
    assert mock_get.call_count == 1


def test_gemini_model_filter_and_ranking() -> None:
    from cv_builder.llm.models import _rank_gemini_models

    ranked = _rank_gemini_models(
        [
            "gemini-2.5-pro",
            "gemini-2.5-flash-image",
            "gemini-2.5-flash-tts",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-embedding-001",
            "aqa",
        ],
        preferred=["gemini-3.1-flash-lite", "gemini-3.5-flash"],
        excluded_tokens=["gemini-2.5-flash", "image", "tts", "embedding", "aqa"],
    )
    assert ranked == [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
        "gemini-2.5-pro",
    ]


def test_save_settings_clears_stale_build_error() -> None:
    from cv_builder.ui.settings_actions import handle_settings_action

    state = {
        "llm_provider": "gemini",
        "gemini_api_key": "sess-key",
        "build_error": "Old failed build error.",
    }
    handled = handle_settings_action(
        "save_settings",
        {"provider": "gemini", "model": "gemini-3.1-flash-lite", "remember_key": False},
        state,
        {"llm": {"gemini": {"model": "gemini-3.1-flash-lite"}}},
    )
    assert handled is True
    assert state["build_error"] == ""


def test_gemini_provider_streams_chunks() -> None:
    fake_client = MagicMock()
    fake_client.models.generate_content_stream.return_value = [
        SimpleNamespace(text='{"a": ', usage_metadata=None),
        SimpleNamespace(text="1}", usage_metadata=None),
    ]
    provider = GeminiProvider(model="gemini-3.1-flash-lite", api_key="test-key", client=fake_client)
    provider._config = MagicMock(return_value={})  # type: ignore[method-assign]
    seen: list[str] = []
    result = provider.complete_json("sys", "usr", {}, on_chunk=seen.append)
    assert seen == ['{"a": ', "1}"]
    assert result.payload == {"a": 1}


def test_openrouter_provider_streams_sse_chunks() -> None:
    fake_session = MagicMock()
    fake_resp = MagicMock(ok=True, status_code=200)
    fake_resp.iter_lines.return_value = [
        'data: {"choices":[{"delta":{"content":"{\\"a\\": "}}]}',
        'data: {"choices":[{"delta":{"content":"2}"}}]}',
        "data: [DONE]",
    ]
    fake_session.post.return_value = fake_resp
    provider = OpenRouterProvider(
        model="meta-llama/llama-3.3-70b-instruct:free",
        api_key="sk-or-test",
        session=fake_session,
    )
    seen: list[str] = []
    result = provider.complete_json("sys", "usr", {}, on_chunk=seen.append)
    assert seen == ['{"a": ', "2}"]
    assert result.payload == {"a": 2}
