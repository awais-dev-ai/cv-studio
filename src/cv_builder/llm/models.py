"""Dynamic, text-only model discovery for Gemini and OpenRouter free models."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

import requests

from cv_builder.llm.base import LLMError
from cv_builder.llm.gemini import _status_code

_DEFAULT_CACHE_TTL_SEC = 300
_MODELS_CACHE: dict[tuple[str, str, str, str], tuple[float, list[str]]] = {}
_CACHE_LOCK = threading.Lock()


def _provider_cfg(config: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    llm = config.get("llm")
    section = llm.get(name) if isinstance(llm, dict) else None
    return section if isinstance(section, dict) else {}


def _str_list(cfg: dict[str, Any], key: str) -> list[str]:
    raw = cfg.get(key)
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def _cache_key(
    provider: str, api_key: str, base_url: str, cfg: dict[str, Any]
) -> tuple[str, str, str, str]:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    filter_sig = hashlib.sha256(
        repr(
            (
                _str_list(cfg, "preferred_models"),
                _str_list(cfg, "excluded_tokens"),
                _str_list(cfg, "exclude_ids"),
            )
        ).encode("utf-8")
    ).hexdigest()[:8]
    return (provider, digest, base_url.rstrip("/"), filter_sig)


def clear_models_cache() -> None:
    """Clear the in-memory model-discovery cache."""
    with _CACHE_LOCK:
        _MODELS_CACHE.clear()


def _rank_gemini_models(
    models: list[str],
    preferred: list[str] | None = None,
    excluded_tokens: list[str] | None = None,
) -> list[str]:
    tokens = [t.lower() for t in (excluded_tokens or [])]
    order = preferred or []
    filtered = [
        name
        for name in set(models)
        if not any(token in name.lower() for token in tokens)
    ]

    def _sort_key(name: str) -> tuple[int, int, str]:
        if name in order:
            return (0, order.index(name), name)
        if "flash" in name and "preview" not in name and "exp" not in name:
            return (1, 0, name)
        if "flash" in name:
            return (2, 0, name)
        return (3, 0, name)

    return sorted(filtered, key=_sort_key)


def _is_free_openrouter_model(entry: dict[str, Any]) -> bool:
    model_id = str(entry.get("id", ""))
    pricing = entry.get("pricing") or {}
    prompt_cost = str(pricing.get("prompt", "")).strip()
    completion_cost = str(pricing.get("completion", "")).strip()
    if prompt_cost in {"0", "0.0"} and completion_cost in {"0", "0.0"}:
        return True
    return model_id.endswith(":free")


def _is_cv_compatible_openrouter_model(
    entry: dict[str, Any], exclude_ids: set[str]
) -> bool:
    model_id = str(entry.get("id", "")).strip()
    if not model_id or model_id.startswith("~") or model_id in exclude_ids:
        return False
    if not _is_free_openrouter_model(entry):
        return False
    arch = entry.get("architecture")
    if isinstance(arch, dict):
        output_mods = arch.get("output_modalities")
        if isinstance(output_mods, list) and [str(m).lower() for m in output_mods] != ["text"]:
            return False
    params = entry.get("supported_parameters")
    if isinstance(params, list) and "response_format" not in params:
        return False
    return True


def _rank_openrouter_models(
    entries: list[dict[str, Any]],
    preferred: list[str] | None = None,
    exclude_ids: list[str] | None = None,
) -> list[str]:
    order = preferred or []
    excluded = {item.strip() for item in (exclude_ids or [])}
    seen: dict[str, bool] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not _is_cv_compatible_openrouter_model(entry, excluded):
            continue
        model_id = str(entry["id"]).strip()
        params = entry.get("supported_parameters")
        has_structured = isinstance(params, list) and "structured_outputs" in params
        seen[model_id] = seen.get(model_id, False) or has_structured

    def _sort_key(model_id: str) -> tuple[int, int, int, str]:
        in_preferred = 0 if model_id in order else 1
        pref_idx = order.index(model_id) if model_id in order else 0
        structured_rank = 0 if seen[model_id] else 1
        return (in_preferred, pref_idx, structured_rank, model_id)

    return sorted(seen.keys(), key=_sort_key)


def list_provider_models(
    provider: str,
    api_key: str,
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_sec: int = 15,
    cache_ttl_sec: int = _DEFAULT_CACHE_TTL_SEC,
    config: dict[str, Any] | None = None,
) -> list[str]:
    """Return filtered, ranked text-only model IDs for the given provider and API key."""
    name = provider.strip().lower()
    if name not in {"gemini", "openrouter"}:
        raise ValueError(f"Unsupported provider: {provider}")
    cfg = _provider_cfg(config, name)
    if cache_ttl_sec > 0 and api_key:
        key = _cache_key(name, api_key, base_url, cfg)
        with _CACHE_LOCK:
            entry = _MODELS_CACHE.get(key)
            if entry and (time.monotonic() - entry[0]) < cache_ttl_sec:
                return list(entry[1])

    if name == "gemini":
        models = _list_gemini_models(api_key, timeout_sec=timeout_sec, cfg=cfg)
    else:
        models = _list_openrouter_free_models(
            api_key, base_url=base_url, timeout_sec=timeout_sec, cfg=cfg
        )
    if cache_ttl_sec > 0 and api_key and models:
        with _CACHE_LOCK:
            _MODELS_CACHE[_cache_key(name, api_key, base_url, cfg)] = (
                time.monotonic(),
                list(models),
            )
    return models


def _list_gemini_models(
    api_key: str, timeout_sec: int = 15, cfg: dict[str, Any] | None = None
) -> list[str]:
    if not api_key:
        raise ValueError("Enter a Google Gemini API key first.")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_sec * 1000),
    )
    models: list[str] = []
    try:
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            name = str(getattr(model, "name", "") or "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name and name not in models:
                models.append(name)
    except Exception as error:  # noqa: BLE001 - SDK raises provider-specific types
        status = _status_code(error)
        if status in {400, 401, 403}:
            raise LLMError(
                "Google Gemini rejected this API key. Check that you copied the full key and try again."
            ) from error
        if status == 429:
            raise LLMError(
                "Google Gemini rate limit exceeded. Wait a moment and try again."
            ) from error
        raise LLMError(
            "Could not load Google Gemini models. Check your API key and internet connection."
        ) from error
    provider_cfg = cfg or {}
    return _rank_gemini_models(
        models,
        preferred=_str_list(provider_cfg, "preferred_models"),
        excluded_tokens=_str_list(provider_cfg, "excluded_tokens"),
    )


def _list_openrouter_free_models(
    api_key: str,
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_sec: int = 15,
    cfg: dict[str, Any] | None = None,
) -> list[str]:
    if not api_key:
        raise ValueError("Enter an OpenRouter API key first.")
    url = f"{base_url.rstrip('/')}/models"
    try:
        response = requests.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_sec,
        )
    except requests.Timeout as error:
        raise LLMError("OpenRouter timed out while loading models. Please try again.") from error
    except requests.RequestException as error:
        raise LLMError(
            "Could not reach OpenRouter. Check your internet connection and try again."
        ) from error
    if not response.ok:
        if response.status_code in {401, 403}:
            raise LLMError(
                "OpenRouter rejected this API key. Check that you copied the full key and try again."
            )
        if response.status_code == 429:
            raise LLMError("OpenRouter rate limit exceeded. Wait a moment and try again.")
        raise LLMError(f"OpenRouter could not load models right now (HTTP {response.status_code}).")
    try:
        data = response.json().get("data") or []
    except ValueError as error:
        raise LLMError("OpenRouter returned an unreadable model list. Please try again.") from error
    provider_cfg = cfg or {}
    return _rank_openrouter_models(
        data,
        preferred=_str_list(provider_cfg, "preferred_models"),
        exclude_ids=_str_list(provider_cfg, "exclude_ids"),
    )
