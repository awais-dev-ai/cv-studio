"""Provider selection and construction from configuration and environment."""

from __future__ import annotations

from typing import Any

from cv_builder.config import env_key_source, get_env
from cv_builder.llm.base import LLMProvider, ProviderConfigError
from cv_builder.llm.gemini import GeminiProvider
from cv_builder.llm.openrouter import OpenRouterProvider

PROVIDERS: tuple[str, ...] = ("gemini", "openrouter")
PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Google Gemini",
    "openrouter": "OpenRouter",
}
PROVIDER_ENV_VARS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
PROVIDER_MODEL_ENV_VARS: dict[str, str] = {
    "gemini": "GEMINI_MODEL",
    "openrouter": "OPENROUTER_MODEL",
}


def auto_select_provider(config: dict[str, Any]) -> str:
    """Choose explicit env provider, or the first provider with a key set, else config default."""
    explicit = get_env("LLM_PROVIDER").strip().lower()
    if explicit in PROVIDERS:
        return explicit
    for candidate in PROVIDERS:
        if env_key_source(PROVIDER_ENV_VARS[candidate]) != "none":
            return candidate
    return provider_name(config)


def provider_name(config: dict[str, Any], override: str | None = None) -> str:
    """Resolve the active provider: explicit argument, environment, then config."""
    name = (
        override
        or get_env("LLM_PROVIDER")
        or str(config.get("llm", {}).get("provider", "gemini"))
    )
    name = name.strip().lower()
    if name not in PROVIDERS:
        raise ProviderConfigError(
            f"Unknown provider '{name}'. Set LLM_PROVIDER to one of: "
            + ", ".join(PROVIDERS)
        )
    return name


def build_provider(
    config: dict[str, Any],
    override: str | None = None,
    *,
    api_key_override: str | None = None,
    model_override: str | None = None,
    timeout_sec: int | None = None,
    max_output_tokens: int | None = None,
    retries: int | None = None,
) -> LLMProvider:
    """Construct the configured provider, raising actionable configuration errors."""
    llm = config.get("llm", {})
    name = provider_name(config, override)
    effective_retries = int(llm.get("retries", 2)) if retries is None else int(retries)

    if name == "gemini":
        settings = llm.get("gemini", {})
        api_key = (api_key_override or get_env("GEMINI_API_KEY")).strip()
        if not api_key:
            raise ProviderConfigError(
                "GEMINI_API_KEY is not set. Add your Google Gemini API key in Settings or .env."
            )
        model = (model_override or "").strip() or configured_model(config, "gemini")
        if not model:
            raise ProviderConfigError(
                "GEMINI_MODEL is not set. Select a Gemini model in Settings."
            )
        return GeminiProvider(
            model=model,
            api_key=api_key,
            timeout_sec=int(settings.get("timeout_sec", 45)) if timeout_sec is None else int(timeout_sec),
            max_output_tokens=(
                int(settings.get("max_output_tokens", 8192))
                if max_output_tokens is None
                else int(max_output_tokens)
            ),
            temperature=float(settings.get("temperature", 0.2)),
            retries=effective_retries,
        )

    settings = llm.get("openrouter", {})
    api_key = (api_key_override or get_env("OPENROUTER_API_KEY")).strip()
    if not api_key:
        raise ProviderConfigError(
            "OPENROUTER_API_KEY is not set. Add your OpenRouter API key in Settings or .env."
        )
    model = (model_override or "").strip() or configured_model(config, "openrouter")
    if not model:
        raise ProviderConfigError(
            "OPENROUTER_MODEL is not set. Select a model in Settings or set OPENROUTER_MODEL."
        )
    return OpenRouterProvider(
        model=model,
        api_key=api_key,
        base_url=get_env("OPENROUTER_BASE_URL")
        or str(settings.get("base_url", "https://openrouter.ai/api/v1")),
        timeout_sec=int(settings.get("timeout_sec", 45)) if timeout_sec is None else int(timeout_sec),
        max_output_tokens=(
            int(settings.get("max_output_tokens", 8192))
            if max_output_tokens is None
            else int(max_output_tokens)
        ),
        temperature=float(settings.get("temperature", 0.2)),
        retries=effective_retries,
        http_referer=get_env("OPENROUTER_HTTP_REFERER")
        or str(settings.get("http_referer", "")),
        app_title=get_env("OPENROUTER_APP_TITLE")
        or str(settings.get("app_title", "CV Studio")),
    )


def curated_models(config: dict[str, Any], name: str) -> list[str]:
    """Return the configured curated text-only model IDs for a provider."""
    settings = config.get("llm", {}).get(name, {})
    raw = settings.get("preferred_models") if isinstance(settings, dict) else None
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def configured_model(config: dict[str, Any], name: str) -> str:
    """Resolve the saved model: .env -> config model. Returns empty string if unset."""
    settings = config.get("llm", {}).get(name, {})
    env_var = PROVIDER_MODEL_ENV_VARS[name]
    configured = str(settings.get("model", "")).strip() if isinstance(settings, dict) else ""
    return get_env(env_var).strip() or configured


def describe_provider(
    config: dict[str, Any],
    override: str | None = None,
    *,
    api_key_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Return provider readiness and key-source details for the UI without raising."""
    try:
        name = provider_name(config, override)
    except ProviderConfigError as error:
        return {
            "name": "unknown",
            "label": "Unknown",
            "model": "",
            "selected_model": "",
            "curated_models": [],
            "ready": False,
            "has_key": False,
            "key_source": "none",
            "message": str(error),
        }

    label = PROVIDER_LABELS[name]
    env_var = PROVIDER_ENV_VARS[name]
    source = env_key_source(env_var, api_key_override or "")
    has_key = source != "none"
    selected = (model_override or "").strip()
    saved_model = configured_model(config, name)
    model = (selected or saved_model) if has_key else saved_model
    if not has_key:
        message = "Add an API key in Settings to use AI features."
    elif not model:
        message = "Select a model in Settings to continue."
    else:
        message = ""
    return {
        "name": name,
        "label": label,
        "model": model,
        "selected_model": selected,
        "curated_models": curated_models(config, name),
        "ready": not message,
        "has_key": has_key,
        "key_source": source,
        "message": message,
    }
