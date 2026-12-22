"""Action handlers for LLM provider settings and API key management."""

from __future__ import annotations

from typing import Any, MutableMapping

from cv_builder.config import env_key_source, get_env, has_saved_env, remove_saved_env, upsert_dotenv
from cv_builder.llm.factory import (
    PROVIDER_ENV_VARS,
    PROVIDER_LABELS,
    PROVIDER_MODEL_ENV_VARS,
    configured_model,
)
from cv_builder.llm.models import list_provider_models
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import set_notice


def _persist_provider_model(provider: str, model: str) -> None:
    """Persist active provider and selected model ID in .env."""
    upsert_dotenv("LLM_PROVIDER", provider)
    if model:
        upsert_dotenv(PROVIDER_MODEL_ENV_VARS[provider], model)


def _provider(payload: dict[str, Any], state: MutableMapping[str, Any]) -> str | None:
    """Return the requested provider, or record an error when unsupported."""
    provider = str(payload.get("provider", state.get("llm_provider", "gemini")))
    if provider in PROVIDER_ENV_VARS:
        state["models_error"] = ""
        state["models_message"] = ""
        return provider
    state["models_error"] = "Please select Google Gemini or OpenRouter."
    return None


def _save(
    provider: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    config: dict[str, Any],
) -> None:
    label = PROVIDER_LABELS[provider]
    env_var = PROVIDER_ENV_VARS[provider]
    entered_key = str(payload.get("api_key", "")).strip()
    existing_session_key = str(state.get(f"{provider}_api_key", "")).strip()
    existing_env_key = get_env(env_var)
    active_key = entered_key or existing_session_key or existing_env_key
    selected_model = str(payload.get("model", "")).strip()
    effective_model = selected_model or configured_model(config, provider)

    state["settings_error"] = ""
    if not active_key:
        state["settings_error"] = f"Enter an API key for {label} before saving."
        return
    if not effective_model:
        state["settings_error"] = f"Select a {label} model before saving."
        return

    state["llm_provider"] = provider
    state["build_error"] = ""
    state[f"{provider}_model"] = effective_model
    if entered_key:
        state[f"{provider}_api_key"] = entered_key

    remember = bool(payload.get("remember_key"))
    if remember:
        key_to_save = entered_key or existing_session_key or existing_env_key
        try:
            upsert_dotenv(env_var, key_to_save)
            _persist_provider_model(provider, effective_model)
        except (OSError, ValueError):
            state["settings_error"] = (
                "Could not save your key on this device. Check folder permissions and try again."
            )
            return
        state[f"{provider}_api_key"] = ""
        set_notice(state, f"{label} settings and API key saved on this device.")
        return

    try:
        _persist_provider_model(provider, effective_model)
    except (OSError, ValueError):
        state["settings_error"] = (
            "Could not save your model choice on this device. Check folder permissions."
        )
        return
    if entered_key:
        set_notice(state, f"{label} model saved; API key stays active for this session only.")
    else:
        set_notice(state, f"{label} model saved on this device.")


def _delete_key(provider: str, state: MutableMapping[str, Any]) -> None:
    label = PROVIDER_LABELS[provider]
    env_var = PROVIDER_ENV_VARS[provider]
    session_key = str(state.get(f"{provider}_api_key", "")).strip()
    source = env_key_source(env_var, session_key)

    state["settings_error"] = ""
    if source == "none":
        set_notice(state, f"No saved {label} API key to remove.")
        return
    if source == "env":
        state["settings_error"] = (
            f"This {label} key comes from your computer's environment settings and cannot be removed here."
        )
        return

    if source == "saved":
        try:
            remove_saved_env(env_var)
            remove_saved_env(PROVIDER_MODEL_ENV_VARS[provider])
            if has_saved_env("LLM_PROVIDER") and get_env("LLM_PROVIDER").lower() == provider:
                remove_saved_env("LLM_PROVIDER")
        except OSError:
            state["settings_error"] = "Could not remove the saved key. Check folder permissions."
            return
    state[f"{provider}_api_key"] = ""
    state[f"{provider}_models"] = []
    state[f"{provider}_model"] = ""
    state["models_error"] = ""
    state["models_message"] = ""
    message = (
        f"Saved {label} API key removed from this device."
        if source == "saved"
        else f"Session {label} API key cleared."
    )
    set_notice(state, message)


def _fetch_models(
    provider: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    config: dict[str, Any],
) -> None:
    label = PROVIDER_LABELS[provider]
    env_var = PROVIDER_ENV_VARS[provider]
    entered_key = str(payload.get("api_key", "")).strip()
    api_key = entered_key or str(state.get(f"{provider}_api_key", "")).strip() or get_env(env_var)
    if not api_key:
        state["models_error"] = f"Paste a {label} API key above first, then click Load models."
        return
    try:
        cache_ttl = int(config.get("llm", {}).get("models_cache_ttl_sec", 300))
        models = list_provider_models(
            provider, api_key, cache_ttl_sec=cache_ttl, config=config
        )
    except Exception as error:
        state["models_error"] = user_facing_error(error, "settings")
        return
    state[f"{provider}_models"] = models
    if entered_key:
        state[f"{provider}_api_key"] = entered_key
    if models:
        requested = str(payload.get("model", "")).strip()
        current = str(state.get(f"{provider}_model", "")).strip()
        saved = configured_model(config, provider)
        chosen = next(
            (item for item in (requested, current, saved) if item and item in models),
            "",
        )
        state[f"{provider}_model"] = chosen
        state["models_message"] = (
            f"Loaded {len(models)} text models. Select one below and click Save settings."
        )
    else:
        state["models_error"] = f"No compatible text models were returned for this {label} key."


def handle_settings_action(
    action: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    config: dict[str, Any] | None = None,
) -> bool:
    """Process provider, key, and model-list actions. Returns True if handled."""
    if action not in {"save_settings", "delete_saved_key", "fetch_models"}:
        return False
    provider = _provider(payload, state)
    if provider is None:
        return True
    if action == "save_settings":
        _save(provider, payload, state, config or {})
    elif action == "delete_saved_key":
        _delete_key(provider, state)
    else:
        _fetch_models(provider, payload, state, config or {})
    return True
