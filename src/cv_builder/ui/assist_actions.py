"""Action handlers for AI assistance, template choice, and PDF/DOCX export."""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from typing import Any, MutableMapping

from cv_builder.llm import factory
from cv_builder.llm.assist import suggest_improvements
from cv_builder.llm.base import ProviderConfigError, sanitize_log_detail
from cv_builder.ml.job_fit import suggest_role_skills
from cv_builder.rendering import get_theme
from cv_builder.text import flatten_text
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.export_actions import export_cv_action, sync_cv_if_present
from cv_builder.ui.state import set_notice

_EDITABLE_SUGGESTIONS = {"bullet_improvements", "clarity_notes"}
_MAX_SUGGESTION_LEN = 2000
_LOG = logging.getLogger("cv_builder.assist")


def _owned_skills(cv: dict[str, Any]) -> set[str]:
    """Collect normalized skill names from both group names and keyword lists."""
    owned: set[str] = set()
    for item in cv.get("skills") or []:
        if isinstance(item, str) and item.strip():
            owned.add(item.strip())
        elif isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            if name:
                owned.add(name)
            for kw in item.get("keywords") or []:
                text = str(kw).strip()
                if text:
                    owned.add(text)
    return owned


def _recommend_skills(
    state: MutableMapping[str, Any], payload: dict[str, Any], config: dict[str, Any]
) -> None:
    if not sync_cv_if_present(payload, state):
        return
    role = str(payload.get("target_role", state.get("target_role", ""))).strip()
    state["target_role"] = role
    cv = state.get("cv")
    if not isinstance(cv, dict):
        state["editor_error"] = "Create or improve a CV before requesting skill suggestions."
        return
    if not role:
        state["editor_error"] = "Enter a target role above (e.g. Data Engineer) to get skill suggestions."
        return
    try:
        ranked, source = suggest_role_skills(
            role,
            _owned_skills(cv),
            config=config,
            llm_provider=_optional_provider(state, config),
        )
    except Exception as error:
        state["editor_error"] = user_facing_error(error, "gap")
        return
    state["assist_suggestions"] = {
        **(state.get("assist_suggestions") or {}),
        "recommended_skills": ranked,
    }
    state["editor_error"] = ""
    if not ranked:
        set_notice(state, "Your CV already covers the top skills for this role.")
    elif source == "ai":
        set_notice(state, f"Suggested {len(ranked)} niche-role skills using AI.")


def _has_reviewable_text(cv: dict[str, Any]) -> bool:
    """Return True when the CV has content in Summary, Experience, or Projects."""
    basics = cv.get("basics") or {}
    return any(
        flatten_text(value).strip()
        for value in (basics.get("summary", ""), cv.get("work"), cv.get("projects"))
    )


def _assist_provider(
    config: dict[str, Any], name: str, api_key: str, model: str
) -> Any:
    llm_cfg = config.get("llm", {})
    return factory.build_provider(
        config,
        name,
        api_key_override=api_key,
        model_override=model,
        timeout_sec=int(llm_cfg.get("assist_timeout_sec", 30)),
        max_output_tokens=int(llm_cfg.get("assist_max_output_tokens", 1536)),
        retries=int(llm_cfg.get("assist_retries", 1)),
    )


def _apply_review_result(
    state: MutableMapping[str, Any], result: dict[str, Any] | None, error_msg: str
) -> None:
    if error_msg:
        state["editor_error"] = error_msg
        return
    if result is None:
        return
    previous_skills = (state.get("assist_suggestions") or {}).get("recommended_skills")
    merged = {
        "bullet_improvements": result.get("bullet_improvements", []),
        "clarity_notes": result.get("clarity_notes", []),
        "warnings": result.get("warnings", []),
    }
    if previous_skills:
        merged["recommended_skills"] = previous_skills
    state["assist_suggestions"] = merged
    state["editor_error"] = ""


def _optional_provider(state: MutableMapping[str, Any], config: dict[str, Any]) -> Any:
    """Build the configured LLM provider if ready, or return None for offline local mode."""
    name = str(state.get("llm_provider") or "")
    if not name:
        return None
    try:
        return factory.build_provider(
            config,
            name,
            api_key_override=state.get(f"{name}_api_key"),
            model_override=state.get(f"{name}_model"),
        )
    except ProviderConfigError:
        return None


def prepare_review_wording(
    state: MutableMapping[str, Any], payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate and snapshot inputs under session lock so LLM work runs unlocked."""
    if not sync_cv_if_present(payload, state):
        return None
    state["editor_error"] = ""
    cv = state.get("cv")
    if not isinstance(cv, dict):
        state["editor_error"] = "Create or improve a CV first before reviewing wording."
        return None
    if not _has_reviewable_text(cv):
        state["editor_error"] = (
            "Add a Summary, Experience, or Projects entry before reviewing wording."
        )
        return None
    name = str(state["llm_provider"])
    return {
        "cv": deepcopy(cv),
        "cv_rev": int(state.get("cv_rev", 0)),
        "role": str(payload.get("target_role", state.get("target_role", ""))),
        "provider": name,
        "api_key": str(state.get(f"{name}_api_key", "")),
        "model": str(state.get(f"{name}_model", "")),
    }


def execute_review_wording(
    snapshot: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any] | None, str]:
    """Run the wording review LLM call without holding the session lock."""
    started = time.perf_counter()
    try:
        provider = _assist_provider(
            config, snapshot["provider"], snapshot["api_key"], snapshot["model"]
        )
        result = suggest_improvements(snapshot["cv"], snapshot["role"], provider)
    except Exception as error:  # noqa: BLE001 - return clean UI message
        message = user_facing_error(error, "build")
        _LOG.info(
            "action=improve_clarity provider=%s duration_ms=%d failed=true err=%s reason=%s",
            snapshot["provider"],
            int((time.perf_counter() - started) * 1000),
            type(error).__name__,
            sanitize_log_detail(message),
        )
        return None, message
    _LOG.info(
        "action=improve_clarity provider=%s model=%s duration_ms=%d failed=false",
        snapshot["provider"],
        snapshot["model"] or "default",
        int((time.perf_counter() - started) * 1000),
    )
    return result, ""


def apply_review_wording(
    state: MutableMapping[str, Any],
    snapshot: dict[str, Any],
    result: dict[str, Any] | None,
    error_msg: str,
) -> None:
    """Commit wording review output if the user is still viewing the same CV revision."""
    if not state.get("user") or int(state.get("cv_rev", 0)) != snapshot["cv_rev"]:
        return
    _apply_review_result(state, result, error_msg)


def _review_wording(
    state: MutableMapping[str, Any], payload: dict[str, Any], config: dict[str, Any]
) -> None:
    snapshot = prepare_review_wording(state, payload)
    if snapshot is None:
        return
    result, error_msg = execute_review_wording(snapshot, config)
    _apply_review_result(state, result, error_msg)


def _edit_suggestion(state: MutableMapping[str, Any], payload: dict[str, Any]) -> None:
    field = str(payload.get("field", ""))
    suggestions = state.get("assist_suggestions")
    items = suggestions.get(field) if isinstance(suggestions, dict) else None
    try:
        index = int(payload.get("index", -1))
    except (TypeError, ValueError):
        index = -1
    value = str(payload.get("value", "")).strip()
    if field not in _EDITABLE_SUGGESTIONS or not isinstance(items, list) or not 0 <= index < len(items):
        state["editor_error"] = "That suggestion is no longer available."
    elif len(value) > _MAX_SUGGESTION_LEN:
        state["editor_error"] = f"Suggestion text must be {_MAX_SUGGESTION_LEN:,} characters or fewer."
    else:
        items[index] = value
        state["editor_error"] = ""


def handle_assist_and_export(
    action: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    config: dict[str, Any],
) -> bool:
    """Process skill suggestions, wording review, template choice, and exports."""
    if action == "suggest_role_skills":
        _recommend_skills(state, payload, config)
    elif action == "improve_clarity":
        _review_wording(state, payload, config)
    elif action == "update_assist_suggestion":
        _edit_suggestion(state, payload)
    elif action == "dismiss_assist":
        state["assist_suggestions"] = None
        state["editor_error"] = ""
    elif action == "select_template":
        try:
            state["template"] = get_theme(str(payload.get("template", ""))).name
        except KeyError:
            set_notice(state, "Choose one of the available CV templates.", "error")
    elif action in {"export_pdf", "export_docx"}:
        export_cv_action(state, payload, action.removeprefix("export_"))
    else:
        return False
    return True
