"""Session state defaults and transitions for the FastAPI web app."""

from __future__ import annotations

from typing import Any, MutableMapping

from cv_builder.text import flatten_text


def ensure_state(
    state: MutableMapping[str, Any], default_template: str = "ats"
) -> None:
    """Initialize every session key the app expects exactly once."""
    defaults: dict[str, Any] = {
        "source_text": "",
        "source_rev": 0,
        "target_role": "",
        "cv": None,
        "cv_rev": 0,
        "save_rev": 0,
        "version_title": "",
        "warnings": [],
        "fallbacks": [],
        "build_error": "",
        "editor_error": "",
        "template": default_template,
        "gap": None,
        "job_error": "",
        "llm_provider": "",
        "user": None,
        "auth_error": "",
        "active_cv_id": None,
        "cv_versions": [],
        "versions_loaded": False,
        "assist_suggestions": None,
        "gemini_api_key": "",
        "openrouter_api_key": "",
        "gemini_model": "",
        "openrouter_model": "",
        "gemini_models": [],
        "openrouter_models": [],
        "models_error": "",
        "models_message": "",
        "settings_error": "",
        "notice": None,
        "pdf_b64": "",
        "docx_b64": "",
        "export_filename": "",
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value.copy() if isinstance(value, (list, dict)) else value


def set_notice(state: MutableMapping[str, Any], text: str, level: str = "info") -> None:
    """Queue one transient message; the shell displays it once."""
    seq = int(state.get("_notice_seq", 0)) + 1
    state["_notice_seq"] = seq
    state["notice"] = {"level": level, "text": text, "id": seq}


def set_source_text(state: MutableMapping[str, Any], text: str) -> None:
    """Replace the source CV text and trigger a textarea resync in the shell."""
    state["source_text"] = text
    state["source_rev"] = int(state.get("source_rev", 0)) + 1


def load_cv(
    state: MutableMapping[str, Any], cv: dict[str, Any] | None, *, title: str = ""
) -> None:
    """Replace the working CV and drop results that belonged to the previous one."""
    state["cv"] = cv
    state["cv_rev"] = int(state.get("cv_rev", 0)) + 1
    state["version_title"] = title
    state["warnings"] = []
    state["fallbacks"] = []
    state["build_error"] = ""
    state["editor_error"] = ""
    state["gap"] = None
    state["assist_suggestions"] = None


def reset_generated(state: MutableMapping[str, Any]) -> None:
    """Clear generated output while keeping provider settings."""
    load_cv(state, None)


def clear_user_session(
    state: MutableMapping[str, Any], default_template: str = "ats"
) -> None:
    """Reset all user-scoped state, session keys, models, and transient errors on logout."""
    state.update(
        user=None,
        auth_error="",
        active_cv_id=None,
        cv_versions=[],
        versions_loaded=False,
        target_role="",
        template=default_template,
        save_rev=0,
        job_error="",
        editor_error="",
        build_error="",
        pdf_b64="",
        docx_b64="",
        export_filename="",
        llm_provider="",
        gemini_api_key="",
        openrouter_api_key="",
        gemini_model="",
        openrouter_model="",
        gemini_models=[],
        openrouter_models=[],
        models_error="",
        models_message="",
        settings_error="",
        notice=None,
    )
    set_source_text(state, "")
    reset_generated(state)


def apply_build_result(state: MutableMapping[str, Any], result: Any) -> None:
    """Store a successful build result."""
    load_cv(state, result.cv, title=state.get("version_title", ""))
    state["warnings"] = list(result.warnings)
    state["fallbacks"] = list(result.fallbacks)


def cv_to_text(cv: dict[str, Any]) -> str:
    """Flatten a JSON Resume document into text for skill extraction."""
    return flatten_text(cv)
