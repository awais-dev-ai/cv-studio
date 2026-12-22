"""Thread-safe server-side session store and UI state snapshot serializer."""

from __future__ import annotations

import secrets
import sqlite3
import threading
from collections import OrderedDict
from typing import Any

from cv_builder.llm import factory
from cv_builder.llm.assist import detect_missing_sections
from cv_builder.rendering import list_themes, render_cv_html
from cv_builder.storage import Database
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import ensure_state, set_notice

COOKIE_NAME = "cv_studio_sid"
MAX_SESSIONS = 128


class SessionStore:
    """In-memory LRU session store isolating per-browser state and API keys."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[threading.Lock, dict[str, Any]]] = OrderedDict()

    def get_or_create(
        self, sid: str | None, default_template: str = "ats"
    ) -> tuple[str, threading.Lock, dict[str, Any], bool]:
        """Return (session_id, session_lock, state_dict, is_new)."""
        with self._lock:
            if sid and sid in self._sessions:
                self._sessions.move_to_end(sid)
                entry_lock, state = self._sessions[sid]
                ensure_state(state, default_template)
                return sid, entry_lock, state, False
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            new_sid = secrets.token_urlsafe(32)
            state: dict[str, Any] = {}
            ensure_state(state, default_template)
            entry_lock = threading.Lock()
            self._sessions[new_sid] = (entry_lock, state)
            return new_sid, entry_lock, state, True

    def delete(self, sid: str | None) -> None:
        """Remove a session and its in-memory secrets immediately."""
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)


def _render_preview(state: dict[str, Any]) -> tuple[str, str]:
    """Return rendered CV preview HTML and an inline error message, if any."""
    if not state.get("cv"):
        return "", ""
    try:
        return render_cv_html(state["cv"], str(state.get("template", "ats"))), ""
    except (KeyError, ValueError) as error:
        return "", user_facing_error(error, "pdf")


def _ensure_versions_loaded(state: dict[str, Any], db: Database) -> None:
    if not state.get("user") or state.get("versions_loaded"):
        return
    try:
        state["cv_versions"] = db.list_cv_versions(int(state["user"]["id"]))
        state["versions_loaded"] = True
    except sqlite3.Error as error:
        set_notice(state, user_facing_error(error, "storage"), "error")


def build_state_payload(
    state: dict[str, Any],
    config: dict[str, Any],
    db: Database,
    *,
    clear_transient: bool = True,
    include_preview: bool = True,
) -> dict[str, Any]:
    """Serialize the current session state into the JSON payload consumed by the web UI."""
    if state.get("llm_provider") not in factory.PROVIDERS:
        state["llm_provider"] = factory.auto_select_provider(config)
    _ensure_versions_loaded(state, db)

    provider = state["llm_provider"]
    provider_states = {
        name: factory.describe_provider(
            config,
            name,
            api_key_override=state.get(f"{name}_api_key"),
            model_override=state.get(f"{name}_model"),
        )
        for name in factory.PROVIDERS
    }
    preview_html: str | None
    if include_preview:
        preview_html, preview_error = _render_preview(state)
    else:
        preview_html, preview_error = None, ""
    gap = state.get("gap")
    cv = state.get("cv")

    payload: dict[str, Any] = {
        "user": state.get("user"),
        "auth_error": state.get("auth_error", ""),
        "cv_versions": state.get("cv_versions", []),
        "active_cv_id": state.get("active_cv_id"),
        "provider_status": provider_states[provider],
        "provider_states": provider_states,
        "provider_models": {
            name: (
                state.get(f"{name}_models")
                or factory.curated_models(config, name)
            )
            for name in factory.PROVIDERS
        },
        "models_error": state.get("models_error", ""),
        "models_message": state.get("models_message", ""),
        "settings_error": state.get("settings_error", ""),
        "notice": state.get("notice"),
        "source_text": state.get("source_text", ""),
        "source_rev": state.get("source_rev", 0),
        "target_role": state.get("target_role", ""),
        "cv": cv,
        "cv_rev": state.get("cv_rev", 0),
        "save_rev": state.get("save_rev", 0),
        "version_title": state.get("version_title", ""),
        "warnings": state.get("warnings", []),
        "fallbacks": state.get("fallbacks", []),
        "missing_sections": detect_missing_sections(cv) if cv else [],
        "assist_suggestions": state.get("assist_suggestions"),
        "build_error": state.get("build_error", ""),
        "editor_error": state.get("editor_error", ""),
        "job_error": state.get("job_error", ""),
        "preview_error": preview_error,
        "gap": (
            {"match_score": gap.match_score, "present": gap.present, "missing": gap.missing}
            if gap
            else None
        ),
        "themes": [{"name": theme.name, "label": theme.label} for theme in list_themes()],
        "template": state.get("template", "ats"),
        "preview_html": preview_html,
    }
    if clear_transient:
        for key in (
            "models_error",
            "models_message",
            "settings_error",
            "pdf_b64",
            "docx_b64",
            "export_filename",
        ):
            state[key] = ""
        state["notice"] = None
    return payload
