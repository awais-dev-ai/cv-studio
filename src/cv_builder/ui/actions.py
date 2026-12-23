"""Action handlers for authentication, saved CV versions, and CV edits."""

from __future__ import annotations

import sqlite3
from copy import deepcopy
from typing import Any, MutableMapping

from cv_builder.llm.schema import empty_cv
from cv_builder.rendering.docx_export import validate_cv_basics, validate_cv_structure
from cv_builder.rendering.registry import THEMES
from cv_builder.storage import Database, login_user, signup_user
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import (
    clear_user_session,
    load_cv,
    reset_generated,
    set_notice,
    set_source_text,
)

_MAX_TITLE_LEN = 120
_MAX_ROLE_LEN = 160


def _parse_id(payload: dict[str, Any]) -> int | None:
    try:
        return int(payload.get("version_id", 0))
    except (TypeError, ValueError):
        return None


def _sign_in(state: MutableMapping[str, Any], db: Database, result: Any) -> None:
    state["auth_error"] = result.error
    if result.ok:
        state["user"] = result.user
        state["cv_versions"] = db.list_cv_versions(result.user["id"])
        state["versions_loaded"] = True


def handle_auth_action(
    action: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    db: Database,
    default_template: str = "ats",
) -> bool:
    """Process signup, login, or logout actions. Returns True if handled."""
    try:
        if action == "signup":
            _sign_in(
                state,
                db,
                signup_user(
                    db,
                    str(payload.get("email", "")),
                    str(payload.get("name", "")),
                    str(payload.get("password", "")),
                ),
            )
        elif action == "login":
            _sign_in(
                state,
                db,
                login_user(db, str(payload.get("email", "")), str(payload.get("password", ""))),
            )
        elif action == "logout":
            clear_user_session(state, default_template=default_template)
        else:
            return False
    except sqlite3.Error as error:
        state["auth_error"] = user_facing_error(error, "storage")
    return True


def _save_version(
    payload: dict[str, Any], state: MutableMapping[str, Any], db: Database, uid: int
) -> None:
    cv = state.get("cv")
    if not isinstance(cv, dict):
        set_notice(state, "Create or improve a CV before saving a version.", "error")
        return
    title = (
        str(payload.get("title", "")).strip()
        or str(state.get("version_title", "")).strip()
        or str(cv.get("basics", {}).get("label") or "My CV")
    )
    target_role = str(payload.get("target_role", state.get("target_role", ""))).strip()
    if len(title) > _MAX_TITLE_LEN:
        set_notice(state, f"Version titles must be {_MAX_TITLE_LEN} characters or fewer.", "error")
        return
    if len(target_role) > _MAX_ROLE_LEN:
        set_notice(state, f"Target roles must be {_MAX_ROLE_LEN} characters or fewer.", "error")
        return
    try:
        validate_cv_basics(cv, action_label="saving")
    except ValueError as error:
        state["editor_error"] = str(error)
        set_notice(state, str(error), "error")
        return
    try:
        state["active_cv_id"] = db.save_cv_version(
            user_id=uid,
            title=title,
            cv=cv,
            target_role=target_role,
            template=str(state.get("template", "ats")),
            source_text=str(state.get("source_text", "")),
            version_id=state.get("active_cv_id"),
        )
        state["cv_versions"] = db.list_cv_versions(uid)
        state["versions_loaded"] = True
    except sqlite3.Error as error:
        set_notice(state, user_facing_error(error, "storage"), "error")
        return
    state["version_title"] = title
    state["save_rev"] = int(state.get("save_rev", 0)) + 1
    set_notice(state, "CV version saved.")


def _open_version(
    payload: dict[str, Any], state: MutableMapping[str, Any], db: Database, uid: int
) -> None:
    vid = _parse_id(payload)
    try:
        record = db.get_cv_version(uid, vid) if vid else None
    except sqlite3.Error as error:
        set_notice(state, user_facing_error(error, "storage"), "error")
        return
    if not record:
        set_notice(state, "That CV version could not be found.", "error")
        return
    load_cv(state, record["cv"], title=record["title"])
    state["active_cv_id"] = record["id"]
    state["target_role"] = record["target_role"]
    stored_template = str(record.get("template") or "ats")
    state["template"] = stored_template if stored_template in THEMES else "ats"
    set_source_text(state, record["source_text"])
    set_notice(state, "CV version loaded.")


def _duplicate_version(
    payload: dict[str, Any], state: MutableMapping[str, Any], db: Database, uid: int
) -> None:
    vid = _parse_id(payload)
    try:
        record = db.get_cv_version(uid, vid) if vid else None
        if not record:
            set_notice(state, "That CV version could not be found.", "error")
            return
        base_title = str(record.get("title") or "My CV").strip()
        copy_title = f"{base_title[: _MAX_TITLE_LEN - 7]} (Copy)"
        db.save_cv_version(
            user_id=uid,
            title=copy_title,
            cv=record["cv"],
            target_role=str(record.get("target_role", "")),
            template=str(record.get("template", "ats")),
            source_text=str(record.get("source_text", "")),
            version_id=None,
        )
        state["cv_versions"] = db.list_cv_versions(uid)
        state["versions_loaded"] = True
    except sqlite3.Error as error:
        set_notice(state, user_facing_error(error, "storage"), "error")
        return
    set_notice(state, f'Duplicated "{base_title}".')


def _delete_version(
    payload: dict[str, Any], state: MutableMapping[str, Any], db: Database, uid: int
) -> None:
    vid = _parse_id(payload)
    try:
        deleted = bool(vid and db.delete_cv_version(uid, vid))
        state["cv_versions"] = db.list_cv_versions(uid)
        state["versions_loaded"] = True
    except sqlite3.Error as error:
        set_notice(state, user_facing_error(error, "storage"), "error")
        return
    if not deleted:
        set_notice(state, "That CV version no longer exists.", "error")
        return
    if state.get("active_cv_id") == vid:
        state["active_cv_id"] = None
    set_notice(state, "CV version deleted.")


def handle_version_action(
    action: str, payload: dict[str, Any], state: MutableMapping[str, Any], db: Database
) -> bool:
    """Process dashboard CV version actions. Returns True if handled."""
    user = state.get("user")
    if not user:
        return False
    uid = int(user["id"])
    if action == "new_blank_cv":
        cv = empty_cv()
        cv["basics"]["name"] = user.get("name", "")
        cv["basics"]["email"] = user.get("email", "")
        load_cv(state, cv)
        state["active_cv_id"] = None
        state["target_role"] = ""
        set_source_text(state, "")
    elif action == "save_cv_version":
        if isinstance(payload.get("cv_update"), dict):
            if not apply_validated_edit(payload["cv_update"], state):
                set_notice(state, state.get("editor_error") or "Fix CV validation errors before saving.", "error")
                return True
        _save_version(payload, state, db, uid)
    elif action == "load_cv_version":
        _open_version(payload, state, db, uid)
    elif action == "duplicate_cv_version":
        _duplicate_version(payload, state, db, uid)
    elif action == "delete_cv_version":
        _delete_version(payload, state, db, uid)
    elif action == "close_cv":
        reset_generated(state)
        state["active_cv_id"] = None
        state["target_role"] = ""
        set_source_text(state, "")
        set_notice(state, "Closed current CV.")
    else:
        return False
    return True


def _merge_skills(existing: list[Any], incoming: list[Any]) -> list[dict[str, Any]]:
    """Preserve existing skill categories when merging a flat comma-separated list."""
    ordered: list[str] = []
    seen_in: set[str] = set()
    for raw in incoming:
        text = str(raw).strip()
        key = text.casefold()
        if text and key not in seen_in:
            seen_in.add(key)
            ordered.append(text)

    merged: list[dict[str, Any]] = []
    covered: set[str] = set()
    for item in existing:
        if isinstance(item, str):
            name = item.strip()
            key = name.casefold()
            if name and key in seen_in and key not in covered:
                merged.append({"name": name, "keywords": []})
                covered.add(key)
            continue
        if not isinstance(item, dict):
            continue
        group_name = str(item.get("name", "")).strip()
        raw_keywords = [str(kw).strip() for kw in (item.get("keywords") or []) if str(kw).strip()]
        if raw_keywords:
            if group_name and group_name.casefold() in seen_in:
                merged.append({"name": group_name, "keywords": raw_keywords})
                covered.add(group_name.casefold())
                covered.update(kw.casefold() for kw in raw_keywords)
                continue
            kept: list[str] = []
            for kw in raw_keywords:
                kw_key = kw.casefold()
                if kw_key in seen_in and kw_key not in covered:
                    kept.append(kw)
                    covered.add(kw_key)
            if kept:
                merged.append({"name": group_name, "keywords": kept})
        elif group_name and group_name.casefold() in seen_in and group_name.casefold() not in covered:
            merged.append({"name": group_name, "keywords": []})
            covered.add(group_name.casefold())

    for skill in ordered:
        if skill.casefold() not in covered:
            merged.append({"name": skill, "keywords": []})
    return merged


def apply_full_cv_update(cv: dict[str, Any], payload: dict[str, Any]) -> None:
    """Apply full section-wise edits from the UI onto the CV dictionary."""
    basics = cv.setdefault("basics", {})
    for field in ("name", "label", "email", "phone", "url", "location", "summary"):
        if field in payload:
            basics[field] = str(payload[field])
    if isinstance(payload.get("skills"), list):
        cv["skills"] = _merge_skills(list(cv.get("skills") or []), payload["skills"])
    for section in ("work", "education", "projects", "certifications", "achievements"):
        if isinstance(payload.get(section), list):
            cv[section] = payload[section]


def apply_validated_edit(payload: dict[str, Any], state: MutableMapping[str, Any]) -> bool:
    """Validate and apply an editor update onto state['cv']. Returns True on success."""
    if not isinstance(state.get("cv"), dict):
        return False
    candidate = deepcopy(state["cv"])
    try:
        apply_full_cv_update(candidate, payload)
        validate_cv_structure(candidate)
    except ValueError as error:
        state["editor_error"] = str(error)
        return False
    state["cv"] = candidate
    state["editor_error"] = ""
    return True


def handle_cv_edit(
    action: str, payload: dict[str, Any], state: MutableMapping[str, Any]
) -> bool:
    """Apply a validated structured-editor update. Returns True if handled."""
    if action != "update_cv" or not isinstance(state.get("cv"), dict):
        return False
    apply_validated_edit(payload, state)
    return True
