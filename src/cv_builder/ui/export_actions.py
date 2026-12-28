"""Export helpers for rendering downloadable PDF and DOCX CVs."""

from __future__ import annotations

import base64
import logging
import re
import time
from copy import deepcopy
from typing import Any, MutableMapping

from cv_builder.llm.base import sanitize_log_detail
from cv_builder.rendering import get_theme, render_cv_docx, render_cv_pdf
from cv_builder.ui.actions import apply_validated_edit
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import set_notice

_LOG = logging.getLogger("cv_builder.export")


def safe_filename(
    state: MutableMapping[str, Any], extension: str, title_override: str | None = None
) -> str:
    """Build a sanitized download filename from the version title or candidate name."""
    cv = state.get("cv") or {}
    raw = str(
        (title_override or "").strip()
        or state.get("version_title")
        or cv.get("basics", {}).get("name")
        or "cv"
    ).strip()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower()[:48] or "cv"
    return f"{slug}.{extension}"


def sync_cv_if_present(payload: dict[str, Any], state: MutableMapping[str, Any]) -> bool:
    """Apply an inline CV payload update before reading or exporting state."""
    update = payload.get("cv_update")
    if isinstance(update, dict):
        return apply_validated_edit(update, state)
    return True


def prepare_export(
    state: MutableMapping[str, Any], payload: dict[str, Any], kind: str
) -> tuple[dict[str, Any] | None, str]:
    """Validate and snapshot export inputs under session lock so rendering runs unlocked."""
    if not sync_cv_if_present(payload, state):
        message = state.get("editor_error") or "Fix CV fields before exporting."
        state["editor_error"] = ""
        return None, message
    theme_name = ""
    if kind == "pdf":
        try:
            theme = get_theme(str(payload.get("template") or state.get("template", "ats")))
        except KeyError:
            return None, "Choose one of the available CV templates."
        state["template"] = theme.name
        theme_name = theme.name
    raw_title = payload.get("version_title")
    title_override = str(raw_title).strip()[:120] if isinstance(raw_title, str) else None
    filename = safe_filename(state, kind, title_override=title_override)
    return {
        "cv": deepcopy(state.get("cv")),
        "theme": theme_name,
        "filename": filename,
    }, ""


def execute_export(
    snapshot: dict[str, Any], kind: str
) -> tuple[bytes | None, str, str]:
    """Render PDF or DOCX bytes without holding the session lock and verify non-empty output."""
    started = time.perf_counter()
    filename = str(snapshot.get("filename") or f"cv.{kind}")
    try:
        if kind == "pdf":
            data = render_cv_pdf(snapshot["cv"], snapshot["theme"] or "ats")
        else:
            data = render_cv_docx(snapshot["cv"])
        if not data or (kind == "pdf" and not data.startswith(b"%PDF")):
            raise RuntimeError("Generated export file was empty or invalid.")
    except Exception as error:  # noqa: BLE001 - return clean UI error message
        message = user_facing_error(error, kind)
        _LOG.info(
            "action=export_%s filename=%s bytes=0 duration_ms=%d failed=true err=%s reason=%s",
            kind,
            filename,
            int((time.perf_counter() - started) * 1000),
            type(error).__name__,
            sanitize_log_detail(message),
        )
        return None, "", message
    _LOG.info(
        "action=export_%s filename=%s bytes=%d duration_ms=%d failed=false",
        kind,
        filename,
        len(data),
        int((time.perf_counter() - started) * 1000),
    )
    return data, filename, ""


def export_cv_bytes(
    state: MutableMapping[str, Any], payload: dict[str, Any], kind: str
) -> tuple[bytes | None, str, str]:
    """Validate optional CV edits and render PDF or DOCX bytes."""
    snapshot, error_msg = prepare_export(state, payload, kind)
    if error_msg or snapshot is None:
        return None, "", error_msg or "Fix CV fields before exporting."
    return execute_export(snapshot, kind)


def export_cv_action(
    state: MutableMapping[str, Any], payload: dict[str, Any], kind: str
) -> None:
    """Encode exported PDF/DOCX bytes into session state for action-based downloads."""
    data, filename, error_msg = export_cv_bytes(state, payload, kind)
    if error_msg or data is None:
        set_notice(state, error_msg or "Export failed.", "error")
        return
    state[f"{kind}_b64"] = base64.b64encode(data).decode("ascii")
    state["export_filename"] = filename
