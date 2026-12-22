"""Export helpers for rendering downloadable PDF and DOCX CVs."""

from __future__ import annotations

import base64
import re
from typing import Any, MutableMapping

from cv_builder.rendering import get_theme, render_cv_docx, render_cv_pdf
from cv_builder.ui.actions import apply_validated_edit
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import set_notice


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


def export_cv_bytes(
    state: MutableMapping[str, Any], payload: dict[str, Any], kind: str
) -> tuple[bytes | None, str, str]:
    """Validate optional CV edits and render PDF or DOCX bytes."""
    if not sync_cv_if_present(payload, state):
        message = state.get("editor_error") or "Fix CV fields before exporting."
        state["editor_error"] = ""
        return None, "", message
    try:
        if kind == "pdf":
            theme = get_theme(str(payload.get("template") or state.get("template", "ats")))
            state["template"] = theme.name
            data = render_cv_pdf(state.get("cv"), theme.name)
        else:
            data = render_cv_docx(state.get("cv"))
        raw_title = payload.get("version_title")
        title_override = str(raw_title).strip()[:120] if isinstance(raw_title, str) else None
        return data, safe_filename(state, kind, title_override=title_override), ""
    except KeyError:
        return None, "", "Choose one of the available CV templates."
    except Exception as error:  # noqa: BLE001 - return clean UI error message
        return None, "", user_facing_error(error, kind)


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
