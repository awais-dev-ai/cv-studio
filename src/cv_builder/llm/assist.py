"""Role-based CV assistance: missing sections, skill recommendations, and clarity."""

from __future__ import annotations

import json
from typing import Any

from cv_builder.llm.base import LLMProvider
from cv_builder.llm.validate import numbers_in
from cv_builder.text import flatten_text

_ASSIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bullet_improvements": {
            "type": "array",
            "items": {"type": "string"},
        },
        "clarity_notes": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["bullet_improvements", "clarity_notes"],
}

_RECOMMENDED_SECTIONS: tuple[tuple[str, str], ...] = (
    ("summary", "Summary"),
    ("education", "Education"),
    ("skills", "Skills"),
    ("work", "Experience"),
    ("projects", "Projects"),
)


def detect_missing_sections(cv: dict[str, Any] | None) -> list[str]:
    """Return names of core recommended CV sections that have no content."""
    if not isinstance(cv, dict):
        return [label for _, label in _RECOMMENDED_SECTIONS]
    basics = cv.get("basics") or {}
    missing: list[str] = []
    for key, label in _RECOMMENDED_SECTIONS:
        value = basics.get("summary", "") if key == "summary" else cv.get(key)
        if not flatten_text(value).strip():
            missing.append(label)
    return missing


def suggest_improvements(
    cv: dict[str, Any],
    target_role: str,
    provider: LLMProvider,
) -> dict[str, Any]:
    """Generate editable bullet and grammar/clarity suggestions grounded in the CV."""
    system = (
        "You are a concise university career advisor. Review the provided CV JSON and target role. "
        "Return up to 4 action-oriented bullet point rewrites and up to 4 grammar/clarity fixes. "
        "Do not suggest skills. "
        "CRITICAL: Never invent companies, degrees, dates, metrics, or qualifications not in the CV."
    )
    user = (
        f"Target role: {target_role or 'General'}\n"
        f"CV JSON:\n{json.dumps(cv, ensure_ascii=False)}"
    )
    result = provider.complete_json(system, user, _ASSIST_SCHEMA)
    payload = result.payload or {}
    if not isinstance(payload, dict):
        raise ValueError("The AI returned unexpected suggestions. Please try again.")
    for key in ("bullet_improvements", "clarity_notes"):
        if not isinstance(payload.get(key), list) or any(
            not isinstance(item, str) for item in payload[key]
        ):
            raise ValueError("The AI returned unexpected suggestions. Please try again.")
    bullets = [item.strip() for item in payload["bullet_improvements"] if item.strip()]
    source_numbers = numbers_in(flatten_text(cv))
    safe_bullets = [
        bullet for bullet in bullets if numbers_in(bullet).issubset(source_numbers)
    ]
    warnings = (
        ["A bullet suggestion with an unverified number was omitted."]
        if len(safe_bullets) != len(bullets)
        else []
    )
    return {
        "bullet_improvements": safe_bullets[:4],
        "clarity_notes": [item.strip() for item in payload["clarity_notes"] if item.strip()][:4],
        "warnings": warnings,
    }
