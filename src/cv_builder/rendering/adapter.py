"""Adapt JSON Resume documents to the view model consumed by themes."""

from __future__ import annotations

import re
from typing import Any

from cv_builder.text import sanitize_text

_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def _text(value: Any) -> str:
    return sanitize_text(value)


def format_date(value: Any) -> str:
    """Format an ISO-like date as a short human-readable month and year."""
    text = _text(value)
    if not text:
        return ""
    if text.lower() in {"present", "current", "now"}:
        return "Present"
    match = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-\d{1,2})?", text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if 1 <= month <= 12:
            return f"{_MONTHS[month - 1]} {year}"
    return text


def format_range(start: Any, end: Any) -> str:
    """Format a date range, omitting empty endpoints."""
    left, right = format_date(start), format_date(end)
    if left and right:
        return f"{left} — {right}"
    return left or right


def initials(name: str) -> str:
    """Return up to two uppercase initials for the avatar placeholder."""
    parts = [part for part in re.split(r"\s+", _text(name)) if part]
    if not parts:
        return ""
    letters = [parts[0][0]]
    if len(parts) > 1:
        letters.append(parts[-1][0])
    return "".join(letters).upper()


def _contact_items(basics: dict[str, Any]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    email = _text(basics.get("email"))
    if email:
        items.append({"text": email, "href": f"mailto:{email}"})
    phone = _text(basics.get("phone"))
    if phone:
        digits = re.sub(r"[^\d+]", "", phone)
        items.append({"text": phone, "href": f"tel:{digits}"})
    location = _text(basics.get("location"))
    if location:
        items.append({"text": location, "href": ""})
    url = _text(basics.get("url"))
    if url:
        href = url if re.match(r"https?://", url, re.IGNORECASE) else f"https://{url}"
        items.append({"text": url, "href": href})
    return items


def _entry(
    position: str,
    org: str,
    location: str = "",
    dates: str = "",
    bullets: list[str] | None = None,
    description: str = "",
) -> dict[str, Any]:
    return {
        "position": position,
        "org": org,
        "location": location,
        "dates": dates,
        "bullets": bullets or [],
        "description": description,
    }


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [text for text in (_text(item) for item in value) if text]


def _experience(cv: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for item in cv.get("work") or []:
        entries.append(
            _entry(
                position=_text(item.get("position")),
                org=_text(item.get("name")),
                location=_text(item.get("location")),
                dates=format_range(item.get("startDate"), item.get("endDate")),
                bullets=_string_list(item.get("highlights")),
            )
        )
    return entries


def _education(cv: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for item in cv.get("education") or []:
        study = _text(item.get("studyType"))
        area = _text(item.get("area"))
        position = ", ".join(part for part in (study, area) if part)
        entries.append(
            _entry(
                position=position,
                org=_text(item.get("institution")),
                dates=format_range(item.get("startDate"), item.get("endDate")),
            )
        )
    return entries


def _projects(cv: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for item in cv.get("projects") or []:
        entries.append(
            _entry(
                position=_text(item.get("name")),
                org="",
                bullets=_string_list(item.get("highlights")),
                description=_text(item.get("description")),
            )
        )
    return entries


def _certifications(cv: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _entry(
            position=_text(item.get("name")),
            org=_text(item.get("issuer")),
            dates=_text(item.get("date")),
        )
        for item in cv.get("certifications") or []
    ]


def _skills(cv: dict[str, Any]) -> list[str]:
    skills: list[str] = []
    for group in cv.get("skills") or []:
        if isinstance(group, str):
            if group.strip() and group.strip() not in skills:
                skills.append(group.strip())
            continue
        keywords = _string_list(group.get("keywords"))
        values = keywords or [_text(group.get("name"))]
        for value in values:
            if value and value not in skills:
                skills.append(value)
    return skills


def _languages(cv: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "name": _text(item.get("language")),
            "level": _text(item.get("fluency")),
        }
        for item in cv.get("languages") or []
        if _text(item.get("language"))
    ]


def _extras(cv: dict[str, Any]) -> list[dict[str, Any]]:
    extras = [
        {
            "title": _text(item.get("name")),
            "lines": _string_list(item.get("items")),
        }
        for item in cv.get("customSections") or []
        if _text(item.get("name")) or item.get("items")
    ]
    achievements = _string_list(cv.get("achievements"))
    if achievements:
        extras.insert(0, {"title": "Achievements", "lines": achievements})
    return extras


def build_view(cv: dict[str, Any]) -> dict[str, Any]:
    """Build the render-ready view model for one JSON Resume document."""
    basics = cv.get("basics") or {}
    name = _text(basics.get("name"))
    return {
        "name": name,
        "label": _text(basics.get("label")),
        "initials": initials(name),
        "contact": _contact_items(basics),
        "summary": _text(basics.get("summary")),
        "experience": _experience(cv),
        "education": _education(cv),
        "projects": _projects(cv),
        "certifications": _certifications(cv),
        "skills": _skills(cv),
        "languages": _languages(cv),
        "extras": _extras(cv),
    }
