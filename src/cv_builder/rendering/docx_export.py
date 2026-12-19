"""DOCX resume export with validation and control-character sanitization."""

from __future__ import annotations

import io
import re
from typing import Any

from docx import Document
from docx.shared import Pt

from cv_builder.rendering.adapter import build_view
from cv_builder.text import sanitize_text

_SECTION_LABELS: dict[str, str] = {
    "work": "Experience",
    "education": "Education",
    "skills": "Skills",
    "projects": "Projects",
    "certifications": "Certifications",
    "languages": "Languages",
    "customSections": "Additional Sections",
    "achievements": "Achievements",
}


_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def validate_cv_basics(cv: dict[str, Any], *, action_label: str = "exporting") -> None:
    """Validate required contact fields (name and optional email format)."""
    basics = cv.get("basics") or {}
    if not sanitize_text(basics.get("name")):
        raise ValueError(f"Add your full name in Basics before {action_label} your CV.")
    email = sanitize_text(basics.get("email"))
    if email and not _EMAIL_RE.fullmatch(email):
        raise ValueError(f"Enter a valid email address in Basics before {action_label}.")


def validate_cv_structure(cv: Any) -> None:
    """Validate the CV containers consumed by HTML and document renderers."""
    if not isinstance(cv, dict):
        raise ValueError("Build or load a CV first before exporting.")
    basics = cv.get("basics", {})
    if basics is None:
        basics = {}
    if not isinstance(basics, dict):
        raise ValueError("The Basics section has an invalid format. Please check your entries.")
    for section, label in _SECTION_LABELS.items():
        entries = cv.get(section, [])
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"The {label} section has an unexpected format. Please check your entries.")
        if section == "achievements":
            if any(not isinstance(entry, str) for entry in entries):
                raise ValueError(f"Each entry in {label} must be text before exporting.")
            continue
        for entry in entries:
            if section == "skills" and isinstance(entry, str):
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"Each entry in {label} must be valid before exporting.")
            nested_lists = {
                "work": ("highlights",),
                "projects": ("highlights", "keywords"),
                "skills": ("keywords",),
                "customSections": ("items",),
            }.get(section, ())
            for key in nested_lists:
                values = entry.get(key) or []
                if not isinstance(values, list):
                    raise ValueError(f"The {label} section has an unexpected format. Please check your entries.")


def validate_cv_for_export(cv: dict[str, Any] | None) -> None:
    """Validate minimum required fields before generating PDF or DOCX."""
    if not isinstance(cv, dict):
        raise ValueError("Build or load a CV first before exporting.")
    validate_cv_structure(cv)
    validate_cv_basics(cv, action_label="exporting")
    for section, label in _SECTION_LABELS.items():
        value = cv.get(section, [])
        if not isinstance(value, list):
            raise ValueError(f"The {label} section has an unexpected format. Please check your entries.")


def _add_heading(doc: Document, title: str) -> None:
    heading = doc.add_heading(title, level=2)
    for run in heading.runs:
        run.font.size = Pt(12)


def _add_entries(doc: Document, entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        title = " — ".join(part for part in (entry["position"], entry["org"]) if part)
        meta = ", ".join(part for part in (entry["location"], entry["dates"]) if part)
        line = f"{title} ({meta})" if title and meta else title or meta
        if line:
            doc.add_paragraph().add_run(line).bold = True
        if entry["description"]:
            doc.add_paragraph(entry["description"])
        for bullet in entry["bullets"]:
            doc.add_paragraph(bullet, style="List Bullet")


def render_cv_docx(cv: dict[str, Any]) -> bytes:
    """Render a JSON Resume document into DOCX bytes using the shared view model."""
    validate_cv_for_export(cv)
    view = build_view(cv)
    doc = Document()
    for run in doc.add_heading(view["name"], level=1).runs:
        run.font.size = Pt(18)
    subtitle = [view["label"], *(item["text"] for item in view["contact"])]
    if any(subtitle):
        doc.add_paragraph(" | ".join(part for part in subtitle if part))

    if view["summary"]:
        _add_heading(doc, "Professional Summary")
        doc.add_paragraph(view["summary"])
    if view["skills"]:
        _add_heading(doc, "Technical Skills")
        doc.add_paragraph(", ".join(view["skills"]))
    for title, entries in (
        ("Experience & Internships", view["experience"]),
        ("Education", view["education"]),
        ("Projects", view["projects"]),
        ("Certifications", view["certifications"]),
    ):
        if entries:
            _add_heading(doc, title)
            _add_entries(doc, entries)
    if view["languages"]:
        _add_heading(doc, "Languages")
        doc.add_paragraph(
            ", ".join(f"{item['name']} ({item['level']})" if item["level"] else item["name"] for item in view["languages"])
        )
    for extra in view["extras"]:
        _add_heading(doc, extra["title"] or "Additional")
        for line in extra["lines"]:
            doc.add_paragraph(line, style="List Bullet")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()