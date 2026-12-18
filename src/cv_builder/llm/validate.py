"""Deterministic validation of rewritten CV JSON against its source."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from cv_builder.constants import (
    ALIAS_TO_CANONICAL,
    EMAIL_PATTERN,
    MAX_SUMMARY_WORDS,
    MIN_SUMMARY_WORDS,
    PHONE_PATTERN,
    SECTION_HEADER_PATTERN,
)
from cv_builder.text import flatten_text

_NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")

_STANDARD_SECTION_KEYS = {
    "work": "EXPERIENCE",
    "education": "EDUCATION",
    "skills": "SKILLS",
    "projects": "PROJECTS",
    "certifications": "CERTIFICATIONS",
    "languages": "LANGUAGES",
}


@dataclass
class ValidationReport:
    """Outcome of validating one rewritten CV."""

    errors: list[str] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    invented_numbers: list[str] = field(default_factory=list)
    missing_contact: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    summary_words: int = 0

    @property
    def ok(self) -> bool:
        """Return True when the payload matches the schema."""
        return not self.errors

    @property
    def needs_repair(self) -> bool:
        """Return True when a repair call could improve the payload."""
        return bool(self.errors or self.missing_numbers or self.missing_sections)

    def issues(self) -> list[str]:
        """Return human-readable repair instructions."""
        issues = list(self.errors)
        if self.missing_numbers:
            issues.append(
                "Missing numbers from the source CV: "
                + ", ".join(self.missing_numbers)
            )
        if self.missing_sections:
            issues.append(
                "Missing sections from the source CV: "
                + ", ".join(self.missing_sections)
            )
        return issues


def schema_errors(
    value: Any, schema: dict[str, Any], path: str = "$"
) -> list[str]:
    """Validate a JSON value against the subset of JSON Schema used by this project."""
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return [f"{path} must be an object."]
        errors: list[str] = []
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key} is required.")
        for key, child_schema in schema.get("properties", {}).items():
            if key in value:
                errors.extend(schema_errors(value[key], child_schema, f"{path}.{key}"))
        return errors
    if expected == "array":
        if not isinstance(value, list):
            return [f"{path} must be an array."]
        errors = []
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            errors.extend(schema_errors(item, item_schema, f"{path}[{index}]"))
        return errors
    if expected == "string":
        return [] if isinstance(value, str) else [f"{path} must be a string."]
    if expected == "number":
        return [] if isinstance(value, (int, float)) else [f"{path} must be a number."]
    if expected == "boolean":
        return [] if isinstance(value, bool) else [f"{path} must be a boolean."]
    return []


def normalize_number(token: str) -> str:
    """Normalize a numeric token for comparison across formatting styles."""
    value = token.replace(",", "")
    if value.endswith(".0"):
        value = value[:-2]
    if value.isdigit():
        value = value.lstrip("0") or "0"
    return value


def _content_text(text: str) -> str:
    """Remove contact details so phone and email digit noise is ignored."""
    without_emails = EMAIL_PATTERN.sub(" ", text)
    return PHONE_PATTERN.sub(" ", without_emails)


def numbers_in(text: str) -> set[str]:
    """Return the distinct normalized numbers in the non-contact text."""
    return {
        normalize_number(token)
        for token in _NUMBER_PATTERN.findall(_content_text(text))
    }


def content_without_summary(text: str) -> str:
    """Remove the source summary so its numbers do not drive the rewrite check."""
    matches = list(SECTION_HEADER_PATTERN.finditer(text))
    for index, match in enumerate(matches):
        if ALIAS_TO_CANONICAL.get(match.group(1).lower()) != "PROFESSIONAL SUMMARY":
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        return (text[: match.start()] + text[end:]).strip()
    return text


def source_numbers(text: str) -> set[str]:
    """Return the numbers the rewrite must preserve, excluding the source summary."""
    return numbers_in(content_without_summary(text))


def find_email(text: str) -> str:
    """Return the first email address in the text, or an empty string."""
    match = EMAIL_PATTERN.search(text)
    return match.group(0) if match else ""


def find_phone(text: str) -> str:
    """Return the first phone number in the text, or an empty string."""
    match = PHONE_PATTERN.search(text)
    return match.group(0).strip() if match else ""


def extract_contact(text: str) -> dict[str, str]:
    """Extract the contact fields that can be restored deterministically."""
    return {"email": find_email(text), "phone": find_phone(text)}


def source_sections(text: str) -> list[str]:
    """Return the canonical section names detected in the source CV."""
    found: list[str] = []
    for match in SECTION_HEADER_PATTERN.finditer(text):
        canonical = ALIAS_TO_CANONICAL.get(match.group(1).lower())
        if canonical and canonical not in found:
            found.append(canonical)
    return found


def extract_section_text(text: str, canonical: str) -> str:
    """Return the body of one source section, or an empty string."""
    matches = list(SECTION_HEADER_PATTERN.finditer(text))
    for index, match in enumerate(matches):
        if ALIAS_TO_CANONICAL.get(match.group(1).lower()) != canonical:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        return text[match.end() : end].strip()
    return ""


def normalize_section_name(name: str) -> str:
    """Map a free-form section name to its canonical uppercase form."""
    cleaned = " ".join(name.split()).strip().lower()
    return ALIAS_TO_CANONICAL.get(cleaned, cleaned.upper())


def payload_sections(payload: dict[str, Any]) -> set[str]:
    """Return the canonical sections represented by a JSON Resume document."""
    present: set[str] = set()
    basics = payload.get("basics") or {}
    if any(str(basics.get(key, "")).strip() for key in ("name", "email", "phone", "url", "location")):
        present.add("CONTACT")
    for key, canonical in _STANDARD_SECTION_KEYS.items():
        if payload.get(key):
            present.add(canonical)
    for custom in payload.get("customSections") or []:
        name = normalize_section_name(str(custom.get("name", "")))
        if name:
            present.add(name)
    return present


def _is_covered(section: str, present: set[str]) -> bool:
    if section in present:
        return True
    # Only multi-word names may match approximately, so a generic
    # "EXPERIENCE" section cannot stand in for "VOLUNTEER EXPERIENCE".
    return any(
        len(name.split()) > 1 and (section in name or name in section)
        for name in present
    )


def validate_cv(source_text: str, payload: dict[str, Any]) -> ValidationReport:
    """Validate one rewritten CV against the source text."""
    from cv_builder.llm.schema import REWRITE_SCHEMA

    errors = schema_errors(payload, REWRITE_SCHEMA)
    report = ValidationReport(errors=errors)
    if errors:
        return report

    source_numbers = numbers_in(content_without_summary(source_text))
    output_numbers = numbers_in(_payload_text(payload))
    report.missing_numbers = sorted(source_numbers - output_numbers)
    report.invented_numbers = sorted(output_numbers - source_numbers)

    contact = extract_contact(source_text)
    basics = payload.get("basics", {})
    report.missing_contact = [
        field
        for field, value in contact.items()
        if value and not str(basics.get(field, "")).strip()
    ]

    present = payload_sections(payload)
    report.missing_sections = [
        section
        for section in source_sections(source_text)
        if section != "PROFESSIONAL SUMMARY" and not _is_covered(section, present)
    ]
    return report


def section_coverage(
    source_text: str, payload: dict[str, Any]
) -> tuple[float, list[str]]:
    """Return the share of source sections represented and the missing names."""
    sections = [
        section
        for section in source_sections(source_text)
        if section != "PROFESSIONAL SUMMARY"
    ]
    if not sections:
        return 1.0, []
    present = payload_sections(payload)
    missing = [section for section in sections if not _is_covered(section, present)]
    return (len(sections) - len(missing)) / len(sections), missing


def _payload_text(payload: dict[str, Any]) -> str:
    """Flatten payload text excluding basics.summary, which is validated separately."""
    body = dict(payload)
    basics = body.get("basics")
    if isinstance(basics, dict):
        basics_copy = dict(basics)
        basics_copy.pop("summary", None)
        body["basics"] = basics_copy
    return flatten_text(body)


def summary_word_count(summary: str) -> int:
    """Count whitespace-separated words in a summary."""
    return len(summary.split())


def validate_summary(summary: str, source_text: str) -> tuple[bool, str]:
    """Validate a generated summary for length and invented numbers."""
    words = summary_word_count(summary)
    if words < MIN_SUMMARY_WORDS:
        return False, f"The summary is too short ({words} words)."
    if words > MAX_SUMMARY_WORDS:
        return False, f"The summary is too long ({words} words, limit {MAX_SUMMARY_WORDS})."
    invented = numbers_in(summary) - numbers_in(source_text)
    if invented:
        return False, "The summary contains numbers that are not in the source CV: " + ", ".join(
            sorted(invented)
        )
    return True, ""
