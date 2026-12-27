"""Tests for deterministic CV and summary validation."""

from __future__ import annotations

from copy import deepcopy

from cv_builder.llm.schema import REWRITE_SCHEMA
from cv_builder.llm.validate import (
    content_without_summary,
    extract_contact,
    extract_section_text,
    normalize_section_name,
    numbers_in,
    schema_errors,
    section_coverage,
    source_numbers,
    source_sections,
    validate_cv,
    validate_summary,
)


def test_schema_errors_flags_missing_required_keys(valid_payload):
    payload = deepcopy(valid_payload)
    del payload["basics"]["name"]
    del payload["work"]

    errors = schema_errors(payload, REWRITE_SCHEMA)

    assert any("basics.name is required" in error for error in errors)
    assert any("$.work is required" in error for error in errors)


def test_schema_errors_flags_wrong_types(valid_payload):
    payload = deepcopy(valid_payload)
    payload["skills"][0]["keywords"] = "Python"

    errors = schema_errors(payload, REWRITE_SCHEMA)

    assert any("$.skills[0].keywords must be an array" in error for error in errors)


def test_validate_cv_accepts_faithful_payload(source_text, valid_payload):
    report = validate_cv(source_text, valid_payload)

    assert report.ok
    assert report.missing_numbers == []
    assert report.missing_sections == []
    assert report.missing_contact == ["email", "phone"]


def test_summary_numbers_are_not_required_in_the_rewrite(source_text):
    assert "8" in numbers_in(source_text)
    assert "8" not in source_numbers(source_text)
    assert "40" in source_numbers(source_text)
    assert "professional summary" not in content_without_summary(source_text).lower()


def test_validate_cv_reports_missing_numbers(source_text, valid_payload):
    payload = deepcopy(valid_payload)
    payload["work"][0]["highlights"] = ["Led a team of 5 engineers."]

    report = validate_cv(source_text, payload)

    assert "40" in report.missing_numbers
    assert report.needs_repair


def test_validate_cv_reports_invented_numbers(source_text, valid_payload):
    payload = deepcopy(valid_payload)
    payload["work"][1]["highlights"].append("Saved the company $900,000.")

    report = validate_cv(source_text, payload)

    assert "900000" in report.invented_numbers


def test_validate_cv_reports_missing_sections(source_text, valid_payload):
    payload = deepcopy(valid_payload)
    payload["customSections"] = []

    report = validate_cv(source_text, payload)

    assert "VOLUNTEER EXPERIENCE" in report.missing_sections


def test_contact_extraction_and_section_detection(source_text):
    contact = extract_contact(source_text)

    assert contact == {"email": "jane@example.com", "phone": "+1 555-0100"}
    assert source_sections(source_text) == [
        "PROFESSIONAL SUMMARY",
        "SKILLS",
        "EXPERIENCE",
        "EDUCATION",
        "PROJECTS",
        "CERTIFICATIONS",
        "VOLUNTEER EXPERIENCE",
    ]
    assert "Mentored 20 students" in extract_section_text(
        source_text, "VOLUNTEER EXPERIENCE"
    )


def test_section_coverage_and_alias_normalization(valid_payload):
    coverage, missing = section_coverage("Skills\nPython", valid_payload)

    assert coverage == 1.0
    assert missing == []
    assert normalize_section_name("volunteer experience") == "VOLUNTEER EXPERIENCE"
    assert normalize_section_name("Awards & Honors") == "AWARDS & HONORS"


def test_validate_summary_rules(source_text):
    ok, reason = validate_summary(
        "Senior engineer with 8 years of experience shipping Python services.", source_text
    )
    assert ok, reason

    ok, reason = validate_summary("Engineer.", source_text)
    assert not ok and "too short" in reason

    ok, reason = validate_summary("Engineer " + "word " * 90, source_text)
    assert not ok and "too long" in reason

    ok, reason = validate_summary(
        "Engineer who delivered 987 million results and led teams.", source_text
    )
    assert not ok and "987" in reason
