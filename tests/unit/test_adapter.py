"""Tests for the JSON Resume to theme view-model adapter."""

from __future__ import annotations

from cv_builder.rendering.adapter import (
    build_view,
    format_date,
    format_range,
    initials,
)


def test_format_date_variants():
    assert format_date("2020-03") == "Mar 2020"
    assert format_date("2020-03-15") == "Mar 2020"
    assert format_date("2020") == "2020"
    assert format_date("present") == "Present"
    assert format_date("") == ""
    assert format_date(None) == ""
    assert format_date("Spring 2021") == "Spring 2021"


def test_format_range_and_initials():
    assert format_range("2020-01", "2021-06") == "Jan 2020 — Jun 2021"
    assert format_range("", "2021-06") == "Jun 2021"
    assert format_range("2020", "") == "2020"
    assert initials("Jane Mary Doe") == "JD"
    assert initials("Jane") == "J"
    assert initials("   ") == ""


def test_build_view_maps_every_section(valid_payload):
    view = build_view(valid_payload)

    assert view["name"] == "Jane Doe"
    assert {"text": "San Francisco, CA", "href": ""} in view["contact"]
    assert view["experience"][0]["position"] == "Senior Software Engineer"
    assert view["experience"][0]["dates"] == "2020 — Present"
    assert view["experience"][0]["org"] == "Acme Corp"
    assert view["education"][0]["position"] == "BS, Computer Science"
    assert view["skills"] == ["Python", "SQL", "Docker", "AWS", "Kubernetes"]
    assert view["projects"][0]["position"] == "Metrics library"
    assert view["certifications"][0]["org"] == "Amazon"
    assert view["extras"][0]["title"] == "Volunteer Experience"
    assert view["summary"].startswith("Senior software engineer")


def test_build_view_handles_empty_document():
    assert build_view({})["skills"] == []
    assert build_view({})["contact"] == []
