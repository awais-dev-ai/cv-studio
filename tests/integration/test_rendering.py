"""Tests for theme rendering and PDF export."""

from __future__ import annotations

import pytest

from cv_builder.llm.schema import empty_cv
from cv_builder.rendering import get_theme, list_themes, render_cv_html
from cv_builder.rendering.render import chrome_binary, render_cv_pdf


def test_registry_lists_vendored_themes():
    names = [theme.name for theme in list_themes()]

    assert names == ["ats", "modern"]
    assert get_theme("modern").kind == "sidebar"
    with pytest.raises(KeyError, match="Unknown theme"):
        get_theme("missing")


@pytest.mark.parametrize("theme", ["ats", "modern"])
def test_render_html_is_self_contained(valid_payload, theme):
    html = render_cv_html(valid_payload, theme)

    assert html.startswith("<!DOCTYPE html>")
    assert "Jane Doe" in html
    assert "Cut API latency by 40 percent." in html
    assert "Volunteer Experience" in html
    assert "<style>" in html
    assert "{{" not in html
    assert "{%" not in html


def test_render_html_escapes_untrusted_text(valid_payload):
    payload = dict(valid_payload)
    payload["basics"] = {**payload["basics"], "name": "<script>alert(1)</script>"}

    html = render_cv_html(payload, "ats")

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_render_empty_cv_does_not_crash():
    html = render_cv_html(empty_cv(), "modern")

    assert "<main>" in html


@pytest.mark.requires_chrome
def test_pdf_export_requires_chrome(valid_payload):
    try:
        chrome_binary()
    except FileNotFoundError:
        pytest.skip("Chrome is not installed.")

    pdf = render_cv_pdf(valid_payload, "ats")

    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000
