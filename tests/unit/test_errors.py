"""Unit tests for user-facing error translation."""

from __future__ import annotations

import sqlite3

import requests

from cv_builder.llm.base import ProviderConfigError
from cv_builder.ui.errors import user_facing_error


def test_file_not_found_for_gap_hides_internal_paths():
    msg = user_facing_error(FileNotFoundError("/internal/path/taxonomy.json"), "gap")
    assert "Job Fit resources are missing" in msg
    assert "embedding" not in msg.lower()
    assert "Job Fit model" in msg
    assert "/internal/path" not in msg


def test_parse_json_and_docx_errors_hide_technical_internals():
    import pytest

    from cv_builder.llm.base import LLMError, parse_json_object
    from cv_builder.rendering.docx_export import validate_cv_structure

    with pytest.raises(LLMError) as exc_info:
        parse_json_object("{bad json")
    assert "JSONDecodeError" not in str(exc_info.value)
    assert "Expecting" not in str(exc_info.value)
    assert "incomplete or unreadable" in str(exc_info.value)

    with pytest.raises(ValueError) as struct_exc:
        validate_cv_structure({"basics": {}, "customSections": [{"name": "Extra", "items": "oops"}]})
    assert "customSections" not in str(struct_exc.value)
    assert "Additional Sections" in str(struct_exc.value)

    assert "JSON" not in user_facing_error(ValueError('{"raw": "json"}'), "build")


def test_file_not_found_for_pdf_mentions_chrome_or_edge():
    msg = user_facing_error(FileNotFoundError("chrome not found"), "pdf")
    assert "Chrome or Microsoft Edge" in msg


def test_provider_config_error_guides_user_to_settings():
    msg = user_facing_error(
        ProviderConfigError("GEMINI_API_KEY is not set. Copy example.env..."), "build"
    )
    assert "Settings" in msg
    assert "example.env" not in msg

    or_msg = user_facing_error(ProviderConfigError("OPENROUTER_MODEL is not set."), "build")
    assert "OpenRouter model" in or_msg and "Settings" in or_msg


def test_network_timeout_and_sqlite_errors_are_user_friendly():
    assert "internet connection" in user_facing_error(requests.ConnectionError("dns fail"), "settings")
    assert "timed out" in user_facing_error(requests.Timeout("slow"), "settings")
    assert "save or load your CV" in user_facing_error(sqlite3.OperationalError("database is locked"), "storage")


def test_unexpected_error_and_internal_key_error_hide_details():
    msg = user_facing_error(RuntimeError("secret stack trace"), "build")
    assert "secret stack trace" not in msg
    assert "Could not rewrite the CV" in msg

    key_msg = user_facing_error(KeyError("internal_dict_key"), "docx")
    assert "internal_dict_key" not in key_msg
    assert "DOCX export failed" in key_msg


def test_pdf_error_gives_actionable_message():
    msg = user_facing_error(RuntimeError("chrome exited 1"), "pdf")
    assert "Chrome or Microsoft Edge" in msg
