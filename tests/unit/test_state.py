"""Tests for session-state helpers and CV text flattening."""

from __future__ import annotations

from types import SimpleNamespace

from cv_builder.ui.state import (
    apply_build_result,
    cv_to_text,
    ensure_state,
    load_cv,
    reset_generated,
    set_notice,
    set_source_text,
)


def test_ensure_state_defaults_are_independent():
    state = {}

    ensure_state(state)
    ensure_state(state)

    assert state["source_text"] == ""
    assert state["cv"] is None
    assert state["template"] == "ats"
    assert state["warnings"] == []
    assert state["gemini_models"] == []
    assert state["openrouter_models"] == []

    state["warnings"].append("one")
    assert state["warnings"] == ["one"]


def test_apply_build_result_and_reset():
    state = {}
    ensure_state(state)
    result = SimpleNamespace(
        cv={"basics": {"name": "Jane Doe"}},
        warnings=["w1"],
        fallbacks=["email restored"],
        provider="fake",
        model="fake-1",
    )

    apply_build_result(state, result)

    assert state["cv"]["basics"]["name"] == "Jane Doe"
    assert state["warnings"] == ["w1"]
    assert state["fallbacks"] == ["email restored"]
    assert state["cv_rev"] == 1

    reset_generated(state)

    assert state["cv"] is None
    assert state["warnings"] == []
    assert state["cv_rev"] == 2


def test_load_cv_drops_results_of_previous_cv():
    state = {}
    ensure_state(state)
    state["gap"] = object()
    state["assist_suggestions"] = {"clarity_notes": ["x"]}

    load_cv(state, {"basics": {}}, title="Saved")

    assert state["gap"] is None
    assert state["assist_suggestions"] is None
    assert state["version_title"] == "Saved"


def test_source_text_and_notice_revisions_increase():
    state = {}
    ensure_state(state)

    set_source_text(state, "hello")
    set_notice(state, "one")
    first = state["notice"]["id"]
    set_notice(state, "two", "error")

    assert (state["source_text"], state["source_rev"]) == ("hello", 1)
    assert state["notice"]["id"] == first + 1
    assert state["notice"]["level"] == "error"


def test_cv_to_text_flattens_nested_values(valid_payload):
    text = cv_to_text(valid_payload)

    assert "Jane Doe" in text
    assert "Cut API latency by 40 percent." in text
    assert "Senior Software Engineer" in text
