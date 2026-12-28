"""Unit tests for UI action handlers, settings validation, DOCX export, and streaming."""

from __future__ import annotations

import io
from pathlib import Path

from conftest import isolate_env
from docx import Document

from cv_builder.llm.schema import empty_cv
from cv_builder.rendering import render_cv_docx
from cv_builder.storage import Database, signup_user
from cv_builder.ui.actions import apply_full_cv_update, handle_version_action
from cv_builder.ui.assist_actions import handle_assist_and_export
from cv_builder.ui.build_actions import handle_build_action
from cv_builder.ui.sessions import SessionStore
from cv_builder.ui.settings_actions import handle_settings_action
from cv_builder.ui.state import ensure_state


def _signed_in_state(tmp_path: Path) -> tuple[dict, Database]:
    db = Database(tmp_path / "actions.db")
    user = signup_user(db, "student@uni.edu", "Ayesha Khan", "StrongPass123").user
    state: dict = {}
    ensure_state(state)
    state["user"] = user
    return state, db


def _named_empty_cv(name: str = "Ayesha Khan") -> dict:
    cv = empty_cv()
    cv["basics"]["name"] = name
    return cv


def test_skill_edits_preserve_existing_keywords():
    cv = empty_cv()
    cv["skills"] = [{"name": "Languages", "keywords": ["Python", "SQL"]}]

    apply_full_cv_update(cv, {"skills": ["Languages", "Docker"]})

    assert cv["skills"] == [
        {"name": "Languages", "keywords": ["Python", "SQL"]},
        {"name": "Docker", "keywords": []},
    ]


def test_skill_edits_preserve_groups_when_editing_flattened_keywords():
    cv = empty_cv()
    cv["skills"] = [
        {"name": "Languages", "keywords": ["Python", "SQL"]},
        {"name": "Cloud", "keywords": ["AWS"]},
    ]

    apply_full_cv_update(cv, {"skills": ["Python", "Docker"]})

    assert cv["skills"] == [
        {"name": "Languages", "keywords": ["Python"]},
        {"name": "Docker", "keywords": []},
    ]


def test_saving_a_loaded_version_keeps_its_title(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = _named_empty_cv()
    handle_version_action("save_cv_version", {"title": "Backend CV"}, state, db)
    vid = state["active_cv_id"]

    handle_version_action("new_blank_cv", {}, state, db)
    handle_version_action("load_cv_version", {"version_id": vid}, state, db)
    handle_version_action("save_cv_version", {}, state, db)

    assert state["version_title"] == "Backend CV"
    assert [v["title"] for v in db.list_cv_versions(state["user"]["id"])] == ["Backend CV"]


def test_save_rejects_empty_name_and_invalid_email(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = empty_cv()

    handle_version_action("save_cv_version", {"title": "NoName"}, state, db)
    assert state["notice"]["level"] == "error"
    assert "full name" in state["editor_error"].lower()
    assert db.list_cv_versions(state["user"]["id"]) == []

    state["cv"] = _named_empty_cv()
    handle_version_action(
        "save_cv_version",
        {"title": "BadEmail", "cv_update": {"email": "not-an-email"}},
        state,
        db,
    )
    assert state["notice"]["level"] == "error"
    assert "valid email" in state["editor_error"].lower()
    assert db.list_cv_versions(state["user"]["id"]) == []


def test_validate_cv_structure_rejects_non_string_achievements():
    from cv_builder.rendering.docx_export import validate_cv_structure
    import pytest

    cv = _named_empty_cv()
    cv["achievements"] = [{"bad": 1}]
    with pytest.raises(ValueError, match="Achievements"):
        validate_cv_structure(cv)


def test_new_blank_cv_clears_previous_source_and_role(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["source_text"] = "Previous CV content"
    state["target_role"] = "Senior Data Engineer"

    handle_version_action("new_blank_cv", {"target_role": "Ignored"}, state, db)

    assert state["source_text"] == ""
    assert state["target_role"] == ""
    assert state["source_rev"] == 1


def test_save_aborts_when_cv_update_fails_validation(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = empty_cv()

    handle_version_action(
        "save_cv_version",
        {"title": "Broken", "cv_update": {"work": ["not-a-dict"]}},
        state,
        db,
    )

    assert state["editor_error"]
    assert state["notice"]["level"] == "error"
    assert db.list_cv_versions(state["user"]["id"]) == []


def test_loading_a_version_resets_previous_results(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = _named_empty_cv()
    handle_version_action("save_cv_version", {"title": "One"}, state, db)
    state["gap"] = object()
    state["assist_suggestions"] = {"clarity_notes": ["old"]}

    handle_version_action("load_cv_version", {"version_id": state["active_cv_id"]}, state, db)

    assert state["gap"] is None
    assert state["assist_suggestions"] is None


def test_deleting_a_missing_version_reports_an_error(tmp_path):
    state, db = _signed_in_state(tmp_path)

    handle_version_action("delete_cv_version", {"version_id": 999}, state, db)

    assert state["notice"]["level"] == "error"


def test_duplicating_a_version_creates_a_copy_and_handles_missing(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = _named_empty_cv()
    state["source_text"] = "Original source CV"
    handle_version_action("save_cv_version", {"title": "Backend CV"}, state, db)
    vid = state["active_cv_id"]

    handle_version_action("duplicate_cv_version", {"version_id": vid}, state, db)
    titles = [v["title"] for v in db.list_cv_versions(state["user"]["id"])]
    assert "Backend CV" in titles
    assert "Backend CV (Copy)" in titles

    handle_version_action("duplicate_cv_version", {"version_id": 999}, state, db)
    assert state["notice"]["level"] == "error"


def test_settings_rejects_saving_without_key_and_reports_missing_delete(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_env_loaded", True)
    monkeypatch.setattr(cfg, "_environment_at_import", {})
    monkeypatch.setattr(cfg, "_runtime_dotenv_values", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    state: dict = {}
    ensure_state(state)

    handle_settings_action("save_settings", {"provider": "gemini", "api_key": ""}, state, {})
    assert "Enter an API key" in state["settings_error"]

    handle_settings_action("delete_saved_key", {"provider": "gemini"}, state, {})
    assert "No saved" in state["notice"]["text"]


def test_settings_persists_provider_model_and_clears_on_delete(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_env_loaded", True)
    monkeypatch.setattr(cfg, "_environment_at_import", {})
    monkeypatch.setattr(cfg, "_runtime_dotenv_values", {})
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    state: dict = {}
    ensure_state(state)
    handle_settings_action(
        "save_settings",
        {
            "provider": "openrouter",
            "api_key": "sk-or-secret",
            "model": "meta-llama/llama-3.3-70b-instruct:free",
            "remember_key": True,
        },
        state,
        {},
    )
    assert cfg.get_env("OPENROUTER_API_KEY") == "sk-or-secret"
    assert cfg.get_env("OPENROUTER_MODEL") == "meta-llama/llama-3.3-70b-instruct:free"
    assert cfg.get_env("LLM_PROVIDER") == "openrouter"

    # Changing model later on an already-saved key also persists without re-entering the key.
    handle_settings_action(
        "save_settings",
        {
            "provider": "openrouter",
            "api_key": "",
            "model": "google/gemma-2-9b-it:free",
            "remember_key": False,
        },
        state,
        {},
    )
    assert cfg.get_env("OPENROUTER_MODEL") == "google/gemma-2-9b-it:free"

    handle_settings_action("delete_saved_key", {"provider": "openrouter"}, state, {})
    assert cfg.get_env("OPENROUTER_API_KEY") == ""
    assert cfg.get_env("OPENROUTER_MODEL") == ""
    assert cfg.get_env("LLM_PROVIDER") == ""


def test_fetch_models_prefers_configured_default_model(monkeypatch):
    isolate_env(monkeypatch)
    state: dict = {}
    ensure_state(state)
    state["gemini_api_key"] = "fake-key"
    monkeypatch.setattr(
        "cv_builder.ui.settings_actions.list_provider_models",
        lambda _p, _k, **_kw: ["aqa", "gemini-3.5-flash", "gemini-3.1-flash-lite"],
    )
    cfg = {"llm": {"gemini": {"model": "gemini-3.1-flash-lite"}}}
    handle_settings_action("fetch_models", {"provider": "gemini", "api_key": ""}, state, cfg)

    assert state["gemini_model"] == "gemini-3.1-flash-lite"


def test_fetch_models_preserves_requested_and_env_model(monkeypatch):
    isolate_env(monkeypatch)
    monkeypatch.setattr("cv_builder.config._runtime_dotenv_values", {"GEMINI_MODEL": "gemini-3.5-flash"})
    monkeypatch.setattr(
        "cv_builder.ui.settings_actions.list_provider_models",
        lambda _p, _k, **_kw: ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-2.5-pro"],
    )
    cfg = {"llm": {"gemini": {"model": ""}}}

    state: dict = {}
    ensure_state(state)
    state["gemini_api_key"] = "fake-key"
    handle_settings_action("fetch_models", {"provider": "gemini", "api_key": ""}, state, cfg)
    assert state["gemini_model"] == "gemini-3.5-flash"

    handle_settings_action(
        "fetch_models",
        {"provider": "gemini", "api_key": "", "model": "gemini-2.5-pro"},
        state,
        cfg,
    )
    assert state["gemini_model"] == "gemini-2.5-pro"


def test_fetch_models_leaves_model_empty_when_unset(monkeypatch):
    isolate_env(monkeypatch)
    monkeypatch.setattr(
        "cv_builder.ui.settings_actions.list_provider_models",
        lambda _p, _k, **_kw: ["gemini-3.1-flash-lite", "gemini-3.5-flash"],
    )
    state: dict = {}
    ensure_state(state)
    state["gemini_api_key"] = "fake-key"
    handle_settings_action("fetch_models", {"provider": "gemini", "api_key": ""}, state, {})
    assert state["gemini_model"] == ""


def test_save_settings_rejects_empty_model_and_persists_choice_without_key(monkeypatch):
    isolate_env(monkeypatch)
    persisted: dict[str, str] = {}
    monkeypatch.setattr(
        "cv_builder.ui.settings_actions.upsert_dotenv",
        lambda k, v: persisted.__setitem__(k, v),
    )
    state: dict = {}
    ensure_state(state)
    state["gemini_api_key"] = "sess-key"

    handle_settings_action(
        "save_settings",
        {"provider": "gemini", "model": "", "remember_key": False},
        state,
        {"llm": {"gemini": {"model": ""}}},
    )
    assert "Select a Google Gemini model" in state["settings_error"]
    assert persisted == {}

    handle_settings_action(
        "save_settings",
        {"provider": "gemini", "model": "gemini-3.1-flash-lite", "remember_key": False},
        state,
        {"llm": {"gemini": {"model": ""}}},
    )
    assert state["settings_error"] == ""
    assert state["gemini_model"] == "gemini-3.1-flash-lite"
    assert persisted == {"LLM_PROVIDER": "gemini", "GEMINI_MODEL": "gemini-3.1-flash-lite"}
    assert "GEMINI_API_KEY" not in persisted


def test_logout_clears_provider_models_and_errors(tmp_path):
    from cv_builder.ui.actions import handle_auth_action

    state, db = _signed_in_state(tmp_path)
    state.update(
        llm_provider="openrouter",
        gemini_api_key="g-key",
        openrouter_api_key="o-key",
        gemini_model="gemini-3.1-flash-lite",
        openrouter_model="some-model:free",
        gemini_models=["gemini-3.1-flash-lite"],
        openrouter_models=["some-model:free"],
        save_rev=4,
        build_error="old",
        editor_error="old",
        job_error="old",
    )
    handle_auth_action("logout", {}, state, db, default_template="ats")

    assert state["user"] is None
    assert state["llm_provider"] == ""
    assert state["openrouter_api_key"] == ""
    assert state["openrouter_model"] == ""
    assert state["openrouter_models"] == []
    assert state["gemini_models"] == []
    assert state["save_rev"] == 0
    assert state["build_error"] == ""
    assert state["editor_error"] == ""
    assert state["job_error"] == ""


def test_suggest_role_skills_excludes_keyword_skills_and_routes_errors_to_editor(monkeypatch):
    state: dict = {}
    ensure_state(state)
    cv = empty_cv()
    cv["skills"] = [{"name": "Languages", "keywords": ["Python", "SQL"]}]
    state["cv"] = cv

    handle_assist_and_export("suggest_role_skills", {"target_role": ""}, state, {})
    assert state["editor_error"]
    assert state["build_error"] == ""

    def fake_suggest(role, owned, **_kwargs):
        assert "Python" in owned and "SQL" in owned
        return (["Docker"], "local")

    monkeypatch.setattr("cv_builder.ui.assist_actions.suggest_role_skills", fake_suggest)

    handle_assist_and_export("suggest_role_skills", {"target_role": "Backend Engineer"}, state, {})
    assert state["assist_suggestions"]["recommended_skills"] == ["Docker"]


def test_analyze_gap_uses_payload_source_text_and_validates_lengths():
    state: dict = {}
    ensure_state(state)

    handle_build_action("analyze_gap", {"job_description": "short"}, state, {})
    assert "at least 40 characters" in state["job_error"]

    handle_build_action(
        "analyze_gap",
        {"job_description": "Looking for a Python and SQL backend engineer with cloud experience."},
        state,
        {},
    )
    assert "Add or paste your CV" in state["job_error"]


def test_analyze_gap_clears_stale_result_on_gibberish_job_description():
    state: dict = {}
    ensure_state(state)
    state["source_text"] = (
        "Ayesha Khan Senior Data Engineer with 5 years Python SQL Apache Spark AWS Docker experience."
    )
    state["gap"] = object()

    handle_build_action(
        "analyze_gap",
        {"job_description": "asdfjkl;qwertyuiop zxcvbnm asdfghjkl qwertyuiopzxcvbnm lkjhgfdsa"},
        state,
        {},
    )

    assert state["gap"] is None
    assert "does not look like a valid job description" in state["job_error"]


def test_close_cv_clears_active_state_and_preserves_saved_versions(tmp_path):
    state, db = _signed_in_state(tmp_path)
    state["cv"] = _named_empty_cv()
    state["source_text"] = "Previous CV source text"
    state["target_role"] = "Data Engineer"
    state["gap"] = object()
    state["assist_suggestions"] = {"clarity_notes": ["note"]}
    handle_version_action("save_cv_version", {"title": "Saved One"}, state, db)

    handle_version_action("close_cv", {}, state, db)

    assert state["cv"] is None
    assert state["active_cv_id"] is None
    assert state["source_text"] == ""
    assert state["target_role"] == ""
    assert state["gap"] is None
    assert state["assist_suggestions"] is None
    assert [v["title"] for v in db.list_cv_versions(state["user"]["id"])] == ["Saved One"]


def test_review_wording_guards_empty_cv_and_preserves_existing_skills():
    from cv_builder.ui.assist_actions import apply_review_wording, prepare_review_wording

    state: dict = {}
    ensure_state(state)
    state["user"] = {"id": 1}
    state["llm_provider"] = "gemini"
    state["cv"] = _named_empty_cv()

    assert prepare_review_wording(state, {}) is None
    assert "Summary, Experience, or Projects" in state["editor_error"]

    state["cv"]["basics"]["summary"] = "Experienced engineer building scalable Python APIs."
    state["assist_suggestions"] = {"recommended_skills": ["Docker"]}
    snapshot = prepare_review_wording(state, {"target_role": "Backend Engineer"})
    assert snapshot is not None

    apply_review_wording(
        state,
        snapshot,
        {"bullet_improvements": ["Built scalable Python APIs."], "clarity_notes": [], "warnings": []},
        "",
    )
    assert state["assist_suggestions"]["recommended_skills"] == ["Docker"]
    assert state["assist_suggestions"]["bullet_improvements"] == ["Built scalable Python APIs."]


def test_configure_logging_writes_rotating_log_file(tmp_path):
    import logging
    from cv_builder.logging_setup import configure_logging

    log_file = tmp_path / "logs" / "app.log"
    configured = configure_logging(log_path=log_file)
    logger = logging.getLogger("cv_builder.test")
    logger.info("hello_rotating_log")
    for handler in logging.getLogger("cv_builder").handlers:
        handler.flush()

    assert configured == log_file
    assert log_file.is_file()
    assert "hello_rotating_log" in log_file.read_text(encoding="utf-8")


def test_docx_uses_the_same_formatted_dates_as_the_pdf_view(valid_payload):
    valid_payload["work"][0].update({"startDate": "2022-03", "endDate": "present"})
    valid_payload["languages"] = [{"language": "English", "fluency": "Native"}]

    text = "\n".join(p.text for p in Document(io.BytesIO(render_cv_docx(valid_payload))).paragraphs)

    assert "Mar 2022 — Present" in text
    assert "English (Native)" in text


def test_delete_key_clears_models_error_and_message():
    state: dict = {}
    ensure_state(state)
    state["gemini_api_key"] = "session-key"
    state["models_error"] = "Old error"
    state["models_message"] = "Old message"
    handle_settings_action("delete_saved_key", {"provider": "gemini"}, state, {})
    assert state["models_error"] == ""
    assert state["models_message"] == ""


def test_export_uses_unsaved_version_title_override():
    from cv_builder.ui.export_actions import export_cv_bytes

    state: dict = {}
    ensure_state(state)
    state["cv"] = _named_empty_cv("Jane Doe")
    state["version_title"] = "Old Title"

    data, filename, error = export_cv_bytes(state, {"version_title": "New Role CV"}, "docx")

    assert error == ""
    assert data is not None and data[:2] == b"PK"
    assert filename == "new_role_cv.docx"
    assert state["version_title"] == "Old Title"


def test_session_store_isolates_evicts_and_deletes():
    store = SessionStore(max_sessions=2)
    sid1, _, s1, new1 = store.get_or_create(None)
    sid2, _, s2, new2 = store.get_or_create(None)
    assert new1 and new2 and sid1 != sid2
    s1["target_role"] = "Data Engineer"
    assert s2["target_role"] == ""

    # Accessing sid1 keeps it hotter than sid2; adding sid3 evicts sid2.
    _, _, s1_again, new_again = store.get_or_create(sid1)
    assert not new_again and s1_again["target_role"] == "Data Engineer"
    sid3, _, _, _ = store.get_or_create(None)
    _, _, s2_fresh, s2_new = store.get_or_create(sid2)
    assert s2_new and s2_fresh["target_role"] == ""

    store.delete(sid3)
    _, _, _, s3_new = store.get_or_create(sid3)
    assert s3_new


def test_execute_export_rejects_empty_pdf(monkeypatch):
    from cv_builder.ui.export_actions import execute_export

    monkeypatch.setattr("cv_builder.ui.export_actions.render_cv_pdf", lambda *a, **kw: b"")
    data, filename, error = execute_export(
        {"cv": empty_cv(), "theme": "ats", "filename": "empty.pdf"}, "pdf"
    )
    assert data is None and filename == "" and error
