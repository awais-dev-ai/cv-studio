"""Unit tests for SQLite storage, scrypt auth, and role-based AI assist."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

from cv_builder.llm.assist import (
    detect_missing_sections,
    suggest_improvements,
)
from cv_builder.llm.schema import empty_cv
from cv_builder.storage import Database, login_user, signup_user
from cv_builder.ui.actions import handle_auth_action


def test_signup_login_and_version_crud(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    bad = signup_user(db, "bad-email", "Ali", "short")
    assert not bad.ok

    ok = signup_user(db, "student@uni.edu", "Ayesha Khan", "StrongPass123")
    assert ok.ok and ok.user is not None

    dup = signup_user(db, "student@uni.edu", "Ayesha Khan", "StrongPass123")
    assert not dup.ok

    wrong_pw = login_user(db, "student@uni.edu", "WrongPass123")
    assert not wrong_pw.ok

    logged = login_user(db, "student@uni.edu", "StrongPass123")
    assert logged.ok and logged.user["name"] == "Ayesha Khan"

    cv = empty_cv()
    cv["basics"]["name"] = "Ayesha Khan"
    vid = db.save_cv_version(logged.user["id"], "SWE Intern CV", cv, target_role="Software Engineer")
    versions = db.list_cv_versions(logged.user["id"])
    assert len(versions) == 1
    assert versions[0]["id"] == vid

    loaded = db.get_cv_version(logged.user["id"], vid)
    assert loaded is not None and loaded["cv"]["basics"]["name"] == "Ayesha Khan"
    assert db.delete_cv_version(logged.user["id"], vid) is True


def test_auth_rejects_oversized_fields(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")

    assert not signup_user(db, "a" * 250 + "@example.com", "Ayesha", "StrongPass123").ok
    assert not signup_user(db, "student@uni.edu", "A" * 121, "StrongPass123").ok
    assert not signup_user(db, "student@uni.edu", "Ayesha", "x" * 1025).ok
    assert not login_user(db, "student@uni.edu", "x" * 1025).ok


def test_missing_sections_are_reported() -> None:
    cv = empty_cv()
    assert detect_missing_sections(None) == ["Summary", "Education", "Skills", "Experience", "Projects"]
    assert detect_missing_sections(cv) == ["Summary", "Education", "Skills", "Experience", "Projects"]

    cv["education"].append({"institution": "", "studyType": "", "area": "", "startDate": "", "endDate": ""})
    assert "Education" in detect_missing_sections(cv)

    cv["education"][0]["institution"] = "State University"
    assert "Education" not in detect_missing_sections(cv)
    assert "Certifications" not in detect_missing_sections(cv)
    assert "Achievements" not in detect_missing_sections(cv)

def test_logout_clears_session_api_keys(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    state = {
        "user": {"id": 1, "email": "student@uni.edu"},
        "gemini_api_key": "temporary-key",
        "openrouter_api_key": "other-temporary-key",
        "source_text": "private source",
        "target_role": "private target",
        "cv_versions": [{"id": 1}],
    }

    handled = handle_auth_action("logout", {}, state, db)

    assert handled is True
    assert state["gemini_api_key"] == ""
    assert state["openrouter_api_key"] == ""
    assert state["user"] is None
    assert state["source_text"] == ""
    assert state["target_role"] == ""
    assert state["cv_versions"] == []


def test_ai_bullet_suggestions_discard_unverified_numbers(valid_payload) -> None:
    class _SuggestionProvider:
        def complete_json(self, *_args, **_kwargs):
            return SimpleNamespace(
                payload={
                    "bullet_improvements": [
                        "Cut API latency by 40 percent.",
                        "Cut API latency by 90 percent.",
                    ],
                    "clarity_notes": ["Tighten action verbs."],
                }
            )

    suggestions = suggest_improvements(valid_payload, "Software Engineer", _SuggestionProvider())

    assert suggestions["bullet_improvements"] == ["Cut API latency by 40 percent."]
    assert suggestions["clarity_notes"] == ["Tighten action verbs."]
    assert "recommended_skills" not in suggestions
    assert suggestions["warnings"] == [
        "A bullet suggestion with an unverified number was omitted."
    ]
