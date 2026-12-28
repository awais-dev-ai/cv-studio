"""Integration tests covering 5 realistic student profiles and DOCX/HTML export."""

from __future__ import annotations

import io
import pytest
from docx import Document

from cv_builder.llm.schema import empty_cv
from cv_builder.rendering import render_cv_docx, render_cv_html


def _make_profile(name: str, label: str, email: str, skills: list[str], extra: dict | None = None) -> dict:
    cv = empty_cv()
    cv["basics"].update({
        "name": name,
        "label": label,
        "email": email,
        "phone": "+92 300 0000000",
        "summary": f"{label} focused on delivering measurable impact.",
    })
    cv["skills"] = [{"name": s, "keywords": []} for s in skills]
    if extra:
        cv.update(extra)
    return cv


PROFILES = [
    _make_profile(
        "Ayesha Khan",
        "Computer Science Intern",
        "ayesha@uni.edu",
        ["Python", "SQL", "Git"],
        {
            "education": [{"institution": "NUST", "studyType": "BS", "area": "CS", "startDate": "2022", "endDate": "2026"}],
            "projects": [{"name": "Campus Bus Tracker", "description": "Real-time GPS tracker", "highlights": ["Reduced wait times by 20%"], "keywords": ["Python"]}],
        },
    ),
    _make_profile(
        "Bilal Ahmed",
        "Data Science Graduate",
        "bilal@uni.edu",
        ["Python", "Pandas", "Scikit-learn", "Tableau"],
        {
            "work": [{"name": "FinTech Lab", "position": "Data Analyst Intern", "location": "Lahore", "startDate": "2024", "endDate": "2025", "highlights": ["Built churn model with 84% F1"]}],
            "certifications": [{"name": "Google Data Analytics", "issuer": "Coursera", "date": "2024"}],
        },
    ),
    _make_profile(
        "Sara Malik",
        "Business & Marketing Associate",
        "sara@uni.edu",
        ["Excel", "SEO", "Content Strategy"],
        {"achievements": ["1st Place National Case Competition 2025"]},
    ),
    _make_profile(
        "Usman Tariq",
        "Mechanical Engineering Student",
        "usman@uni.edu",
        ["SolidWorks", "MATLAB", "CAD"],
        {"projects": [{"name": "Solar Desalination Unit", "description": "Thermal prototype " + ("x" * 300), "highlights": [], "keywords": []}]},
    ),
    _make_profile(
        "Hira Noor\x00",
        "Career Changer — Web Developer",
        "hira@uni.edu",
        ["HTML", "CSS", "JavaScript", "React"],
    ),
]


@pytest.mark.parametrize("profile", PROFILES)
def test_five_realistic_profiles_export_html_and_docx(profile: dict) -> None:
    for theme in ("ats", "modern"):
        html = render_cv_html(profile, theme)
        assert profile["basics"]["name"].replace("\x00", "") in html
        assert "\x00" not in html

    docx_bytes = render_cv_docx(profile)
    assert docx_bytes[:2] == b"PK"
    doc = Document(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert profile["basics"]["name"].replace("\x00", "") in full_text
    if profile["basics"]["name"] == "Usman Tariq":
        long_text = "x" * 300
        assert long_text in render_cv_html(profile, "ats")
        assert long_text in full_text


def test_export_rejects_missing_name() -> None:
    with pytest.raises(ValueError, match="full name"):
        render_cv_docx(empty_cv())


def test_export_rejects_invalid_email() -> None:
    profile = empty_cv()
    profile["basics"].update({"name": "Student", "email": "not-an-email"})

    with pytest.raises(ValueError, match="valid email"):
        render_cv_docx(profile)


def test_render_rejects_malformed_repeatable_section() -> None:
    profile = empty_cv()
    profile["work"] = "not-a-list"

    with pytest.raises(ValueError, match="Experience section has an unexpected format"):
        render_cv_html(profile)
