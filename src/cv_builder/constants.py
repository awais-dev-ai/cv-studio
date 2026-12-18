"""Domain constants shared by CV validation and evaluation."""

from __future__ import annotations

import re

MAX_SUMMARY_WORDS = 80
MIN_SUMMARY_WORDS = 8

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "CONTACT": ("contact details", "contact", "personal information"),
    "PROFESSIONAL SUMMARY": (
        "professional summary",
        "career objective",
        "summary",
        "profile",
        "objective",
    ),
    "SKILLS": ("technical skills", "core competencies", "skills"),
    "EXPERIENCE": (
        "employment history",
        "professional experience",
        "work history",
        "work experience",
        "employment",
        "experience",
    ),
    "EDUCATION": ("academic qualifications", "academic background", "education"),
    "PROJECTS": ("project experience", "projects"),
    "CERTIFICATIONS": ("certifications", "certificates", "licenses"),
    "AWARDS": ("awards", "honors"),
    "HIGHLIGHTS": ("key highlights",),
    "ACCOMPLISHMENTS": ("accomplishments", "achievements"),
    "LANGUAGES": (
        "language proficiency",
        "languages spoken",
        "spoken languages",
        "langs",
        "languages",
        "lang",
    ),
    "MILITARY SERVICE": ("military experience", "military service"),
    "PUBLICATIONS": ("research publications", "publications"),
    "VOLUNTEER EXPERIENCE": ("volunteer experience", "volunteering"),
    "INTERESTS": ("interests", "hobbies"),
    "ADDITIONAL INFORMATION": ("additional information", "additional details"),
}

ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in SECTION_ALIASES.items()
    for alias in aliases
}

_SORTED_ALIASES = sorted(ALIAS_TO_CANONICAL, key=lambda alias: (-len(alias), alias))
_ALIAS_GROUP = "|".join(re.escape(alias) for alias in _SORTED_ALIASES)

SECTION_HEADER_PATTERN = re.compile(
    rf"(?m)^[ \t]*({_ALIAS_GROUP})[ \t]*(?::[ \t]*|$)",
    re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(r"(?<![\d.])(\+?\d[\d()\s.-]{6,}\d)(?![\d.])")
