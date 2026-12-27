"""Shared fixtures: representative CV text, a valid payload, and a scripted provider."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from cv_builder.llm.base import LLMResult

SAMPLE_SOURCE = """JANE DOE
jane@example.com | +1 555-0100 | San Francisco, CA | linkedin.com/in/janedoe

PROFESSIONAL SUMMARY
Software engineer with 8 years of experience building Python services.

SKILLS
Python, SQL, Docker, AWS, Kubernetes

EXPERIENCE
Acme Corp | Senior Software Engineer | 2020-Present
- Cut API latency by 40 percent.
- Led a team of 5 engineers.

Beta Analytics | Software Engineer | 2017-2020
- Built an ETL pipeline processing 12 million records per day.

EDUCATION
BS Computer Science | State University | 2013-2017

PROJECTS
Metrics library
- Built a Python library with 1,200 GitHub stars.

CERTIFICATIONS
AWS Certified Solutions Architect | Amazon | 2022

VOLUNTEER EXPERIENCE
Code mentor
- Mentored 20 students in weekend workshops.
"""


def sample_payload() -> dict[str, Any]:
    """Return a schema-valid rewrite that preserves every source fact."""
    return {
        "basics": {
            "name": "Jane Doe",
            "label": "Senior Software Engineer",
            "email": "",
            "phone": "",
            "url": "",
            "location": "San Francisco, CA",
            "summary": (
                "Senior software engineer with a track record of cutting API latency "
                "by 40 percent and leading small teams."
            ),
        },
        "work": [
            {
                "name": "Acme Corp",
                "position": "Senior Software Engineer",
                "location": "San Francisco, CA",
                "startDate": "2020",
                "endDate": "Present",
                "highlights": [
                    "Cut API latency by 40 percent.",
                    "Led a team of 5 engineers.",
                ],
            },
            {
                "name": "Beta Analytics",
                "position": "Software Engineer",
                "location": "",
                "startDate": "2017",
                "endDate": "2020",
                "highlights": [
                    "Built an ETL pipeline processing 12 million records per day."
                ],
            },
        ],
        "education": [
            {
                "institution": "State University",
                "area": "Computer Science",
                "studyType": "BS",
                "startDate": "2013",
                "endDate": "2017",
            }
        ],
        "skills": [
            {"name": "Core", "keywords": ["Python", "SQL", "Docker", "AWS", "Kubernetes"]}
        ],
        "projects": [
            {
                "name": "Metrics library",
                "description": "",
                "highlights": ["Built a Python library with 1,200 GitHub stars."],
                "keywords": [],
            }
        ],
        "certifications": [
            {
                "name": "AWS Certified Solutions Architect",
                "issuer": "Amazon",
                "date": "2022",
            }
        ],
        "languages": [],
        "customSections": [
            {
                "name": "Volunteer Experience",
                "items": [
                    "Code mentor",
                    "Mentored 20 students in weekend workshops.",
                ],
            }
        ],
    }


class ScriptedProvider:
    """Provider double that returns queued payloads and records every call."""

    name = "fake"
    model = "fake-1"

    def __init__(
        self, responses: list[dict[str, Any] | Callable[..., dict[str, Any]]]
    ) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> LLMResult:
        self.calls.append({"system": system, "user": user, "schema": schema})
        if not self.responses:
            raise AssertionError("ScriptedProvider ran out of responses.")
        response = self.responses.pop(0)
        payload = response(system, user, schema) if callable(response) else response
        return LLMResult(payload=payload, provider=self.name, model=self.model)

    @property
    def steps(self) -> list[str]:
        """Return the kind of each prompt in call order."""
        steps = []
        for call in self.calls:
            user = call["user"]
            if user.startswith("ISSUES TO FIX:"):
                steps.append("repair")
            elif user.startswith("IMPROVED CV JSON:"):
                steps.append("summary")
            else:
                steps.append("rewrite")
        return steps


def isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading the developer's local .env file or host keys."""
    monkeypatch.setattr("cv_builder.config.load_env", lambda: None)
    monkeypatch.setattr("cv_builder.config._environment_at_import", {})
    monkeypatch.setattr("cv_builder.config._runtime_dotenv_values", {})
    monkeypatch.setattr("cv_builder.config._read_env_lines", lambda: [])
    for key in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def source_text() -> str:
    """Return the shared source CV text."""
    return SAMPLE_SOURCE


@pytest.fixture
def valid_payload() -> dict[str, Any]:
    """Return the shared schema-valid rewrite payload."""
    return sample_payload()
