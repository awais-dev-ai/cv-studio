"""JSON Resume schema used as the intermediate CV representation."""

from __future__ import annotations

from typing import Any

_BASICS = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "label": {"type": "string"},
        "email": {"type": "string"},
        "phone": {"type": "string"},
        "url": {"type": "string"},
        "location": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["name", "label", "email", "phone", "url", "location", "summary"],
}

_WORK = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "position": {"type": "string"},
            "location": {"type": "string"},
            "startDate": {"type": "string"},
            "endDate": {"type": "string"},
            "highlights": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "name",
            "position",
            "location",
            "startDate",
            "endDate",
            "highlights",
        ],
    },
}

_EDUCATION = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "institution": {"type": "string"},
            "area": {"type": "string"},
            "studyType": {"type": "string"},
            "startDate": {"type": "string"},
            "endDate": {"type": "string"},
        },
        "required": ["institution", "area", "studyType", "startDate", "endDate"],
    },
}

_SKILLS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "keywords"],
    },
}

_PROJECTS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "description": {"type": "string"},
            "highlights": {"type": "array", "items": {"type": "string"}},
            "keywords": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "description", "highlights", "keywords"],
    },
}

_CERTIFICATIONS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "issuer": {"type": "string"},
            "date": {"type": "string"},
        },
        "required": ["name", "issuer", "date"],
    },
}

_LANGUAGES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "language": {"type": "string"},
            "fluency": {"type": "string"},
        },
        "required": ["language", "fluency"],
    },
}

_CUSTOM_SECTIONS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "items"],
    },
}

REWRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "basics": _BASICS,
        "work": _WORK,
        "education": _EDUCATION,
        "skills": _SKILLS,
        "projects": _PROJECTS,
        "certifications": _CERTIFICATIONS,
        "languages": _LANGUAGES,
        "customSections": _CUSTOM_SECTIONS,
    },
    "required": [
        "basics",
        "work",
        "education",
        "skills",
        "projects",
        "certifications",
        "languages",
        "customSections",
    ],
}

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
}


def empty_cv() -> dict[str, Any]:
    """Return an empty JSON Resume document with every expected key present."""
    return {
        "basics": {
            "name": "",
            "label": "",
            "email": "",
            "phone": "",
            "url": "",
            "location": "",
            "summary": "",
        },
        "work": [],
        "education": [],
        "skills": [],
        "projects": [],
        "certifications": [],
        "achievements": [],
        "languages": [],
        "customSections": [],
    }


def to_strict_schema(schema: Any) -> Any:
    """Convert a JSON schema to the strict form required by OpenAI-compatible APIs."""
    if isinstance(schema, dict):
        result = {key: to_strict_schema(value) for key, value in schema.items()}
        if result.get("type") == "object" and "properties" in result:
            result["additionalProperties"] = False
            result["required"] = list(result["properties"].keys())
        return result
    if isinstance(schema, list):
        return [to_strict_schema(item) for item in schema]
    return schema
