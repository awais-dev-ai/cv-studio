"""Prompts for CV rewriting, repair, and the summary-last step."""

from __future__ import annotations

import json
from typing import Any

from cv_builder.constants import MAX_SUMMARY_WORDS

_REWRITE_SYSTEM = f"""You are a senior CV editor.

Rewrite the supplied CV into the JSON structure defined by the response schema.
Rules:
- Rewrite wording for clarity, impact, and professional tone.
- Never invent employers, job titles, dates, degrees, certifications, skills, or numbers.
- Preserve every fact and every number from the source CV exactly.
- Preserve every source section. Put sections that have no standard field into customSections.
- Keep bullet points as separate strings in the relevant highlights arrays.
- Use ISO-like dates: YYYY, YYYY-MM, or "Present" for current roles.
- Write basics.summary as 2 to 3 concise sentences (at most {MAX_SUMMARY_WORDS} words) leading with the target role or strongest identity, grounded strictly in the source CV, with no headings, bullets, or invented numbers.
- Do not add commentary, markdown, or text outside the JSON object."""

_SUMMARY_SYSTEM = f"""You are a senior CV editor writing the professional summary last.

Write a summary for the CV provided as JSON.
Rules:
- 2 to 3 sentences, at most {MAX_SUMMARY_WORDS} words.
- Lead with the candidate's target role or strongest professional identity.
- Ground every claim in the provided JSON; never invent facts, employers, metrics, or numbers.
- Mention years of experience only when the JSON supports it.
- Do not repeat the CV verbatim; synthesize the most relevant strengths.
- Do not use headings or bullet points.
- Return only the JSON object requested by the response schema."""

_REPAIR_SYSTEM = """You are repairing a JSON CV.

The current JSON failed validation against its source CV. Fix only the listed issues.
Rules:
- Restore every missing fact and number from the source CV exactly.
- Restore missing sections; use customSections when no standard field fits.
- Never invent new facts, employers, dates, degrees, or numbers.
- Return the complete corrected JSON object and nothing else."""


def rewrite_messages(source_text: str, target_role: str = "") -> tuple[str, str]:
    """Build the system and user messages for the full-CV rewrite."""
    role_line = target_role.strip() or "(not specified)"
    user = (
        f"Target role: {role_line}\n\n"
        "SOURCE CV:\n<<<CV\n"
        f"{source_text.strip()}\n"
        "CV>>>"
    )
    return _REWRITE_SYSTEM, user


def repair_messages(
    source_text: str, payload: dict[str, Any], issues: list[str]
) -> tuple[str, str]:
    """Build the system and user messages for a validation repair pass."""
    issue_lines = "\n".join(f"- {issue}" for issue in issues)
    user = (
        "ISSUES TO FIX:\n"
        f"{issue_lines}\n\n"
        "CURRENT JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n\n"
        "SOURCE CV:\n<<<CV\n"
        f"{source_text.strip()}\n"
        "CV>>>"
    )
    return _REPAIR_SYSTEM, user


def summary_messages(
    payload: dict[str, Any], original_summary: str = "", extra_rule: str = ""
) -> tuple[str, str]:
    """Build the system and user messages for the summary-last call."""
    system = _SUMMARY_SYSTEM
    if extra_rule:
        system = f"{system}\n- {extra_rule}"
    body = dict(payload)
    basics = dict(body.get("basics", {}))
    basics.pop("summary", None)
    body["basics"] = basics
    user = (
        "IMPROVED CV JSON:\n"
        f"{json.dumps(body, ensure_ascii=False)}\n\n"
        "ORIGINAL SUMMARY (tone reference only, do not copy):\n"
        f"{original_summary.strip() or '(none)'}"
    )
    return system, user
