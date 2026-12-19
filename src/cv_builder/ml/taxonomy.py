"""Canonical skill taxonomy, alias normalization, and single-pass boundary-safe extraction."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from cv_builder.config import ROOT_DIR

DEFAULT_TAXONOMY_PATH = ROOT_DIR / "configs" / "skills_taxonomy.json"
_CASE_SENSITIVE_SHORT = {"R", "Go"}


def _combined_pattern(terms: list[str], flags: int = 0) -> re.Pattern[str] | None:
    """Compile one longest-first boundary-safe alternation pattern for all terms."""
    unique = sorted({term for term in terms if term}, key=len, reverse=True)
    if not unique:
        return None
    body = "|".join(re.escape(term) for term in unique)
    return re.compile(rf"(?<![A-Za-z0-9_+#.])(?:{body})(?![A-Za-z0-9_+#])", flags)


@lru_cache(maxsize=4)
def load_taxonomy(path: str | None = None) -> dict[str, Any]:
    """Load the skill taxonomy JSON once per path."""
    target = Path(path) if path else DEFAULT_TAXONOMY_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "skills" not in data or "roles" not in data:
        raise ValueError(f"Invalid skill taxonomy format at {target}.")
    return data


@lru_cache(maxsize=4)
def _compiled_index(
    path: str | None = None,
) -> tuple[
    re.Pattern[str] | None,
    re.Pattern[str] | None,
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, str],
    dict[str, int],
]:
    """Build single-pass compiled matchers and alias lookups from the taxonomy."""
    taxonomy = load_taxonomy(path)
    ci_terms: list[str] = []
    cs_terms: list[str] = []
    ci_map: dict[str, list[str]] = {}
    cs_map: dict[str, list[str]] = {}
    aliases: dict[str, str] = {}
    order: dict[str, int] = {}

    for idx, (canonical, synonym_list) in enumerate(taxonomy["skills"].items()):
        order[canonical] = idx
        terms = [canonical, *(synonym_list or [])]
        for term in terms:
            cleaned = str(term).strip()
            if not cleaned:
                continue
            aliases[cleaned.casefold()] = canonical
            if cleaned in _CASE_SENSITIVE_SHORT:
                cs_terms.append(cleaned)
                cs_map.setdefault(cleaned, []).append(canonical)
            else:
                ci_terms.append(cleaned)
                ci_map.setdefault(cleaned.casefold(), []).append(canonical)

    ci_re = _combined_pattern(ci_terms, flags=re.IGNORECASE)
    cs_re = _combined_pattern(cs_terms, flags=0)
    return ci_re, cs_re, ci_map, cs_map, aliases, order


def canonicalize_skill(name: str, path: str | None = None) -> str:
    """Return the canonical skill name for an alias, or the stripped input if unknown."""
    cleaned = (name or "").strip()
    if not cleaned:
        return ""
    _, _, _, _, aliases, _ = _compiled_index(path)
    return aliases.get(cleaned.casefold(), cleaned)


def extract_skills(text: str, path: str | None = None) -> list[str]:
    """Extract canonical skill names mentioned in text in taxonomy order."""
    if not text or not text.strip():
        return []
    ci_re, cs_re, ci_map, cs_map, _, order = _compiled_index(path)
    found: set[str] = set()
    if ci_re is not None:
        for match in ci_re.finditer(text):
            found.update(ci_map.get(match.group(0).casefold(), ()))
    if cs_re is not None:
        for match in cs_re.finditer(text):
            found.update(cs_map.get(match.group(0), ()))
    return sorted(found, key=lambda name: order.get(name, 10**6))


def role_profiles(path: str | None = None) -> list[dict[str, Any]]:
    """Return role-to-skill clusters from the taxonomy."""
    return list(load_taxonomy(path).get("roles", []))
