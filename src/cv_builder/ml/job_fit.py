"""Local calibrated Job Fit scoring and local-first role skill recommendations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from cv_builder.config import load_config, resolve_path
from cv_builder.llm.base import LLMProvider
from cv_builder.ml.features import score_bundle
from cv_builder.ml.taxonomy import canonicalize_skill, extract_skills, role_profiles
from cv_builder.ml.text_clean import normalize_text

_ROLE_SKILLS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "skills": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    "required": ["skills"],
}

DEFAULT_MIN_JD_CHARS = 40
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_JD_SIGNAL_RE = re.compile(
    r"\b("
    r"hiring|seeking|looking for|role|position|job|candidate|applicant|"
    r"responsibilit(?:y|ies)|requirements?|qualifications?|experienced?|years?|"
    r"skills?|required|preferred|degree|bachelor'?s?|master'?s?|diploma|"
    r"certification|licen[cs]ed?|engineer|developer|analyst|designer|specialist|"
    r"coordinator|assistant|associate|manager|director|consultant|administrator|"
    r"technician|nurse|physician|therapist|dental|teacher|educator|accountant|"
    r"auditor|driver|warehouse|freight|cook|chef|server|cashier|sales|marketing|"
    r"recruiter|intern(?:ship)?|salary|compensation|benefits|full[- ]time|"
    r"part[- ]time|remote|hybrid|onsite|team|company|organization|apply|duties|"
    r"tasks?|shifts?|clients?|customers?|patients?|office|operations|projects?|"
    r"department"
    r")\b",
    re.IGNORECASE,
)
_INVALID_JD_MSG = (
    "This does not look like a valid job description. "
    "Paste the role title, responsibilities, and required skills."
)


@dataclass
class GapReport:
    """Result of comparing a CV against a target job description."""

    job_skills: list[str] = field(default_factory=list)
    cv_skills: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    match_score: float = 0.0
    semantic_score: float = 0.0
    skill_score: float = 0.0
    valid_job: bool = True
    validation_message: str = ""


def _taxonomy_path(config: dict[str, Any] | None) -> str | None:
    cfg = config or load_config()
    raw = cfg.get("paths", {}).get("skills_taxonomy")
    return str(resolve_path(str(raw))) if raw else None


def _model_path(config: dict[str, Any] | None) -> Path:
    cfg = config or load_config()
    raw = cfg.get("paths", {}).get("job_fit_model", "models/job_fit/pipeline.joblib")
    return resolve_path(str(raw))


@lru_cache(maxsize=2)
def _load_cached_bundle(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return joblib.load(path)


def _lexical_fallback_score(cv_text: str, job_text: str, skill_ratio: float, has_job_skills: bool) -> tuple[float, float]:
    """Compute a deterministic TF-IDF cosine + skill-coverage fallback when no trained bundle exists."""
    docs = [normalize_text(cv_text), normalize_text(job_text)]
    if not docs[0] or not docs[1]:
        return 0.0, 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    try:
        mat = vec.fit_transform(docs)
    except ValueError:
        return (skill_ratio if has_job_skills else 0.0), 0.0
    raw_cos = float(np.clip((mat[0] @ mat[1].T).toarray()[0, 0], 0.0, 1.0))
    scaled_sem = float(np.clip((raw_cos - 0.04) / 0.56, 0.0, 1.0))
    combined = (0.55 * skill_ratio + 0.45 * scaled_sem) if has_job_skills else scaled_sem
    return combined, scaled_sem


def validate_job_description(
    job_text: str,
    *,
    job_skills: list[str] | None = None,
    vectorizer: Any = None,
    config: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Reject empty, gibberish, repeated, or non-job text before running Job Fit inference."""
    ml_cfg = (config or {}).get("ml", {})
    min_chars = int(ml_cfg.get("min_jd_chars", DEFAULT_MIN_JD_CHARS))
    min_words = int(ml_cfg.get("min_jd_words", 4))
    min_unique = int(ml_cfg.get("min_jd_unique_words", 3))
    min_alpha_ratio = float(ml_cfg.get("min_jd_alpha_ratio", 0.55))
    min_known_terms = int(ml_cfg.get("min_jd_known_terms", 3))
    min_vocab_ratio = float(ml_cfg.get("min_jd_vocab_ratio", 0.30))
    min_signal_hits = int(ml_cfg.get("min_jd_signal_hits", 2))

    raw = (job_text or "").strip()
    if len(raw) < min_chars:
        return False, f"Paste a fuller job description (at least {min_chars} characters)."

    alpha_words = _ALPHA_WORD_RE.findall(raw)
    unique_words = {word.lower() for word in alpha_words}
    non_space = re.sub(r"\s+", "", raw)
    alpha_ratio = sum(ch.isalpha() for ch in non_space) / max(1, len(non_space))
    if len(alpha_words) < min_words or len(unique_words) < min_unique or alpha_ratio < min_alpha_ratio:
        return False, _INVALID_JD_MSG

    if job_skills:
        return True, ""

    if vectorizer is not None:
        known_terms = int(vectorizer.transform([normalize_text(raw)]).nnz)
        if known_terms < min_known_terms or (known_terms / max(1, len(unique_words))) < min_vocab_ratio:
            return False, _INVALID_JD_MSG

    signal_hits = len({match.group(0).lower() for match in _JD_SIGNAL_RE.finditer(raw)})
    if signal_hits < min_signal_hits:
        return False, _INVALID_JD_MSG
    return True, ""


def analyze_job_fit(
    cv_text: str,
    job_text: str,
    *,
    config: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
) -> GapReport:
    """Score CV-to-job compatibility using the trained pairwise ML model and canonical skill taxonomy."""
    cfg = config or load_config()
    tax_path = _taxonomy_path(cfg)

    job_skills = extract_skills(job_text, tax_path)
    cv_skills = extract_skills(cv_text, tax_path)
    if not (cv_text or "").strip() or not (job_text or "").strip():
        return GapReport(
            job_skills=job_skills,
            cv_skills=cv_skills,
            present=[],
            missing=list(job_skills),
            match_score=0.0,
            semantic_score=0.0,
            skill_score=0.0,
        )

    active_bundle = bundle if bundle is not None else _load_cached_bundle(str(_model_path(cfg)))
    vectorizer = getattr(active_bundle["extractor"], "w11", None) if active_bundle is not None else None
    is_valid, reason = validate_job_description(
        job_text,
        job_skills=job_skills,
        vectorizer=vectorizer,
        config=cfg,
    )
    if not is_valid:
        return GapReport(
            job_skills=job_skills,
            cv_skills=cv_skills,
            valid_job=False,
            validation_message=reason,
        )

    cv_set = set(cv_skills)
    present = [skill for skill in job_skills if skill in cv_set]
    missing = [skill for skill in job_skills if skill not in cv_set]
    skill_ratio = (len(present) / len(job_skills)) if job_skills else 0.0

    if active_bundle is not None:
        extractor = active_bundle["extractor"]
        scalars, full = extractor.transform_single(cv_text, job_text, taxonomy_path=tax_path)
        prob = float(score_bundle(active_bundle, scalars, full)[0])
        semantic = float(np.clip(scalars[0, 4], 0.0, 1.0))
    else:
        prob, semantic = _lexical_fallback_score(cv_text, job_text, skill_ratio, bool(job_skills))

    return GapReport(
        job_skills=job_skills,
        cv_skills=cv_skills,
        present=present,
        missing=missing,
        match_score=round(prob * 100.0, 1),
        semantic_score=round(semantic * 100.0, 1),
        skill_score=round(skill_ratio * 100.0, 1),
    )


def _llm_role_skills(target_role: str, provider: LLMProvider, limit: int) -> list[str]:
    system = (
        "You are a career advisor. Return a concise list of the most important skills "
        "commonly expected for the requested job title. Use short canonical skill names."
    )
    user = f"Target role: {target_role}\nReturn up to {limit + 4} relevant skills."
    result = provider.complete_json(system, user, _ROLE_SKILLS_SCHEMA)
    raw = (result.payload or {}).get("skills") or []
    return [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]


def _role_similarities(target_role: str, profiles: list[dict[str, Any]]) -> list[tuple[float, dict[str, Any]]]:
    role_folded = target_role.strip().casefold()
    role_docs = [", ".join([p["title"], *(p.get("aliases") or [])]) for p in profiles]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    mat = vec.fit_transform([target_role, *role_docs])
    cos_scores = (mat[0] @ mat[1:].T).toarray().ravel()

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, profile in enumerate(profiles):
        names = [profile["title"], *(profile.get("aliases") or [])]
        exact = any(role_folded == name.casefold() for name in names)
        score = 1.0 if exact else float(np.clip(cos_scores[idx], 0.0, 1.0))
        scored.append((score, profile))
    return sorted(scored, key=lambda pair: -pair[0])


def suggest_role_skills(
    target_role: str,
    owned_skills: set[str],
    *,
    config: dict[str, Any] | None = None,
    llm_provider: LLMProvider | None = None,
    limit: int = 10,
) -> tuple[list[str], str]:
    """Recommend unowned skills via local taxonomy role matching, with optional LLM fallback for niche roles."""
    cfg = config or load_config()
    ml_cfg = cfg.get("ml", {})
    tax_path = _taxonomy_path(cfg)
    owned_canonical = {
        canonicalize_skill(skill, tax_path).casefold()
        for skill in owned_skills
        if skill and skill.strip()
    }

    profiles = role_profiles(tax_path)
    scored_roles = _role_similarities(target_role, profiles) if profiles else []
    best_score = scored_roles[0][0] if scored_roles else 0.0
    threshold = float(ml_cfg.get("role_match_threshold", 0.25))

    if best_score < threshold and llm_provider is not None:
        ai_skills = _llm_role_skills(target_role, llm_provider, limit)
        filtered: list[str] = []
        for skill in ai_skills:
            canon = canonicalize_skill(skill, tax_path)
            if canon and canon.casefold() not in owned_canonical and canon not in filtered:
                filtered.append(canon)
        return filtered[:limit], "ai"

    skill_weights: dict[str, float] = {}
    for similarity, profile in scored_roles[:3]:
        if similarity < best_score * 0.85:
            continue
        for rank, skill in enumerate(profile.get("skills", [])):
            if skill.casefold() in owned_canonical:
                continue
            weight = similarity * (1.0 - rank * 0.03)
            skill_weights[skill] = skill_weights.get(skill, 0.0) + max(weight, 0.05)

    ranked = [
        name for name, _ in sorted(skill_weights.items(), key=lambda pair: (-pair[1], pair[0]))
    ]
    return ranked[:limit], "local"
