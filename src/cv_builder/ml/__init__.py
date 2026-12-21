"""Local pairwise Job Fit ML pipeline, canonical skill taxonomy, and role skill recommendations."""

from cv_builder.ml.job_fit import GapReport, analyze_job_fit, suggest_role_skills
from cv_builder.ml.taxonomy import canonicalize_skill, extract_skills

__all__ = [
    "GapReport",
    "analyze_job_fit",
    "canonicalize_skill",
    "extract_skills",
    "suggest_role_skills",
]
