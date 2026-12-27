"""Unit tests for text cleaning, skill taxonomy, pairwise features, Job Fit, and role skill suggestions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler

from cv_builder.ml.features import PairwiseFeatureExtractor, SCALAR_COUNT, bounded_scale, damped_l2_norm
from cv_builder.ml.job_fit import analyze_job_fit, suggest_role_skills
from cv_builder.ml.taxonomy import canonicalize_skill, extract_skills
from cv_builder.ml.text_clean import extract_jd_core, normalize_text


def test_normalize_text_splits_glued_words_and_preserves_tech_terms():
    raw = "SummaryHighly motivated\u200b engineer using JavaScript,PostgreSQL, and FastAPI2024."
    cleaned = normalize_text(raw)

    assert "Summary Highly" in cleaned
    assert "JavaScript" in cleaned
    assert "PostgreSQL" in cleaned
    assert "FastAPI" in cleaned
    assert "\u200b" not in cleaned


def test_extract_jd_core_strips_eeo_boilerplate():
    jd = (
        "Senior Data Engineer building Python, SQL, Apache Spark, and AWS pipelines for analytics workloads. "
        "We are an Equal Opportunity Employer without regard to race, disability status, or protected veteran status."
    )
    core = extract_jd_core(jd)

    assert "Apache Spark" in core
    assert "Equal Opportunity Employer" not in core


def test_taxonomy_normalizes_aliases_and_respects_boundaries():
    text = "Built k8s clusters with Postgres, JS, CI/CD, C++, and React. Working in Cloud."
    skills = extract_skills(text)

    assert "Kubernetes" in skills
    assert "PostgreSQL" in skills
    assert "JavaScript" in skills
    assert "CI/CD" in skills
    assert "C++" in skills
    assert "React" in skills
    assert "R" not in skills
    assert "Go" not in skills
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("k8s") == "Kubernetes"


def test_damped_norm_and_bounded_scale_prevent_ood_explosion():
    tiny = np.array([[1e-4, 0.0, 0.0]], dtype=np.float32)
    normed = damped_l2_norm(tiny, eps=0.08)
    assert float(np.linalg.norm(normed[0])) < 0.01

    rng = np.random.default_rng(42)
    train_x = rng.normal(size=(40, SCALAR_COUNT + 4)).astype(np.float32)
    scaler = StandardScaler().fit(train_x)
    extreme = np.full((1, SCALAR_COUNT + 4), 500.0, dtype=np.float32)
    bounded = bounded_scale(scaler, extreme, z_clip_scale=3.5, scalar_boost=1.8)

    assert float(bounded[0, 0]) <= 3.5 * 1.8 + 1e-4
    assert float(bounded[0, SCALAR_COUNT]) <= 3.5 + 1e-4


def test_pairwise_feature_extractor_fits_and_transforms_single_pair():
    resumes = [
        "Senior Data Engineer skilled in Python, SQL, Spark, Airflow, AWS, Docker, and Snowflake.",
        "Certified Public Accountant skilled in GAAP, general ledger, tax compliance, QuickBooks, and Excel.",
        "Frontend Engineer building web apps with React, TypeScript, Next.js, Tailwind CSS, and Jest.",
        "DevOps Engineer managing Kubernetes, Terraform, Docker, Linux, AWS, and CI/CD pipelines.",
    ]
    jds = [
        "Hiring Data Engineer with Python, SQL, Apache Spark, Airflow, and AWS experience.",
        "Hiring Senior Accountant with CPA, GAAP, general ledger, and QuickBooks experience.",
        "Hiring Frontend Developer with React, TypeScript, CSS, and automated testing experience.",
        "Hiring Site Reliability Engineer with Kubernetes, Terraform, AWS, and Linux skills.",
    ]
    ext = PairwiseFeatureExtractor(
        word_max_features=500,
        unigram_max_features=500,
        char_max_features=500,
        char_min_df=2,
        svd_word_components=4,
        svd_char_components=4,
        seed=42,
    ).fit(resumes, jds)

    scalars, full = ext.transform_single(resumes[0], jds[0])
    assert scalars.shape == (1, SCALAR_COUNT)
    assert full.shape[0] == 1
    assert full.shape[1] > SCALAR_COUNT
    assert np.all(np.isfinite(full))


def test_analyze_job_fit_empty_inputs_return_zero():
    empty_cv = analyze_job_fit("", "Looking for Python SQL Docker engineer")
    empty_jd = analyze_job_fit("Python SQL Docker engineer", "   ")
    assert empty_cv.match_score == 0.0
    assert empty_jd.match_score == 0.0


def test_analyze_job_fit_lexical_fallback_separates_strong_and_weak_matches(tmp_path):
    cfg = {"paths": {"job_fit_model": str(tmp_path / "missing_model.joblib")}}
    job_desc = "Looking for a Data Engineer skilled in Python, SQL, Spark, Airflow, Docker, and AWS."
    strong_cv = "Data Engineer experienced with Python, SQL, PySpark, Airflow, Docker, and Amazon Web Services."
    weak_cv = "Executive pastry chef focused on French baking, sourdough, catering, and kitchen safety."

    strong = analyze_job_fit(strong_cv, job_desc, config=cfg)
    weak = analyze_job_fit(weak_cv, job_desc, config=cfg)

    assert strong.match_score > weak.match_score + 40
    assert "Apache Spark" in strong.present
    assert "AWS" in strong.present
    assert strong.missing == []
    assert "Python" in weak.missing
    assert "SQL" in weak.missing


def test_analyze_job_fit_uses_injected_bundle():
    class _StubExtractor:
        def transform_single(self, _cv: str, _jd: str, *, taxonomy_path=None):
            scalars = np.full((1, SCALAR_COUNT), 0.75, dtype=np.float32)
            full = np.full((1, SCALAR_COUNT + 2), 0.75, dtype=np.float32)
            return scalars, full

    class _StubClf:
        def __init__(self, prob: float) -> None:
            self._prob = prob

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.tile([1.0 - self._prob, self._prob], (len(x), 1))

    scaler = StandardScaler().fit(np.zeros((2, SCALAR_COUNT + 2), dtype=np.float32))
    bundle = {
        "extractor": _StubExtractor(),
        "scaler": scaler,
        "mlps": [_StubClf(0.85)],
        "hgb": _StubClf(0.80),
        "calibrator": _StubClf(0.83),
    }
    report = analyze_job_fit(
        "Python SQL Docker developer",
        "Seeking a Python, SQL, and Docker backend engineer",
        bundle=bundle,
    )

    assert report.match_score == 83.0
    assert report.semantic_score == 75.0
    assert report.skill_score == 100.0
    assert report.missing == []


def test_suggest_role_skills_uses_local_taxonomy_and_excludes_aliases():
    skills, source = suggest_role_skills(
        "Data Engineer",
        {"python", "postgres", "k8s"},
        config={"ml": {"role_match_threshold": 0.25}},
    )

    assert source == "local"
    assert "Python" not in skills
    assert "PostgreSQL" not in skills
    assert "SQL" in skills
    assert "Apache Spark" in skills


def test_suggest_role_skills_falls_back_to_llm_for_niche_roles():
    class _StubLLM:
        def complete_json(self, *_args, **_kwargs):
            return SimpleNamespace(payload={"skills": ["Optics", "MATLAB", "Python"]})

    skills, source = suggest_role_skills(
        "Quantum Photonics Specialist",
        {"python"},
        config={"ml": {"role_match_threshold": 0.95}},
        llm_provider=_StubLLM(),
    )

    assert source == "ai"
    assert skills == ["Optics", "MATLAB"]


def test_analyze_job_fit_rejects_random_gibberish_and_non_job_text():
    from cv_builder.config import load_config

    cfg = load_config()
    cv = "Ayesha Khan Senior Data Engineer 5 years Python SQL Apache Spark AWS Docker PostgreSQL BS CS."
    bad_inputs = [
        "asdfjkl;qwertyuiop zxcvbnm asdfghjkl qwertyuiopzxcvbnm lkjhgfdsa",
        "x" * 60 + "z" * 40,
        "a8f3k9m2p5q7w1e4r6t8y0u2i4o6p8a1s3d5f7g9h0j2k4l6",
        "12345 67890 !@#$% ^&*() 98765 43210 55555 66666 77777",
        "hello " * 15,
        "asdfg hjklz qwert yuiop experience zxcvb mnbvc lkjh gfds apqrs",
        "apple banana orange purple elephant mountain river guitar pencil window",
        "Preheat the oven to 350 degrees. Mix flour, sugar, eggs, butter, and baking powder.",
        "hello world this is a random test sentence with no job details at all here",
    ]
    for gibberish in bad_inputs:
        report = analyze_job_fit(cv, gibberish, config=cfg)
        assert report.valid_job is False, f"Expected rejection for: {gibberish!r}"
        assert report.match_score == 0.0
        assert report.validation_message


def test_analyze_job_fit_accepts_real_short_and_non_tech_jds():
    from cv_builder.config import load_config

    cfg = load_config()
    cv = "Ayesha Khan Senior Data Engineer 5 years Python SQL Apache Spark AWS Docker PostgreSQL BS CS."
    valid_inputs = [
        "Hiring a Licensed Dental Hygienist for patient cleanings, x-rays, and chairside care.",
        "Seeking an experienced Line Cook for dinner prep, grilling, and kitchen sanitation duties.",
        "Need AWS SQL ETL GCP PHP CSS HTML developer for backend systems and cloud services.",
        "Hiring Senior Data Engineer with Python, SQL, Apache Spark, AWS, Docker, PostgreSQL.",
    ]
    for jd in valid_inputs:
        report = analyze_job_fit(cv, jd, config=cfg)
        assert report.valid_job is True, f"Expected acceptance for: {jd!r}"
