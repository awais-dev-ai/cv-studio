"""Text normalization, JD boilerplate stripping, and structured resume/JD signal parsers."""

from __future__ import annotations

import hashlib
import re

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\xa0\r]+")
_PRESERVE_CAMEL = frozenset({
    "javascript", "typescript", "pytorch", "tensorflow", "fastapi", "postgresql",
    "mysql", "mongodb", "graphql", "bigquery", "powerbi", "devops", "mlops",
    "github", "gitlab", "linkedin", "quickbooks", "autocad", "macos", "numpy",
    "pyspark", "wordpress", "sharepoint", "datadog", "salesforce", "peoplesoft",
    "workday", "hubspot", "servicenow", "netsuite", "vbnet", "aspnet", "nodejs",
    "nextjs", "reactjs", "vuejs", "springboot", "dynamodb", "redshift", "snowflake",
    "opensearch", "elasticsearch", "airflow", "langchain", "opencv", "cybersecurity",
    "swiftui", "uikit", "xcode", "nosql", "tsql", "plsql",
})
_CAMEL_WORD_RE = re.compile(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b")
_CAMEL_SPLIT_RE = re.compile(r"([a-z])([A-Z])")
_PUNCT_GLUE_RE = re.compile(r"([A-Za-z])([,;:])([A-Za-z])")
_DIGIT_GLUE_RE = re.compile(r"(\d)([A-Za-z]{3,})")
_WORD_DIGIT_RE = re.compile(r"([A-Za-z]{3,})(\d{2,4})")
_MULTI_SPACE_RE = re.compile(r"\s+")

_BOILERPLATE_SENT_RE = re.compile(
    r"(equal opportunity employer|without regard to race|reasonable accommodation|"
    r"affirmative action|e-verify|drug[- ]free workplace|background check|"
    r"medical,?\s+dental|401\s*\(?k\)?|paid time off|disability status|"
    r"protected veteran|sexual orientation|gender identity)",
    re.IGNORECASE,
)
_CERT_PATTERNS = (
    re.compile(r"\bcpa\b", re.IGNORECASE),
    re.compile(r"\bcfa\b", re.IGNORECASE),
    re.compile(r"\bcma\b", re.IGNORECASE),
    re.compile(r"\bpmp\b", re.IGNORECASE),
    re.compile(r"\bcissp\b", re.IGNORECASE),
    re.compile(r"\bistqb\b", re.IGNORECASE),
    re.compile(r"\bsix\s*sigma\b", re.IGNORECASE),
    re.compile(r"\bscrum\s*master\b|\bcsm\b", re.IGNORECASE),
    re.compile(r"\baws\s+certified\b", re.IGNORECASE),
    re.compile(r"\bmba\b", re.IGNORECASE),
)
_YEARS_REQ_RE = re.compile(
    r"(?:at\s+least\s+|minimum\s+(?:of\s+)?)?(\d{1,2})\s*(?:\+|-\s*\d{1,2})?\s+years?",
    re.IGNORECASE,
)
_YEAR_4_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")
_SENIORITY_TERMS = (
    (0, re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.IGNORECASE)),
    (1, re.compile(r"\b(junior|entry[- ]level|associate|graduate|fresher)\b", re.IGNORECASE)),
    (3, re.compile(r"\b(senior|sr\.?|experienced)\b", re.IGNORECASE)),
    (4, re.compile(r"\b(lead|staff|principal|architect|tech lead)\b", re.IGNORECASE)),
    (5, re.compile(r"\b(manager|director|head of|vp|vice president|chief)\b", re.IGNORECASE)),
)
_DEGREE_TERMS = (
    (3, re.compile(r"\b(ph\.?d\.?|doctorate)\b", re.IGNORECASE)),
    (2, re.compile(r"\b(master'?s?|m\.?s\.?|m\.?sc\.?|mba|m\.?eng\.?)\b", re.IGNORECASE)),
    (1, re.compile(r"\b(bachelor'?s?|b\.?s\.?|b\.?sc\.?|b\.?tech|b\.?e\.?|b\.?a\.?|undergraduate)\b", re.IGNORECASE)),
)


def normalize_text(text: str) -> str:
    """Clean invisible characters and split glued CamelCase/punctuation while preserving tech names."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub(" ", text)

    def _split_camel(match: re.Match[str]) -> str:
        token = match.group(0)
        return token if token.lower() in _PRESERVE_CAMEL else _CAMEL_SPLIT_RE.sub(r"\1 \2", token)

    cleaned = _CAMEL_WORD_RE.sub(_split_camel, cleaned)
    cleaned = _PUNCT_GLUE_RE.sub(r"\1\2 \3", cleaned)
    cleaned = _DIGIT_GLUE_RE.sub(r"\1 \2", cleaned)
    cleaned = _WORD_DIGIT_RE.sub(r"\1 \2", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def extract_jd_core(normalized_jd: str) -> str:
    """Strip common EEO/benefits boilerplate sentences to focus on role requirements."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", normalized_jd)
    kept = [part for part in parts if part and not _BOILERPLATE_SENT_RE.search(part)]
    core = " ".join(kept).strip()
    return core if len(core) >= 80 else normalized_jd


def text_group_hash(text: str) -> str:
    """Compute a whitespace- and case-insensitive SHA-1 hash for grouped splitting."""
    canonical = " ".join((text or "").split()).lower()
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def extract_years_jd(text: str) -> float:
    """Extract minimum required years of experience from a job description, or -1 if unspecified."""
    matches = [int(m.group(1)) for m in _YEARS_REQ_RE.finditer(text) if 0 < int(m.group(1)) <= 20]
    return float(min(matches)) if matches else -1.0


def extract_years_cv(text: str) -> float:
    """Estimate candidate years of experience from explicit mentions or date span."""
    explicit = [int(m.group(1)) for m in _YEARS_REQ_RE.finditer(text) if 0 < int(m.group(1)) <= 35]
    if explicit:
        return float(max(explicit))
    years = sorted({int(y) for y in _YEAR_4_RE.findall(text)})
    if len(years) >= 2:
        return float(min(35, max(0, years[-1] - years[0])))
    return 0.0


def estimate_seniority(text: str) -> float:
    """Estimate seniority tier (0=intern .. 5=manager/director, default 2=mid) from header text."""
    head = (text or "")[:450]
    for level, pattern in reversed(_SENIORITY_TERMS):
        if pattern.search(head):
            return float(level)
    return 2.0


def extract_degree(text: str) -> int:
    """Return highest education tier found in text (0=none, 1=bachelor, 2=master, 3=doctorate)."""
    for level, pattern in _DEGREE_TERMS:
        if pattern.search(text or ""):
            return level
    return 0


def extract_certs(text: str) -> set[int]:
    """Return indices of recognized professional certifications present in text."""
    return {idx for idx, pattern in enumerate(_CERT_PATTERNS) if pattern.search(text or "")}


def chunk_words(text: str, window: int = 100, stride: int = 60) -> list[str]:
    """Split text into overlapping word windows for local relevance attention pooling."""
    words = text.split()
    if len(words) <= window:
        return [text]
    chunks: list[str] = []
    for pos in range(0, len(words), stride):
        segment = words[pos : pos + window]
        if len(segment) >= 25 or pos == 0:
            chunks.append(" ".join(segment))
        if pos + window >= len(words):
            break
    return chunks
