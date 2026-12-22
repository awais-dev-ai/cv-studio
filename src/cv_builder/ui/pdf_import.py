"""Safe, size- and page-bounded PDF text extraction for CV import."""

from __future__ import annotations

import io
import re
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from cv_builder.llm.pipeline import MIN_SOURCE_CHARS
from cv_builder.text import sanitize_text

DEFAULT_MAX_PDF_MB = 5
DEFAULT_MAX_PDF_PAGES = 15
_EXCESS_BLANKS_RE = re.compile(r"\n{3,}")


def max_pdf_bytes(config: dict[str, Any] | None = None) -> int:
    """Return the configured maximum PDF upload size in bytes."""
    raw_mb = (config or {}).get("import", {}).get("max_pdf_mb", DEFAULT_MAX_PDF_MB)
    return max(1, int(raw_mb)) * 1024 * 1024


def max_pdf_pages(config: dict[str, Any] | None = None) -> int:
    """Return the configured maximum PDF page count."""
    raw_pages = (config or {}).get("import", {}).get("max_pdf_pages", DEFAULT_MAX_PDF_PAGES)
    return max(1, int(raw_pages))


def _clean_page_text(raw: str) -> str:
    """Strip control characters per line while keeping layout line breaks."""
    lines = [sanitize_text(line) for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return _EXCESS_BLANKS_RE.sub("\n\n", "\n".join(lines)).strip()


def extract_pdf_text(data: bytes, config: dict[str, Any] | None = None) -> str:
    """Validate and extract selectable text from a PDF CV. Raises ValueError with safe messages."""
    if not data:
        raise ValueError("Please choose a PDF file to upload.")

    limit_bytes = max_pdf_bytes(config)
    limit_mb = limit_bytes // (1024 * 1024)
    if len(data) > limit_bytes:
        raise ValueError(f"PDF file is too large. Upload a CV under {limit_mb} MB.")

    if not data.startswith(b"%PDF-"):
        raise ValueError("That file is not a valid PDF. Upload a .pdf file.")

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except (PdfReadError, ValueError, OSError) as error:
        raise ValueError(
            "Could not read that PDF. It may be corrupted — export it again or paste your CV text."
        ) from error

    if reader.is_encrypted:
        raise ValueError(
            "This PDF is password-protected. Remove the password or paste your CV text."
        )

    limit_pages = max_pdf_pages(config)
    if len(reader.pages) > limit_pages:
        raise ValueError(
            f"This PDF has too many pages. Upload a CV with {limit_pages} pages or fewer."
        )

    pages: list[str] = []
    try:
        for page in reader.pages:
            cleaned = _clean_page_text(page.extract_text() or "")
            if cleaned:
                pages.append(cleaned)
    except (PdfReadError, ValueError, OSError) as error:
        raise ValueError(
            "Could not read that PDF. It may be corrupted — export it again or paste your CV text."
        ) from error

    text = "\n\n".join(pages).strip()
    if len(text) < MIN_SOURCE_CHARS:
        raise ValueError(
            "No selectable text was found in this PDF (it may be a scanned image). "
            "Export a text-based PDF or paste your CV text."
        )
    return text
