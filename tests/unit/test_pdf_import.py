"""Unit tests for safe PDF CV text extraction and validation."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from cv_builder.ui.pdf_import import extract_pdf_text


def _make_pdf(pages: list[str], *, password: str | None = None) -> bytes:
    """Build a valid in-memory PDF with one Helvetica text stream per page."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        lines = escaped.split("\n")
        commands = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
        for idx, line in enumerate(lines):
            commands.append(f"({line}) Tj" if idx == 0 else f"T* ({line}) Tj")
        commands.append("ET")
        stream_bytes = "\n".join(commands).encode("latin-1")

        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        content = DecodedStreamObject()
        content.set_data(stream_bytes)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = writer._add_object(content)

    if password:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extracts_multiline_and_multipage_pdf():
    pdf = _make_pdf(
        [
            "Ayesha Khan\nSenior Data Engineer\nPython SQL Apache Spark AWS Docker",
            "Education\nBS Computer Science, FAST-NUCES, 2018 - 2022",
        ]
    )
    text = extract_pdf_text(pdf)
    assert "Ayesha Khan" in text
    assert "Senior Data Engineer" in text
    assert "Education" in text
    assert text.index("Ayesha Khan") < text.index("Education")


def test_rejects_empty_and_non_pdf_bytes():
    with pytest.raises(ValueError, match="choose a PDF"):
        extract_pdf_text(b"")
    with pytest.raises(ValueError, match="not a valid PDF"):
        extract_pdf_text(b"Plain text resume renamed to pdf")


def test_rejects_oversized_pdf():
    cfg = {"import": {"max_pdf_mb": 1}}
    with pytest.raises(ValueError, match="too large"):
        extract_pdf_text(b"%PDF-" + b"0" * (1024 * 1024 + 10), config=cfg)


def test_rejects_corrupted_pdf():
    with pytest.raises(ValueError, match="corrupted"):
        extract_pdf_text(b"%PDF-1.7\nnot-a-valid-xref-table-at-all")


def test_rejects_encrypted_pdf():
    pdf = _make_pdf(
        ["Ayesha Khan Data Engineer with 6 years of Python and SQL experience."],
        password="secret",
    )
    with pytest.raises(ValueError, match="password-protected"):
        extract_pdf_text(pdf)


def test_rejects_too_many_pages():
    pdf = _make_pdf(["Page content long enough to pass checks."] * 16)
    with pytest.raises(ValueError, match="too many pages"):
        extract_pdf_text(pdf)


def test_rejects_blank_or_scanned_pdf():
    pdf = _make_pdf(["Hi"])
    with pytest.raises(ValueError, match="No selectable text"):
        extract_pdf_text(pdf)
