"""Preservation and compliance metrics for one rewritten CV."""

from __future__ import annotations

from typing import Any

from cv_builder.llm.validate import (
    extract_contact,
    numbers_in,
    section_coverage,
    source_numbers,
    summary_word_count,
    validate_cv,
    validate_summary,
)
from cv_builder.text import flatten_text


def evaluate_prediction(source_text: str, cv: dict[str, Any]) -> dict[str, Any]:
    """Compare one improved CV with its source and return per-record metrics."""
    basics = dict(cv.get("basics") or {})
    summary = str(basics.pop("summary", "")).strip()
    without_summary = {**cv, "basics": basics}
    report = validate_cv(source_text, cv)
    coverage, missing_sections = section_coverage(source_text, without_summary)
    expected_numbers = source_numbers(source_text)
    output_numbers = numbers_in(flatten_text(without_summary))
    contact_preserved = all(
        not value or str(basics.get(field, "")).strip()
        for field, value in extract_contact(source_text).items()
    )
    return {
        "schema_ok": report.ok,
        "source_number_count": len(expected_numbers),
        "missing_number_count": len(report.missing_numbers),
        "output_number_count": len(output_numbers),
        "invented_number_count": len(report.invented_numbers),
        "contact_preserved": contact_preserved,
        "section_coverage": coverage,
        "missing_sections": missing_sections,
        "summary_present": bool(summary),
        "summary_words": summary_word_count(summary),
        "summary_ok": validate_summary(summary, source_text)[0] if summary else False,
    }


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-record metrics into product-level rates."""
    count = len(records)
    if not count:
        return {
            "records": 0,
            "schema_valid_rate": 0.0,
            "numeric_recall": 0.0,
            "invented_number_rate": 0.0,
            "contact_preservation_rate": 0.0,
            "section_coverage": 0.0,
            "summary_presence_rate": 0.0,
            "summary_compliance_rate": 0.0,
            "average_summary_words": 0.0,
        }
    source_total = sum(record["source_number_count"] for record in records)
    missing_total = sum(record["missing_number_count"] for record in records)
    output_total = sum(record["output_number_count"] for record in records)
    invented_total = sum(record["invented_number_count"] for record in records)
    return {
        "records": count,
        "schema_valid_rate": _mean(records, "schema_ok"),
        "numeric_recall": 1.0 - (missing_total / source_total) if source_total else 1.0,
        "invented_number_rate": invented_total / output_total if output_total else 0.0,
        "contact_preservation_rate": _mean(records, "contact_preserved"),
        "section_coverage": sum(record["section_coverage"] for record in records) / count,
        "summary_presence_rate": _mean(records, "summary_present"),
        "summary_compliance_rate": _mean(records, "summary_ok"),
        "average_summary_words": (
            sum(record["summary_words"] for record in records) / count
        ),
    }


def _mean(records: list[dict[str, Any]], key: str) -> float:
    return sum(1 for record in records if record[key]) / len(records)
