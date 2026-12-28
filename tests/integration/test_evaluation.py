"""Tests for evaluation metrics and the evaluation runner."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from cv_builder.evaluation.metrics import aggregate_metrics, evaluate_prediction
from cv_builder.evaluation.runner import run_evaluation

from conftest import ScriptedProvider, SAMPLE_SOURCE, sample_payload

GOOD_SUMMARY = (
    "Senior software engineer who cut API latency by 40 percent and led "
    "a small team of 5 engineers."
)


def scorable_cv() -> dict:
    """Return a rewrite with contact and summary filled in."""
    cv = deepcopy(sample_payload())
    cv["basics"]["email"] = "jane@example.com"
    cv["basics"]["phone"] = "+1 555-0100"
    cv["basics"]["summary"] = GOOD_SUMMARY
    return cv


def test_evaluate_prediction_reports_preservation():
    metrics = evaluate_prediction(SAMPLE_SOURCE, scorable_cv())

    assert metrics["schema_ok"]
    assert metrics["contact_preserved"]
    assert metrics["section_coverage"] == 1.0
    assert metrics["missing_number_count"] == 0
    assert metrics["invented_number_count"] == 0
    assert metrics["summary_ok"]


def test_evaluate_prediction_counts_losses():
    cv = scorable_cv()
    cv["work"][0]["highlights"] = ["Led a team of 5 engineers."]
    cv["basics"]["summary"] = "Engineer."

    metrics = evaluate_prediction(SAMPLE_SOURCE, cv)

    assert metrics["missing_number_count"] >= 1
    assert metrics["summary_ok"] is False


def test_summary_numbers_are_checked_against_the_full_source():
    cv = scorable_cv()
    cv["basics"]["summary"] = (
        "Engineer with 8 years of experience leading small teams."
    )

    metrics = evaluate_prediction(SAMPLE_SOURCE, cv)

    assert metrics["invented_number_count"] == 0
    assert metrics["summary_ok"]


def test_aggregate_metrics_combines_records():
    good = evaluate_prediction(SAMPLE_SOURCE, scorable_cv())
    bad = evaluate_prediction(SAMPLE_SOURCE, {})
    bad["source_number_count"] = 10

    report = aggregate_metrics([good, good, bad])

    assert report["records"] == 3
    assert report["schema_valid_rate"] == 2 / 3
    assert report["contact_preservation_rate"] == 2 / 3
    assert 0.0 <= report["numeric_recall"] <= 1.0


def test_aggregate_metrics_handles_empty_input():
    report = aggregate_metrics([])

    assert report["records"] == 0
    assert report["schema_valid_rate"] == 0.0


def test_runner_writes_metrics_and_predictions(tmp_path: Path):
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        json.dumps({"id": "cv-000", "text": SAMPLE_SOURCE}) + "\n", encoding="utf-8"
    )
    config = {
        "paths": {
            "eval_sample": str(sample),
            "reports_dir": str(tmp_path / "reports"),
            "cache_dir": str(tmp_path / "cache"),
        },
        "llm": {"cache_enabled": False},
        "eval": {"max_error_rate": 0.5},
    }
    provider = ScriptedProvider([sample_payload()])

    report = run_evaluation(
        limit=1, use_cache=False, config=config, provider=provider
    )

    assert report["records"] == 1
    assert report["successful_records"] == 1
    assert report["schema_valid_rate"] == 1.0
    assert report["provider"] == "fake"

    metrics_path = tmp_path / "reports" / "eval_metrics.json"
    predictions_path = tmp_path / "reports" / "eval_predictions.jsonl"
    assert json.loads(metrics_path.read_text("utf-8"))["records"] == 1
    assert json.loads(predictions_path.read_text("utf-8"))["id"] == "cv-000"


def test_runner_records_failures(tmp_path: Path):
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        json.dumps({"id": "cv-000", "text": SAMPLE_SOURCE}) + "\n", encoding="utf-8"
    )
    config = {
        "paths": {
            "eval_sample": str(sample),
            "reports_dir": str(tmp_path / "reports"),
            "cache_dir": str(tmp_path / "cache"),
        },
        "llm": {"cache_enabled": False},
    }

    report = run_evaluation(limit=1, use_cache=False, config=config, provider=ScriptedProvider([]))

    assert report["errors"] == 1
    assert report["error_rate"] == 1.0
    assert report["successful_records"] == 0
