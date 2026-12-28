"""Tests for the single-call rewrite, repair, inline summary, cancellation, and fallback."""

from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path

import pytest

from cv_builder.llm.cache import ResponseCache
from cv_builder.llm.pipeline import BuildCancelled, build_cv

from conftest import ScriptedProvider, sample_payload

GOOD_SUMMARY = (
    "Senior software engineer with a track record of cutting API latency "
    "by 40 percent and leading small teams."
)


def summary(summary_text: str = GOOD_SUMMARY) -> dict[str, str]:
    """Wrap a summary string in the response payload shape."""
    return {"summary": summary_text}


def test_build_cv_rewrites_inline_summary_in_single_call_and_restores_contact(
    source_text, tmp_path: Path
):
    stages: list[str] = []
    provider = ScriptedProvider([sample_payload()])
    cache = ResponseCache(tmp_path, enabled=False)

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=cache,
        on_stage=lambda stage, _msg: stages.append(stage),
    )

    assert provider.steps == ["rewrite"]
    assert stages == ["rewrite", "verify"]
    assert result.calls[0]["duration_ms"] >= 0
    assert result.cv["basics"]["email"] == "jane@example.com"
    assert result.cv["basics"]["phone"] == "+1 555-0100"
    assert result.cv["basics"]["summary"] == GOOD_SUMMARY
    assert result.cv["work"][0]["highlights"][0] == "Cut API latency by 40 percent."
    assert any("email restored" in fallback for fallback in result.fallbacks)
    assert not any("email restored" in warning for warning in result.warnings)
    assert result.provider == "fake"
    assert result.cache_hits == 0


def test_summary_fallback_runs_once_when_inline_summary_is_missing_or_invalid(
    source_text,
):
    payload = deepcopy(sample_payload())
    payload["basics"]["summary"] = "Engineer."
    stages: list[str] = []
    provider = ScriptedProvider([payload, summary(GOOD_SUMMARY)])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
        on_stage=lambda stage, _msg: stages.append(stage),
    )

    assert provider.steps == ["rewrite", "summary"]
    assert stages == ["rewrite", "verify", "summary"]
    summary_prompt = provider.calls[1]["user"]
    assert "IMPROVED CV JSON" in summary_prompt
    assert "Senior Software Engineer" in summary_prompt
    assert "Software engineer with 8 years of experience" in summary_prompt
    assert "too short" in provider.calls[1]["system"]
    assert result.cv["basics"]["summary"] == GOOD_SUMMARY


def test_repair_runs_once_when_numbers_are_missing(source_text):
    broken = deepcopy(sample_payload())
    broken["work"][0]["highlights"] = ["Led a team of 5 engineers."]
    stages: list[str] = []
    provider = ScriptedProvider([broken, sample_payload()])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
        on_stage=lambda stage, _msg: stages.append(stage),
    )

    assert provider.steps == ["rewrite", "repair"]
    assert stages == ["rewrite", "repair", "verify"]
    assert "40 percent" in " ".join(result.cv["work"][0]["highlights"])
    assert not any("missing" in warning.lower() for warning in result.warnings)


def test_repair_is_skipped_when_it_does_not_help(source_text):
    broken = deepcopy(sample_payload())
    broken["work"][0]["highlights"] = ["Led a team of 5 engineers."]
    provider = ScriptedProvider([broken, broken])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
    )

    assert provider.steps == ["rewrite", "repair"]
    assert any("missing" in warning.lower() for warning in result.warnings)
    assert any("40" in warning for warning in result.warnings)


def test_summary_falls_back_to_the_original_without_extra_retry(source_text):
    payload = deepcopy(sample_payload())
    payload["basics"]["summary"] = ""
    provider = ScriptedProvider([payload, summary("Also short.")])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
    )

    assert provider.steps == ["rewrite", "summary"]
    assert result.cv["basics"]["summary"].startswith("Software engineer with 8 years")
    assert "summary kept from your CV" in result.fallbacks
    assert any("rejected" in warning for warning in result.warnings)


def test_invented_numbers_are_reported_but_do_not_trigger_repair(source_text):
    payload = deepcopy(sample_payload())
    payload["work"][1]["highlights"].append("Saved $900,000 annually.")
    provider = ScriptedProvider([payload])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
    )

    assert provider.steps == ["rewrite"]
    assert any("introduced numbers" in warning for warning in result.warnings)


def test_inline_summary_years_from_source_summary_do_not_trigger_warning(source_text):
    payload = deepcopy(sample_payload())
    payload["basics"]["summary"] = (
        "Senior software engineer with 8 years of experience building scalable Python services."
    )
    provider = ScriptedProvider([payload])

    result = build_cv(
        source_text,
        provider=provider,
        config={},
        cache=ResponseCache(Path("."), enabled=False),
    )

    assert not any("introduced numbers" in warning for warning in result.warnings)
    assert result.cv["basics"]["summary"].startswith("Senior software engineer with 8 years")


def test_cancel_event_stops_build_before_provider_call(source_text):
    event = threading.Event()
    event.set()
    provider = ScriptedProvider([sample_payload()])

    with pytest.raises(BuildCancelled):
        build_cv(
            source_text,
            provider=provider,
            config={},
            cache=ResponseCache(Path("."), enabled=False),
            cancel_event=event,
        )

    assert provider.calls == []


def test_cache_serves_the_second_identical_build(source_text, tmp_path: Path):
    provider = ScriptedProvider([sample_payload(), sample_payload()])
    cache = ResponseCache(tmp_path / "llm", enabled=True)

    first = build_cv(source_text, provider=provider, config={}, cache=cache)
    second = build_cv(source_text, provider=provider, config={}, cache=cache)

    assert first.cache_hits == 0
    assert second.cache_hits == 1
    assert len(provider.calls) == 1


def test_short_source_is_rejected():
    with pytest.raises(ValueError, match="fuller CV"):
        build_cv("too short", provider=ScriptedProvider([]), config={})
