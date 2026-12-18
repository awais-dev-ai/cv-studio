"""Full-CV rewrite pipeline with inline summary, validation, repair, and fallback."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from cv_builder.config import load_config, resolve_path
from cv_builder.llm.base import LLMError, LLMProvider, LLMResult, RequestCancelled
from cv_builder.llm.cache import ResponseCache, complete_json
from cv_builder.llm.factory import build_provider
from cv_builder.llm.prompts import (
    repair_messages,
    rewrite_messages,
    summary_messages,
)
from cv_builder.llm.schema import REWRITE_SCHEMA, SUMMARY_SCHEMA, empty_cv
from cv_builder.llm.validate import (
    ValidationReport,
    extract_contact,
    extract_section_text,
    validate_cv,
    validate_summary,
)

MIN_SOURCE_CHARS = 50


BuildCancelled = RequestCancelled


@dataclass
class BuildResult:
    """The improved CV plus provenance shown by the UI and evaluation."""

    cv: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cache_hits(self) -> int:
        """Return the number of provider calls served from cache."""
        return sum(1 for call in self.calls if call.get("cached"))


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise BuildCancelled("CV rewrite cancelled.")


def _emit_stage(
    on_stage: Callable[[str, str], None] | None, stage: str, message: str
) -> None:
    if on_stage is not None:
        on_stage(stage, message)


def build_cv(
    source_text: str,
    target_role: str = "",
    provider: LLMProvider | None = None,
    config: dict[str, Any] | None = None,
    cache: ResponseCache | None = None,
    original_summary: str | None = None,
    on_chunk: Callable[[str], None] | None = None,
    on_stage: Callable[[str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> BuildResult:
    """Rewrite a full CV with an inline summary, repairing or falling back only if needed."""
    source = (source_text or "").strip()
    if len(source) < MIN_SOURCE_CHARS:
        raise ValueError("Paste a fuller CV before improving it.")

    cfg = config or load_config()
    llm_cfg = cfg.get("llm", {})
    if cache is None:
        cache = ResponseCache(
            resolve_path(str(llm_cfg.get("cache_dir", ".cache/llm"))),
            enabled=bool(llm_cfg.get("cache_enabled", True)),
        )
    if provider is None:
        provider = build_provider(cfg)

    if original_summary is None:
        original_summary = extract_section_text(source, "PROFESSIONAL SUMMARY")

    result = BuildResult(cv=empty_cv(), provider=provider.name, model=provider.model)
    _check_cancelled(cancel_event)
    _emit_stage(on_stage, "rewrite", "Rewriting and polishing your CV...")

    system, user = rewrite_messages(source, target_role)
    started = time.perf_counter()
    rewrite = complete_json(
        provider,
        system,
        user,
        REWRITE_SCHEMA,
        cache,
        on_chunk=on_chunk,
        cancel_event=cancel_event,
    )
    result.calls.append(_call_info("rewrite", rewrite, started))
    _check_cancelled(cancel_event)

    payload = rewrite.payload
    report = validate_cv(source, payload)

    if report.needs_repair:
        _emit_stage(on_stage, "repair", "Restoring missing numbers and sections...")
        repair_system, repair_user = repair_messages(source, payload, report.issues())
        started = time.perf_counter()
        repair = complete_json(
            provider,
            repair_system,
            repair_user,
            REWRITE_SCHEMA,
            cache,
            cancel_event=cancel_event,
        )
        result.calls.append(_call_info("repair", repair, started))
        _check_cancelled(cancel_event)
        repaired_report = validate_cv(source, repair.payload)
        if _issue_count(repaired_report) < _issue_count(report):
            payload, report = repair.payload, repaired_report

    if not report.ok:
        raise LLMError("The rewritten CV is invalid: " + "; ".join(report.errors[:3]))

    _emit_stage(on_stage, "verify", "Checking details and accuracy...")
    result.warnings.extend(_validation_warnings(report))
    result.fallbacks.extend(_restore_contact(source, payload))

    inline_summary = str((payload.get("basics") or {}).get("summary", "")).strip()
    inline_ok, inline_reason = validate_summary(inline_summary, source)
    if inline_ok:
        summary = inline_summary
    else:
        _check_cancelled(cancel_event)
        _emit_stage(on_stage, "summary", "Refining your professional summary...")
        summary, fallback, warning = _fallback_summary(
            provider,
            payload,
            source,
            original_summary or "",
            cache,
            result.calls,
            inline_reason,
            cancel_event=cancel_event,
        )
        if fallback:
            result.fallbacks.append("summary kept from your CV")
        if warning:
            result.warnings.append(warning)

    cv = empty_cv()
    cv.update(payload)
    cv["basics"] = {**empty_cv()["basics"], **payload.get("basics", {})}
    cv["basics"]["summary"] = summary
    result.cv = cv
    return result


def _call_info(step: str, result: LLMResult, started: float) -> dict[str, Any]:
    return {
        "step": step,
        "provider": result.provider,
        "model": result.model,
        "cached": result.cached,
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "usage": result.usage,
    }


def _issue_count(report: ValidationReport) -> int:
    return (
        len(report.errors)
        + len(report.missing_numbers)
        + len(report.missing_sections)
    )


def _validation_warnings(report: ValidationReport) -> list[str]:
    warnings: list[str] = []
    if report.missing_numbers:
        warnings.append(
            "Some numbers from your original CV are missing after the rewrite: "
            + ", ".join(report.missing_numbers)
        )
    if report.missing_sections:
        formatted = ", ".join(name.title() for name in report.missing_sections)
        warnings.append(
            f"Some sections from your original CV were not included after the rewrite: {formatted}."
        )
    if report.invented_numbers:
        warnings.append(
            "The rewrite introduced numbers that were not in your original CV: "
            + ", ".join(report.invented_numbers)
        )
    return warnings


def _restore_contact(source: str, payload: dict[str, Any]) -> list[str]:
    basics = payload.setdefault("basics", {})
    restored: list[str] = []
    for field, value in extract_contact(source).items():
        if value and not str(basics.get(field, "")).strip():
            basics[field] = value
            label = "email" if field == "email" else "phone number"
            restored.append(f"{label} restored from your original CV")
    return restored


def _fallback_summary(
    provider: LLMProvider,
    payload: dict[str, Any],
    source: str,
    original_summary: str,
    cache: ResponseCache,
    calls: list[dict[str, Any]],
    extra_rule: str = "",
    cancel_event: threading.Event | None = None,
) -> tuple[str, bool, str]:
    """Run one fallback summary call when the inline rewrite summary fails validation."""
    system, user = summary_messages(payload, original_summary, extra_rule=extra_rule)
    started = time.perf_counter()
    result = complete_json(
        provider, system, user, SUMMARY_SCHEMA, cache, cancel_event=cancel_event
    )
    calls.append(_call_info("summary", result, started))
    summary = str(result.payload.get("summary", "")).strip()
    ok, reason = validate_summary(summary, source)
    if ok:
        return summary, False, ""
    if summary and not original_summary.strip():
        return summary, False, f"Generated summary did not meet the rules ({reason})."
    warning = f"Generated summary was rejected ({reason}); used your original summary."
    return original_summary.strip(), True, warning
