"""Action handlers for CV building, sample loading, and hybrid Job Fit analysis."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable, MutableMapping

from cv_builder.config import ROOT_DIR
from cv_builder.llm import factory, pipeline
from cv_builder.llm.base import sanitize_log_detail
from cv_builder.llm.pipeline import BuildCancelled, BuildResult, MIN_SOURCE_CHARS
from cv_builder.ml.job_fit import DEFAULT_MIN_JD_CHARS, analyze_job_fit
from cv_builder.ui.actions import apply_validated_edit
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.state import apply_build_result, cv_to_text, set_notice, set_source_text

EXAMPLES_DIR = ROOT_DIR / "data" / "examples"
_EXAMPLE_FILES = {"load_sample": "sample_cv.txt", "load_template": "template_cv.txt"}
MIN_JOB_CHARS = DEFAULT_MIN_JD_CHARS
_LOG = logging.getLogger("cv_builder.build")


def _load_example(action: str, state: MutableMapping[str, Any]) -> None:
    try:
        text = (EXAMPLES_DIR / _EXAMPLE_FILES[action]).read_text(encoding="utf-8")
    except OSError as error:
        set_notice(state, user_facing_error(error, "sample"), "error")
        return
    set_source_text(state, text)
    state["build_error"] = ""


def prepare_build(
    state: MutableMapping[str, Any], payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate and snapshot build inputs under session lock so LLM work runs unlocked."""
    source = str(payload.get("source_text", ""))
    state["source_text"] = source
    state["build_error"] = ""
    if len(source.strip()) < MIN_SOURCE_CHARS:
        state["build_error"] = (
            f"Paste your CV text first (at least {MIN_SOURCE_CHARS} characters), "
            "upload a PDF, or click Load sample."
        )
        return None
    name = str(state["llm_provider"])
    return {
        "source": source,
        "target_role": str(payload.get("target_role", "")),
        "cv_rev": int(state.get("cv_rev", 0)),
        "provider": name,
        "api_key": str(state.get(f"{name}_api_key", "")),
        "model": str(state.get(f"{name}_model", "")),
    }


def execute_build(
    snapshot: dict[str, Any],
    config: dict[str, Any],
    on_chunk: Callable[[str], None] | None = None,
    on_stage: Callable[[str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[BuildResult | None, str, bool]:
    """Run the CV rewrite pipeline without holding the session lock."""
    started = time.perf_counter()
    try:
        provider = factory.build_provider(
            config,
            snapshot["provider"],
            api_key_override=snapshot["api_key"],
            model_override=snapshot["model"],
        )
        kwargs: dict[str, Any] = {
            "target_role": snapshot["target_role"],
            "provider": provider,
            "config": config,
            "on_chunk": on_chunk,
        }
        if on_stage is not None:
            kwargs["on_stage"] = on_stage
        if cancel_event is not None:
            kwargs["cancel_event"] = cancel_event
        result = pipeline.build_cv(snapshot["source"], **kwargs)
    except BuildCancelled:
        _LOG.info(
            "action=build_cv provider=%s total_ms=%d cancelled=true",
            snapshot["provider"],
            int((time.perf_counter() - started) * 1000),
        )
        return None, "", True
    except Exception as error:  # noqa: BLE001 - report clean message to UI
        _LOG.info(
            "action=build_cv provider=%s total_ms=%d failed=true err=%s reason=%s",
            snapshot["provider"],
            int((time.perf_counter() - started) * 1000),
            type(error).__name__,
            sanitize_log_detail(user_facing_error(error, "build")),
        )
        return None, user_facing_error(error, "build"), False

    step_summary = ",".join(
        f"{call.get('step')}:{call.get('duration_ms', 0)}ms{'(c)' if call.get('cached') else ''}"
        for call in result.calls
    )
    _LOG.info(
        "action=build_cv provider=%s model=%s total_ms=%d cache_hits=%d steps=%s",
        result.provider,
        result.model,
        int((time.perf_counter() - started) * 1000),
        result.cache_hits,
        step_summary or "none",
    )
    return result, "", False


def apply_build(
    state: MutableMapping[str, Any],
    snapshot: dict[str, Any],
    result: BuildResult | None,
    error_msg: str,
    cancelled: bool = False,
) -> None:
    """Commit build results under lock unless cancelled, logged out, or superseded."""
    if cancelled or not state.get("user") or int(state.get("cv_rev", 0)) != snapshot["cv_rev"]:
        return
    if error_msg:
        state["build_error"] = error_msg
        return
    if result is None:
        return
    state["target_role"] = snapshot["target_role"]
    apply_build_result(state, result)


def _build(
    state: MutableMapping[str, Any],
    payload: dict[str, Any],
    config: dict[str, Any],
    on_chunk: Callable[[str], None] | None = None,
) -> None:
    snapshot = prepare_build(state, payload)
    if snapshot is None:
        return
    result, error_msg, cancelled = execute_build(snapshot, config, on_chunk=on_chunk)
    apply_build(state, snapshot, result, error_msg, cancelled=cancelled)


def _analyze_gap(state: MutableMapping[str, Any], payload: dict[str, Any], config: dict[str, Any]) -> None:
    state["job_error"] = ""
    if isinstance(payload.get("cv_update"), dict):
        apply_validated_edit(payload["cv_update"], state)
    if isinstance(payload.get("source_text"), str) and payload["source_text"].strip():
        state["source_text"] = payload["source_text"]
    description = str(payload.get("job_description", "")).strip()
    cv_text = cv_to_text(state["cv"]) if state.get("cv") else str(state.get("source_text", ""))
    min_job_chars = int(config.get("ml", {}).get("min_jd_chars", MIN_JOB_CHARS))
    if len(description) < min_job_chars:
        state["gap"] = None
        state["job_error"] = f"Paste a fuller job description (at least {min_job_chars} characters)."
        return
    if len(cv_text.strip()) < min_job_chars:
        state["job_error"] = "Add or paste your CV in Import or Editor before analyzing job fit."
        return
    try:
        report = analyze_job_fit(cv_text, description, config=config)
    except Exception as error:
        state["job_error"] = user_facing_error(error, "gap")
        return
    if not report.valid_job:
        state["gap"] = None
        state["job_error"] = report.validation_message
        return
    state["gap"] = report


def handle_build_action(
    action: str,
    payload: dict[str, Any],
    state: MutableMapping[str, Any],
    config: dict[str, Any],
    on_chunk: Callable[[str], None] | None = None,
) -> bool:
    """Process example loading, CV building, and job-fit analysis."""
    if action in _EXAMPLE_FILES:
        _load_example(action, state)
    elif action == "build_cv":
        _build(state, payload, config, on_chunk=on_chunk)
    elif action == "analyze_gap":
        _analyze_gap(state, payload, config)
    else:
        return False
    return True


def start_build_sse(
    snapshot: dict[str, Any] | None,
    early_state: dict[str, Any] | None,
    state: MutableMapping[str, Any],
    lock: threading.Lock,
    config: dict[str, Any],
    serialize_state: Callable[[], dict[str, Any]],
) -> tuple[queue.Queue[dict[str, Any]], threading.Event]:
    """Start an unlocked background build worker pushing SSE event dicts."""
    events: queue.Queue[dict[str, Any]] = queue.Queue()
    cancel_event = threading.Event()
    if snapshot is None:
        early = early_state or {}
        events.put({"done": True, "error": early.get("build_error", ""), "state": early})
        return events, cancel_event

    def _emit(event: dict[str, Any]) -> None:
        if not cancel_event.is_set():
            events.put(event)

    def _worker() -> None:
        result, error_msg, cancelled = execute_build(
            snapshot,
            config,
            on_chunk=lambda chunk: _emit({"chunk": chunk}),
            on_stage=lambda stage, msg: _emit({"stage": stage, "message": msg}),
            cancel_event=cancel_event,
        )
        if cancelled or cancel_event.is_set():
            return
        with lock:
            apply_build(state, snapshot, result, error_msg, cancelled=cancelled)
            body = serialize_state()
        _emit({"done": True, "error": body.get("build_error", ""), "state": body})

    threading.Thread(target=_worker, daemon=True).start()
    return events, cancel_event
