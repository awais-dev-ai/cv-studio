"""FastAPI web server hosting the CV Studio REST API, SSE build stream, and static UI."""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from cv_builder.config import load_config, resolve_path
from cv_builder.logging_setup import configure_logging
from cv_builder.storage import Database
from cv_builder.ui.actions import handle_auth_action, handle_cv_edit, handle_version_action
from cv_builder.ui.assist_actions import (
    apply_review_wording,
    execute_review_wording,
    handle_assist_and_export,
    prepare_review_wording,
)
from cv_builder.ui.build_actions import handle_build_action, prepare_build, start_build_sse
from cv_builder.ui.errors import user_facing_error
from cv_builder.ui.export_actions import execute_export, prepare_export
from cv_builder.ui.pdf_import import extract_pdf_text, max_pdf_bytes
from cv_builder.ui.sessions import COOKIE_NAME, SessionStore, build_state_payload
from cv_builder.ui.settings_actions import handle_settings_action
from cv_builder.ui.state import set_notice, set_source_text

_LOG = logging.getLogger("cv_builder.server")

_WEB_DIR = Path(__file__).resolve().parent / "web"
_EXPORT_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _set_session_cookie(response: Response, sid: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=sid,
        httponly=True,
        samesite="lax",
        secure=os.getenv("COOKIE_SECURE", "").lower() in {"1", "true", "yes"},
        path="/",
    )


def _dispatch_action(
    action: str,
    payload: dict[str, Any],
    state: dict[str, Any],
    config: dict[str, Any],
    db: Database,
) -> None:
    default_template = str(config.get("templates", {}).get("default", "ats"))
    try:
        if handle_auth_action(action, payload, state, db, default_template=default_template):
            return
        if not state.get("user"):
            state["auth_error"] = "Please sign in to access your CV workspace."
            return
        for handler in (
            lambda: handle_version_action(action, payload, state, db),
            lambda: handle_settings_action(action, payload, state, config),
            lambda: handle_assist_and_export(action, payload, state, config),
            lambda: handle_build_action(action, payload, state, config),
            lambda: handle_cv_edit(action, payload, state),
        ):
            if handler():
                return
    except Exception as error:  # noqa: BLE001 - always return safe messages to client
        if action in {"login", "signup", "logout"}:
            state["auth_error"] = user_facing_error(error, "storage")
        elif action in {"save_settings", "delete_saved_key", "fetch_models"}:
            state["settings_error"] = user_facing_error(error, "settings")
        else:
            set_notice(state, user_facing_error(error, "general"), "error")


def create_app(
    config: dict[str, Any] | None = None,
    db: Database | None = None,
    sessions: SessionStore | None = None,
) -> FastAPI:
    """Create and configure the CV Studio FastAPI application."""
    cfg = config if config is not None else load_config()
    if config is None:
        configure_logging(cfg)
    default_template = str(cfg.get("templates", {}).get("default", "ats"))
    database = db or Database(
        str(resolve_path(str(cfg.get("paths", {}).get("db_path", "data/app.db"))))
    )
    store = sessions or SessionStore()
    app = FastAPI(title="CV Studio", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif request.url.path == "/" or request.url.path.endswith((".html", ".css", ".js")):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/state")
    def get_state(request: Request) -> JSONResponse:
        sid, lock, state, is_new = store.get_or_create(
            request.cookies.get(COOKIE_NAME), default_template
        )
        with lock:
            body = build_state_payload(state, cfg, database, clear_transient=True)
        response = JSONResponse(body)
        if is_new:
            _set_session_cookie(response, sid)
        return response

    @app.post("/api/action")
    async def post_action(request: Request) -> JSONResponse:
        try:
            raw = await request.json()
        except ValueError:
            return JSONResponse({"error": "Invalid request payload."}, status_code=400)
        if not isinstance(raw, dict):
            return JSONResponse({"error": "Invalid request payload."}, status_code=400)
        action = str(raw.get("action") or "")
        payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}
        include_preview = (
            bool(raw["include_preview"])
            if "include_preview" in raw
            else action != "update_cv"
        )

        sid, lock, state, is_new = store.get_or_create(
            request.cookies.get(COOKIE_NAME), default_template
        )

        def _run() -> dict[str, Any]:
            started = time.perf_counter()
            if action == "improve_clarity":
                with lock:
                    if not state.get("user"):
                        state["auth_error"] = "Please sign in to access your CV workspace."
                        return build_state_payload(
                            state, cfg, database, clear_transient=True, include_preview=include_preview
                        )
                    snapshot = prepare_review_wording(state, payload)
                    if snapshot is None:
                        return build_state_payload(
                            state, cfg, database, clear_transient=True, include_preview=include_preview
                        )
                result, error_msg = execute_review_wording(snapshot, cfg)
                with lock:
                    apply_review_wording(state, snapshot, result, error_msg)
                    body = build_state_payload(
                        state, cfg, database, clear_transient=True, include_preview=include_preview
                    )
            else:
                with lock:
                    _dispatch_action(action, payload, state, cfg, database)
                    body = build_state_payload(
                        state, cfg, database, clear_transient=True, include_preview=include_preview
                    )
            if action != "update_cv":
                _LOG.info("action=%s duration_ms=%d", action, int((time.perf_counter() - started) * 1000))
            return body

        body = await run_in_threadpool(_run)
        response = JSONResponse(body)
        if action == "logout":
            store.delete(sid)
            response.delete_cookie(key=COOKIE_NAME, path="/")
        elif is_new:
            _set_session_cookie(response, sid)
        return response

    @app.post("/api/build/stream")
    async def build_stream(request: Request) -> Response:
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse({"error": "Invalid request payload."}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "Invalid request payload."}, status_code=400)

        sid, lock, state, is_new = store.get_or_create(
            request.cookies.get(COOKIE_NAME), default_template
        )
        with lock:
            if not state.get("user"):
                state["auth_error"] = "Please sign in to access your CV workspace."
                response = JSONResponse({"error": state["auth_error"]}, status_code=401)
                if is_new:
                    _set_session_cookie(response, sid)
                return response
            snapshot = prepare_build(state, payload)
            early = (
                build_state_payload(state, cfg, database, clear_transient=True)
                if snapshot is None
                else None
            )
        events, cancel_event = start_build_sse(
            snapshot,
            early,
            state,
            lock,
            cfg,
            lambda: build_state_payload(state, cfg, database, clear_transient=True),
        )

        def _iter_sse():
            try:
                while True:
                    try:
                        item = events.get(timeout=15)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    if item.get("done"):
                        break
            finally:
                cancel_event.set()

        response = StreamingResponse(
            _iter_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        if is_new:
            _set_session_cookie(response, sid)
        return response

    @app.post("/api/import/pdf")
    async def import_pdf(request: Request) -> JSONResponse:
        sid, lock, state, is_new = store.get_or_create(
            request.cookies.get(COOKIE_NAME), default_template
        )
        with lock:
            if not state.get("user"):
                return JSONResponse(
                    {"error": "Please sign in to import a PDF CV."}, status_code=401
                )

        limit_bytes = max_pdf_bytes(cfg)
        limit_mb = limit_bytes // (1024 * 1024)
        content_length = request.headers.get("content-length", "")
        if content_length.isdigit() and int(content_length) > limit_bytes:
            return JSONResponse(
                {"error": f"PDF file is too large. Upload a CV under {limit_mb} MB."},
                status_code=400,
            )

        raw = await request.body()

        def _extract() -> tuple[dict[str, Any] | None, str]:
            try:
                text = extract_pdf_text(raw, cfg)
            except Exception as error:  # noqa: BLE001 - return clean error message
                return None, user_facing_error(error, "pdf_import")
            with lock:
                if not state.get("user"):
                    return None, "Please sign in to import a PDF CV."
                set_source_text(state, text)
                state["build_error"] = ""
                return (
                    build_state_payload(
                        state, cfg, database, clear_transient=True, include_preview=False
                    ),
                    "",
                )

        body, error_msg = await run_in_threadpool(_extract)
        if error_msg or body is None:
            status = 401 if "sign in" in error_msg.lower() else 400
            return JSONResponse({"error": error_msg}, status_code=status)
        response = JSONResponse(body)
        if is_new:
            _set_session_cookie(response, sid)
        return response

    @app.post("/api/export/{kind}")
    async def export_file(kind: str, request: Request) -> Response:
        if kind not in _EXPORT_MEDIA_TYPES:
            return JSONResponse({"error": "Unsupported export format."}, status_code=404)
        try:
            payload = await request.json()
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}

        sid, lock, state, is_new = store.get_or_create(
            request.cookies.get(COOKIE_NAME), default_template
        )

        def _run_export() -> tuple[bytes | None, str, str, bool]:
            with lock:
                if not state.get("user"):
                    return None, "", "Please sign in to export your CV.", True
                snapshot, err = prepare_export(state, payload, kind)
                if err or snapshot is None:
                    return None, "", err or "Export failed.", False
            data, filename, error_msg = execute_export(snapshot, kind)
            return data, filename, error_msg, False

        data, filename, error_msg, unauth = await run_in_threadpool(_run_export)
        if unauth:
            return JSONResponse({"error": error_msg}, status_code=401)
        if error_msg or data is None:
            return JSONResponse({"error": error_msg or "Export failed."}, status_code=400)
        wants_json = "application/json" in request.headers.get("accept", "").lower()
        if wants_json:
            response: Response = JSONResponse(
                {
                    "filename": filename,
                    "mime_type": _EXPORT_MEDIA_TYPES[kind],
                    "data_b64": base64.b64encode(data).decode("ascii"),
                }
            )
        else:
            response = Response(
                content=data,
                media_type=_EXPORT_MEDIA_TYPES[kind],
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        if is_new:
            _set_session_cookie(response, sid)
        return response

    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")
    return app
