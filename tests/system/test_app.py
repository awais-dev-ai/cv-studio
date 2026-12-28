"""End-to-end FastAPI ASGI tests for auth sessions, actions, SSE streaming, and DOCX export."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from cv_builder.llm.pipeline import BuildResult
from cv_builder.llm.schema import empty_cv
from cv_builder.storage import Database
from cv_builder.ui.server import create_app
from cv_builder.ui.sessions import COOKIE_NAME


def _asgi_request(
    app: Any,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    accept: str | None = None,
    cookies: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Invoke a FastAPI ASGI app directly in memory without external HTTP test clients."""
    if raw_body is not None:
        body_bytes = raw_body
    elif json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
    else:
        body_bytes = b""
    headers: list[tuple[bytes, bytes]] = [(b"host", b"testserver")]
    if content_type:
        headers.append((b"content-type", content_type.encode("ascii")))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
    elif json_body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
    if accept:
        headers.append((b"accept", accept.encode("ascii")))
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        headers.append((b"cookie", cookie_str.encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
    }
    sent = False
    disconnect = asyncio.Event()
    status = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            for key, value in message.get("headers", []):
                resp_headers[key.decode("latin-1").lower()] = value.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                disconnect.set()

    asyncio.run(app(scope, receive, send))
    return status, resp_headers, b"".join(chunks)


def _extract_cookie(headers: dict[str, str]) -> dict[str, str]:
    raw = headers.get("set-cookie", "")
    if not raw.startswith(f"{COOKIE_NAME}="):
        return {}
    value = raw.split(";", 1)[0].split("=", 1)[1]
    return {COOKIE_NAME: value} if value else {}


def _test_app(tmp_path: Path) -> Any:
    cfg = {
        "paths": {"db_path": str(tmp_path / "test.db")},
        "templates": {"default": "ats"},
        "llm": {"provider": "gemini", "gemini": {"model": "gemini-3.1-flash-lite"}},
    }
    return create_app(config=cfg, db=Database(tmp_path / "test.db"))


def test_health_and_static_assets_served(tmp_path: Path):
    app = _test_app(tmp_path)
    status, _, raw = _asgi_request(app, "GET", "/api/health")
    assert status == 200
    assert json.loads(raw) == {"status": "ok"}

    status, health_headers, _ = _asgi_request(app, "GET", "/api/health")
    assert health_headers.get("x-content-type-options") == "nosniff"
    assert health_headers.get("cache-control") == "no-store"

    status_html, html_headers, html = _asgi_request(app, "GET", "/")
    assert status_html == 200
    assert html_headers.get("x-content-type-options") == "nosniff"
    assert b"CV Studio" in html
    assert b"stream-output" not in html
    assert b"stream-steps" in html
    assert b"cancel-stream-btn" in html

    web_dir = Path(__file__).resolve().parents[2] / "src" / "cv_builder" / "ui" / "web"
    for rel_path in (
        "css/tokens.css", "css/layout.css", "css/components.css",
        "js/core/dom.js", "js/core/nav.js", "js/core/bridge.js", "js/features/auth.js",
        "js/features/dashboard.js", "js/features/import.js", "js/features/sections.js",
        "js/features/editor.js", "js/features/assist.js", "js/features/settings.js",
        "js/features/job_fit.js", "js/features/preview.js",
    ):
        assert (web_dir / rel_path).is_file(), f"Missing web asset: {rel_path}"


def test_auth_session_persists_across_refresh_and_handles_repeated_errors(tmp_path: Path):
    app = _test_app(tmp_path)
    status, headers, raw = _asgi_request(app, "GET", "/api/state")
    assert status == 200
    cookies = _extract_cookie(headers)
    assert COOKIE_NAME in cookies
    assert "httponly" in headers.get("set-cookie", "").lower()

    # Repeated invalid logins both return immediate JSON errors (never hang).
    for _ in range(2):
        s, _, body = _asgi_request(
            app,
            "POST",
            "/api/action",
            json_body={"action": "login", "payload": {"email": "no@example.com", "password": "wrong"}},
            cookies=cookies,
        )
        assert s == 200
        assert json.loads(body)["auth_error"] == "Invalid email or password."

    # Sign up and verify GET /api/state preserves logged-in user (simulates F5 refresh).
    s, _, body = _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "signup", "payload": {"email": "a@example.com", "name": "Ayesha", "password": "StrongPass123!"}},
        cookies=cookies,
    )
    assert s == 200
    assert json.loads(body)["user"]["name"] == "Ayesha"

    s, _, body = _asgi_request(app, "GET", "/api/state", cookies=cookies)
    assert s == 200
    assert json.loads(body)["user"]["email"] == "a@example.com"

    # Logout clears session server-side and deletes cookie.
    s, out_headers, body = _asgi_request(
        app, "POST", "/api/action", json_body={"action": "logout", "payload": {}}, cookies=cookies
    )
    assert s == 200
    assert json.loads(body)["user"] is None
    assert "max-age=0" in out_headers.get("set-cookie", "").lower()

    s, _, body = _asgi_request(app, "GET", "/api/state", cookies=cookies)
    assert s == 200
    assert json.loads(body)["user"] is None


def test_sse_build_stream_and_binary_docx_export(tmp_path: Path, monkeypatch):
    def fake_build(
        source,
        target_role="",
        provider=None,
        config=None,
        on_chunk=None,
        on_stage=None,
        cancel_event=None,
    ):
        if on_stage:
            on_stage("rewrite", "Rewriting and polishing your CV...")
        if on_chunk:
            on_chunk('{"basics":{"name":"Jane Doe"},"work":[]}')
        if on_stage:
            on_stage("verify", "Checking details and accuracy...")
        cv = empty_cv()
        cv["basics"].update({"name": "Jane Doe", "label": "Data Engineer"})
        return BuildResult(cv=cv, provider="fake", model="fake-1")

    monkeypatch.setattr("cv_builder.llm.factory.build_provider", lambda *a, **kw: object())
    monkeypatch.setattr("cv_builder.llm.pipeline.build_cv", fake_build)

    app = _test_app(tmp_path)
    _, h, _ = _asgi_request(app, "GET", "/api/state")
    cookies = _extract_cookie(h)
    _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "signup", "payload": {"email": "b@example.com", "name": "Jane Doe", "password": "StrongPass123!"}},
        cookies=cookies,
    )

    s, sse_headers, sse_raw = _asgi_request(
        app,
        "POST",
        "/api/build/stream",
        json_body={"source_text": "Jane Doe Senior Data Engineer with 6 years Python SQL Spark AWS experience.", "target_role": "Data Engineer"},
        cookies=cookies,
    )
    assert s == 200
    assert "text/event-stream" in sse_headers.get("content-type", "")
    assert b'"stage": "rewrite"' in sse_raw
    assert b'"stage": "verify"' in sse_raw
    assert b"basics" in sse_raw
    assert b'"done": true' in sse_raw
    assert b"Jane Doe" in sse_raw

    s, docx_headers, docx_bytes = _asgi_request(
        app,
        "POST",
        "/api/export/docx",
        json_body={"cv_update": {"name": "Jane Doe", "skills": ["Python", "SQL"]}},
        cookies=cookies,
    )
    assert s == 200
    assert "wordprocessingml.document" in docx_headers.get("content-type", "")
    assert docx_bytes[:2] == b"PK"

    # UI JSON-wrapped export bypasses download-manager extensions that hijack PDF fetch().
    import base64

    s_json, json_headers, json_raw = _asgi_request(
        app,
        "POST",
        "/api/export/docx",
        json_body={"cv_update": {"name": "Jane Doe", "skills": ["Python", "SQL"]}},
        accept="application/json",
        cookies=cookies,
    )
    assert s_json == 200
    assert "application/json" in json_headers.get("content-type", "")
    envelope = json.loads(json_raw)
    assert envelope["filename"] == "jane_doe.docx"
    assert base64.b64decode(envelope["data_b64"])[:2] == b"PK"

    # Debounced update_cv skips preview rendering by default.
    s, _, upd_raw = _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "update_cv", "payload": {"name": "Jane Doe"}},
        cookies=cookies,
    )
    assert s == 200
    assert json.loads(upd_raw)["preview_html"] is None


def test_unauthenticated_stream_returns_401_and_models_error_clears(
    tmp_path: Path, monkeypatch
):
    from conftest import isolate_env

    isolate_env(monkeypatch)

    app = _test_app(tmp_path)
    s, _, raw = _asgi_request(
        app,
        "POST",
        "/api/build/stream",
        json_body={"source_text": "X" * 80},
    )
    assert s == 401
    assert "sign in" in json.loads(raw)["error"].lower()

    _, h, _ = _asgi_request(app, "GET", "/api/state")
    cookies = _extract_cookie(h)
    _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "signup", "payload": {"email": "c@example.com", "name": "Test User", "password": "StrongPass123!"}},
        cookies=cookies,
    )
    _, _, fm_raw = _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "fetch_models", "payload": {"provider": "gemini", "api_key": ""}},
        cookies=cookies,
    )
    assert json.loads(fm_raw)["models_error"]
    _, _, st_raw = _asgi_request(app, "GET", "/api/state", cookies=cookies)
    assert json.loads(st_raw)["models_error"] == ""


def test_pdf_import_endpoint_validates_and_persists_source_text(tmp_path: Path):
    from tests.unit.test_pdf_import import _make_pdf

    app = _test_app(tmp_path)
    s, _, raw = _asgi_request(
        app, "POST", "/api/import/pdf", raw_body=b"%PDF-1.4", content_type="application/pdf"
    )
    assert s == 401
    assert "sign in" in json.loads(raw)["error"].lower()

    _, h, _ = _asgi_request(app, "GET", "/api/state")
    cookies = _extract_cookie(h)
    _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "signup", "payload": {"email": "pdf@example.com", "name": "PDF User", "password": "StrongPass123!"}},
        cookies=cookies,
    )

    s_bad, _, raw_bad = _asgi_request(
        app, "POST", "/api/import/pdf", raw_body=b"not a pdf", content_type="application/pdf", cookies=cookies
    )
    assert s_bad == 400
    assert "not a valid PDF" in json.loads(raw_bad)["error"]

    pdf_bytes = _make_pdf(["PDF User\nSenior Python Engineer\nSQL FastAPI Docker AWS PostgreSQL Git"])
    s_ok, _, raw_ok = _asgi_request(
        app, "POST", "/api/import/pdf", raw_body=pdf_bytes, content_type="application/pdf", cookies=cookies
    )
    assert s_ok == 200
    data = json.loads(raw_ok)
    assert "Senior Python Engineer" in data["source_text"]
    assert data["source_rev"] >= 1

    _, _, st_raw = _asgi_request(app, "GET", "/api/state", cookies=cookies)
    assert "Senior Python Engineer" in json.loads(st_raw)["source_text"]


def test_build_stream_releases_session_lock_for_concurrent_actions(tmp_path: Path, monkeypatch):
    import threading
    import time

    entered = threading.Event()
    release = threading.Event()

    def slow_build(
        source,
        target_role="",
        provider=None,
        config=None,
        on_chunk=None,
        on_stage=None,
        cancel_event=None,
    ):
        entered.set()
        release.wait(timeout=5)
        cv = empty_cv()
        cv["basics"].update({"name": "Slow Build"})
        return BuildResult(cv=cv, provider="fake", model="fake-1")

    monkeypatch.setattr("cv_builder.llm.factory.build_provider", lambda *a, **kw: object())
    monkeypatch.setattr("cv_builder.llm.pipeline.build_cv", slow_build)

    app = _test_app(tmp_path)
    _, h, _ = _asgi_request(app, "GET", "/api/state")
    cookies = _extract_cookie(h)
    _asgi_request(
        app,
        "POST",
        "/api/action",
        json_body={"action": "signup", "payload": {"email": "lock@example.com", "name": "Lock User", "password": "StrongPass123!"}},
        cookies=cookies,
    )

    stream_done: list[bytes] = []

    def _run_stream() -> None:
        _, _, raw = _asgi_request(
            app,
            "POST",
            "/api/build/stream",
            json_body={"source_text": "Jane Doe Senior Data Engineer with 6 years Python SQL Spark AWS experience."},
            cookies=cookies,
        )
        stream_done.append(raw)

    thread = threading.Thread(target=_run_stream, daemon=True)
    thread.start()
    assert entered.wait(timeout=2)

    started = time.perf_counter()
    s, _, raw = _asgi_request(
        app, "POST", "/api/action", json_body={"action": "new_blank_cv", "payload": {}}, cookies=cookies
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert s == 200
    assert json.loads(raw)["cv"] is not None
    assert elapsed_ms < 2000

    # Release slow build; because cv_rev changed, it must not overwrite the new blank CV.
    release.set()
    thread.join(timeout=3)
    assert stream_done and b'"done": true' in stream_done[0]
    _, _, final_raw = _asgi_request(app, "GET", "/api/state", cookies=cookies)
    final_name = json.loads(final_raw)["cv"]["basics"]["name"]
    assert final_name == "Lock User"
