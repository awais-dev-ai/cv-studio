# CV Studio Architecture

CV Studio is a lightweight, self-contained **FastAPI** web application with a modular vanilla HTML/CSS/JS frontend, local **SQLite** storage, **PDF CV import**, **LLM-powered rewriting** over Server-Sent Events (SSE), a **local calibrated `scikit-learn` Job Fit scorer**, and **PDF/DOCX export**.

## System Overview

```mermaid
flowchart TB
    Browser["Browser UI (Vanilla HTML/CSS/JS)"]
    API["FastAPI Server (ui/server.py)"]
    Sessions["SessionStore (HttpOnly Cookie, LRU)"]
    DB["SQLite (users & cv_versions)"]
    PDFIn["PDF Extractor (pypdf)"]
    LLM["LLM Providers (Gemini / OpenRouter)"]
    ML["Job Fit ML Pipeline (pipeline.joblib)"]
    Render["HTML / PDF (Chrome) / DOCX Exporter"]
    Logs["Rotating Logs (logs/app.log)"]

    Browser <-->|"REST JSON / SSE / Binary"| API
    API --> Sessions
    API --> DB
    API --> PDFIn
    API --> LLM
    API --> ML
    API --> Render
    API --> Logs
```

## Module Map

| Package / File | Responsibility |
|---|---|
| `app.py` | Entry point: initializes rotating logging and runs `uvicorn` |
| `configs/config.yaml` | Single source of truth (SSOT) for paths, LLM settings, ML hyperparameters, upload limits, and validation thresholds |
| `configs/skills_taxonomy.json` | Canonical skill list, aliases, and role profiles for extraction and local skill recommendations |
| `src/cv_builder/logging_setup.py` | Idempotent `RotatingFileHandler` writing secret-safe `INFO` logs to `logs/app.log` |
| `src/cv_builder/config.py` | YAML loader, path resolution, and `.env` persistence helpers |
| `src/cv_builder/storage/` | `scrypt` password hashing, authentication (`auth.py`), and SQLite CRUD (`db.py`) |
| `src/cv_builder/llm/` | Provider protocol & shared cancellation/redaction helpers (`base.py`), factory (`factory.py`), text-only/JSON-capable model discovery with 5-minute TTL cache (`models.py`), Gemini/OpenRouter adapters, response caching (`cache.py`), single-call rewrite pipeline with inline summary (`pipeline.py`), validation/hallucination checks (`validate.py`), and wording review (`assist.py`) |
| `src/cv_builder/ml/` | Dataset download (`download.py`), text cleaning (`text_clean.py`), multi-view pairwise features (`features.py`), training (`train.py`), evaluation (`evaluate.py`), taxonomy matching (`taxonomy.py`), and Job Fit inference + input gate (`job_fit.py`) |
| `src/cv_builder/rendering/` | Shared view-model adapter (`adapter.py`), theme registry (`registry.py`), Jinja2 HTML/Chrome-PDF rendering (`render.py`), and validated DOCX export (`docx_export.py`) |
| `src/cv_builder/ui/server.py` | FastAPI app factory, security/cache headers middleware, threadpool offloading, REST endpoints, SSE stream, PDF import, binary export, and static file hosting |
| `src/cv_builder/ui/sessions.py` | Thread-safe in-memory LRU `SessionStore` isolating per-browser state and session API keys |
| `src/cv_builder/ui/pdf_import.py` | Size-, page-, encryption-, and magic-header-validated PDF text extraction via `pypdf` |
| `src/cv_builder/ui/actions.py` | Auth, saved CV CRUD, `close_cv`, and skill-group-preserving editor updates |
| `src/cv_builder/ui/assist_actions.py` | Local/AI role skill suggestions, unlocked non-blocking wording review, editable suggestions, and template switching |
| `src/cv_builder/ui/export_actions.py` | Sanitized download filenames and validated PDF/DOCX export rendering |
| `src/cv_builder/ui/build_actions.py` | Sample/template loading, unlocked SSE build worker (`prepare_build` / `execute_build` / `apply_build` / `start_build_sse`), and Job Fit analysis action |
| `src/cv_builder/ui/settings_actions.py` | Explicit no-default model selection, persistent non-secret model IDs (`.env`), session vs. saved API keys, removal, and live text-only model discovery |
| `src/cv_builder/ui/errors.py` | Translates internal exceptions into concise, safe UI messages |
| `src/cv_builder/ui/web/` | Modular frontend (`css/tokens.css`, `css/components.css`, `css/layout.css`, `js/core/`, `js/features/`) |

## Key Flows

### 1. Session & Security Model
- Every browser receives a random `HttpOnly`, `SameSite=Lax` cookie (`cv_studio_sid`; `Secure` when `COOKIE_SECURE=true`).
- Session API keys live only in memory inside `SessionStore` and are cleared immediately on logout (`POST /api/action` with `logout`). Users may optionally check **Remember my API key on this device** for local `.env` persistence.
- All responses include `X-Content-Type-Options: nosniff`, and `/api/*` responses include `Cache-Control: no-store`.
- Blocking work (SQLite, HTTP calls, ML scoring, PDF extraction, headless Chrome PDF rendering) runs in FastAPI's threadpool via `run_in_threadpool` so the asyncio event loop remains responsive.

### 2. PDF Import & Streaming AI Rewrite
- `POST /api/import/pdf` accepts raw `application/pdf` bytes, enforces early `Content-Length` bounds (`5 MB`), validates `%PDF-` magic header, encryption, page count (`≤ 15`), and selectable text (`≥ 50` chars), and saves extracted text into session state (`source_text`, `source_rev`).
- `POST /api/build/stream` snapshots build inputs under the session lock, **releases the lock**, and runs `pipeline.build_cv()` in a background worker (`start_build_sse`) so concurrent workspace actions remain responsive. It makes a **single LLM call** with inline `basics.summary` (falling back once to `repair` or `summary` only when validation fails), emits live SSE stage events (`rewrite`, `repair`, `verify`, `summary`) with keepalives, and propagates a cooperative `cancel_event` (`RequestCancelled`) when the user clicks **Cancel** or disconnects.
- Provider adapters handle real-world quirks automatically: Gemini applies `thinking_budget=0` by default (with cached per-model `HTTP 400` fallback), and OpenRouter caches models that reject strict `json_schema` (`HTTP 400/422`), closes HTTP responses cleanly on retry/exit, and surfaces in-stream SSE `{"error": ...}` events.

### 3. Non-Blocking Wording Review vs. Skill Suggestions
- **Suggest skills** runs locally against `configs/skills_taxonomy.json` using role similarity (`char_wb` TF-IDF), falling back to the LLM only for niche roles below `role_match_threshold`.
- **Review wording** snapshots CV data under the session lock, **releases the lock**, calls the LLM with dedicated assist limits (`assist_timeout_sec: 25`, `assist_retries: 0`, `assist_max_output_tokens: 1536`), returns only `bullet_improvements` (with `numbers_in()` hallucination filtering) and `clarity_notes`, and commits safely if the user is still on the same `cv_rev`.

### 4. Local Job Fit Scorer & Input Gate
- Incoming job descriptions pass a deterministic 3-layer gate in `job_fit.validate_job_description`:
  1. Structural check (minimum length, alphabetic words, unique words, alpha ratio)
  2. Taxonomy skill fast-pass
  3. Trained `w11` vocabulary coverage + job-posting signal check
- Valid pairs are scored locally using `models/job_fit/pipeline.joblib` (5-seed `MLPClassifier` + `HistGradientBoostingClassifier` + OOF Platt calibrator). See [DATASET.md](DATASET.md) and [EVALUATION.md](EVALUATION.md).

### 5. Logging & Hygiene
- `configure_logging()` attaches a rotating UTF-8 handler writing `logs/app.log` (2 MB max, 3 backups).
- Logs record timestamps, action names, per-step and total durations (`duration_ms` / `total_ms`), cache hits, provider error statuses, and secret-scrubbed failure reasons via `sanitize_log_detail()` — **never** API keys, passwords, emails, or CV content.
