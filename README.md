<div align="center">

# CV Studio

**AI-assisted CV builder, PDF importer, local ML Job Fit scorer, and ATS-friendly exporter.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pypdf](https://img.shields.io/badge/pypdf-7.4-2563EB)](https://pypdf.readthedocs.io/)
[![AI Providers](https://img.shields.io/badge/LLM-Gemini%20%7C%20OpenRouter-10B981)](#configuration)
[![Tests](https://img.shields.io/badge/pytest-146%20passing-34D399)](#testing--logs)

</div>

---

CV Studio turns raw or existing PDF CVs into structured, polished, ATS-ready resumes. It runs on a lean **FastAPI** backend with a modular vanilla HTML/CSS/JS workspace, **native SSE streaming** for AI rewrites, **local `scikit-learn` Job Fit scoring** (no GPU, PyTorch, or external API needed), **SQLite** version management, and **PDF / DOCX export**.

## Features

| Feature | Details |
|---|---|
| **PDF CV Import** | Upload text-based `.pdf` resumes (up to 5 MB / 15 pages) with safe validation and line-preserving extraction via `pypdf` |
| **Streaming AI Rewrite** | Single-call rewrite into validated JSON Resume (including inline summary, validation repair, and summary fallback) via Google Gemini or OpenRouter with unlocked background execution, live SSE stages, elapsed timer, and **Cancel** |
| **Smart Model Selection** | Explicit selection with no forced default (`Select a model` on first run, persisted once saved), text-only + JSON-capable filtering, 5-minute TTL cache, Gemini `thinking_budget=0` + `HTTP 400` fallback, and OpenRouter `json_schema` fallback cache + SSE error handling |
| **Structured Editor** | Section-by-section editor with debounced background sync, skill-group preservation, keyboard-accessible reordering, inline validation, and **Close CV** |
| **Skill Suggestions** | Instant local role-based skill recommendations from `configs/skills_taxonomy.json` (LLM fallback for niche roles) |
| **Wording Review** | Dedicated non-blocking LLM wording review returning verified action bullets (hallucinated numbers stripped) and clarity notes, with elapsed timer and **Cancel** |
| **Local Job Fit Scorer** | Calibrated pairwise ML model (`pipeline.joblib`, 13.3 MB) + 3-layer gibberish/non-job input gate showing match score, matched skills, and missing skills |
| **Dashboard & Versioning** | KPI summary cards, active CV spotlight, search filtering, save, duplicate, open, close, and delete CV versions in SQLite |
| **Preview & Export** | Sandboxed live preview with **ATS Friendly** and **Modern Sidebar** themes, plus binary **PDF** (Chrome/Edge) and **DOCX** export |
| **Privacy & Logging** | `HttpOnly` cookie sessions with in-memory API keys (optional local `.env` save), security headers, and secret-safe rotating logs (`logs/app.log`) |

## Architecture

```mermaid
flowchart LR
    UI["Vanilla Web UI<br/>(HTML / CSS / JS)"] <-->|"REST · SSE · Binary"| API["FastAPI Server"]
    API --> S["SessionStore<br/>(HttpOnly Cookie)"]
    API --> DB["SQLite<br/>(Users & Versions)"]
    API --> PDF["PDF Import<br/>(pypdf)"]
    API --> LLM["Gemini / OpenRouter"]
    API --> ML["Local Job Fit ML<br/>(scikit-learn)"]
    API --> EXP["PDF / DOCX Export"]
    API --> LOG["Rotating Logs<br/>(logs/app.log)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full module boundaries and request flows.

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (use requirements.lock.txt for exact pinned versions)
python -m pip install -r requirements.txt

# 3. Optional: configure environment variables (or enter API keys in Settings)
copy example.env .env

# 4. Run the server
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser.

For live reload during development:

```powershell
.\.venv\Scripts\python -m uvicorn app:app --reload
```

### Configuration

All defaults live in [`configs/config.yaml`](configs/config.yaml). Optional secrets and overrides can be set in `.env` or in the in-app **Settings** modal (`Ctrl+,`):

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Google Gemini credentials and selected text model (no hardcoded default; pick in Settings or set explicitly, e.g. `gemini-3.1-flash-lite`) |
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | OpenRouter credentials and selected free text model ID (pick in Settings or set explicitly) |
| `LLM_PROVIDER` | Active provider (`gemini` or `openrouter`) |
| `CHROME_PATH` | Optional path to Chrome/Edge/Chromium for PDF export |
| `PORT` / `HOST` | Server bind address (defaults: `8000` / `127.0.0.1`) |
| `COOKIE_SECURE` | Set `true` behind HTTPS in production |

## Job Fit ML Benchmark

Evaluated on the official held-out split of [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (`1,759` pairs, `71` completely unseen job descriptions, `0` shared pairs). Full details in [docs/DATASET.md](docs/DATASET.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

| Split / Metric | ROC-AUC | Accuracy `@0.50` | F1 `@0.50` | F1 `@0.34` | Brier |
|---|---:|---:|---:|---:|---:|
| **5-Fold JD-Grouped OOF** (`n = 6,241`) | **0.7787** | 71.01% | 0.7167 | 0.7425 | 0.1903 |
| **Held-Out Test** (`n = 1,759`) | **0.7715** | 70.49% | 0.7172 | 0.7558 | 0.1924 |

Mean predicted match score monotonicity on `test.parquet`: `No Fit` **39.3%** < `Potential Fit` **58.8%** < `Good Fit` **60.6%** (Good vs. No Fit AUC: **0.7839**).

Reproduce training and evaluation:

```powershell
.\.venv\Scripts\python -m cv_builder.ml.download
.\.venv\Scripts\python -m cv_builder.ml.train
.\.venv\Scripts\python -m cv_builder.ml.evaluate
```

Machine-readable outputs are written to `reports/ml/train_oof_metrics.json` and `reports/ml/evaluation.json`.

## Testing & Logs

```powershell
# Run full automated test suite
.\.venv\Scripts\python -m pytest -q

# Verify dependency integrity
.\.venv\Scripts\python -m pip check
```

Continuous integration runs automatically on pushes and pull requests via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`pip check`, `node --check` on all frontend JS, and `pytest -q -m "not requires_chrome"`). Dependency updates are scheduled weekly via [`.github/dependabot.yml`](.github/dependabot.yml).

Application logs (server actions, per-step `duration_ms`, and secret-scrubbed status events — never API keys, passwords, or CV contents) rotate automatically at **`logs/app.log`** (2 MB × 3 backups).

## Project Structure

```text
.github/
  workflows/ci.yml          # GitHub Actions CI (pip check, JS check, pytest)
  dependabot.yml            # Weekly pip & Actions updates
app.py                      # FastAPI / uvicorn entry point
configs/
  config.yaml               # App, LLM, ML, upload & validation SSOT
  skills_taxonomy.json      # Canonical skills, aliases & role profiles
docs/
  ARCHITECTURE.md           # System design & module map
  DATASET.md                # Dataset schema & split hygiene
  EVALUATION.md             # Held-out ML metrics & input gate
  demo/cv_studio_demo.srt   # Demo video subtitles (MP4 gitignored)
src/cv_builder/
  logging_setup.py          # Rotating file logger (logs/app.log)
  llm/                      # Providers, model discovery, streaming pipeline, validation & assist
  ml/                       # Pairwise features, training, evaluation & Job Fit
  rendering/                # ATS / Modern themes, HTML, Chrome PDF & DOCX export
  storage/                  # SQLite database & scrypt authentication
  ui/                       # FastAPI server, sessions, PDF import, export_actions & modular web/
tests/
  unit/  integration/  system/
```

## Notes

- **PDF export** uses a local Google Chrome, Microsoft Edge, or Chromium installation.
- **Job Fit input validation** rejects empty, random, or non-job text deterministically before running the model.
- **Single-user / portfolio deployment:** Runs cleanly on localhost or platforms like Render (set `COOKIE_SECURE=true` and provide API keys per session or via environment variables).
