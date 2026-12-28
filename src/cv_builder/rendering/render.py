"""Jinja2 theme rendering and headless Chrome/Edge PDF export."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from cv_builder.config import get_env, load_config
from cv_builder.llm.base import sanitize_log_detail
from cv_builder.rendering.adapter import build_view

_LOG = logging.getLogger("cv_builder.rendering.render")
from cv_builder.rendering.docx_export import (
    validate_cv_for_export,
    validate_cv_structure,
)
from cv_builder.rendering.registry import THEMES_DIR_NAME, get_theme

THEMES_DIR = Path(__file__).resolve().parent / THEMES_DIR_NAME

_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/microsoft-edge",
)

_env = Environment(
    loader=FileSystemLoader(str(THEMES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_cv_html(cv: dict[str, Any], theme_name: str = "ats") -> str:
    """Render a complete self-contained HTML document for one theme."""
    validate_cv_structure(cv)
    theme = get_theme(theme_name)
    template = _env.get_template(f"{theme.name}/template.html")
    stylesheet = (THEMES_DIR / theme.name / "style.css").read_text(encoding="utf-8")
    return template.render(view=build_view(cv), style_css=stylesheet)


def chrome_binary() -> Path:
    """Return the Chrome, Edge, or Chromium executable used to print HTML to PDF."""
    configured = get_env("CHROME_PATH") or str(
        load_config().get("templates", {}).get("chrome_path", "")
    ).strip()
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise FileNotFoundError(
                f"Configured CHROME_PATH was not found: {configured}"
            )
        return path
    for candidate in _BROWSER_CANDIDATES:
        if Path(candidate).is_file():
            return Path(candidate)
    for command in ("chrome", "chrome.exe", "msedge", "msedge.exe", "google-chrome", "chromium"):
        found = shutil.which(command)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "Chrome or Edge was not found. Install Chrome or Edge, or set CHROME_PATH."
    )


def render_cv_pdf(cv: dict[str, Any], theme_name: str = "ats") -> bytes:
    """Render a CV to PDF bytes using headless Chrome or Edge."""
    validate_cv_for_export(cv)
    markup = render_cv_html(cv, theme_name)
    with tempfile.TemporaryDirectory(prefix="cv-theme-") as temp_dir:
        temp_path = Path(temp_dir)
        html_path = temp_path / "cv.html"
        pdf_path = temp_path / "cv.pdf"
        profile_dir = temp_path / "profile"
        profile_dir.mkdir()
        html_path.write_text(markup, encoding="utf-8")
        command = [
            str(chrome_binary()),
            "--headless=new",
            "--disable-gpu",
            "--disable-extensions",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired as error:
            _LOG.warning("pdf_render_timeout theme=%s", theme_name)
            raise TimeoutError("PDF export timed out. Please try again.") from error
        if not pdf_path.exists():
            _LOG.warning(
                "pdf_render_missing theme=%s rc=%d stderr=%s",
                theme_name,
                proc.returncode,
                sanitize_log_detail(proc.stderr),
            )
            raise RuntimeError("Browser did not produce a PDF for the CV.")
        pdf = pdf_path.read_bytes()
        if not pdf:
            _LOG.warning(
                "pdf_render_empty theme=%s rc=%d stderr=%s",
                theme_name,
                proc.returncode,
                sanitize_log_detail(proc.stderr),
            )
            raise RuntimeError("Browser produced an empty PDF for the CV.")
    if not pdf.startswith(b"%PDF"):
        _LOG.warning("pdf_render_invalid theme=%s bytes=%d", theme_name, len(pdf))
        raise RuntimeError("Browser produced an invalid PDF for the CV.")
    return pdf
