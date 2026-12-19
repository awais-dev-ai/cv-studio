"""Theme registry and HTML/PDF rendering for improved CVs."""

from cv_builder.rendering.docx_export import render_cv_docx
from cv_builder.rendering.registry import THEMES, get_theme, list_themes
from cv_builder.rendering.render import render_cv_html, render_cv_pdf

__all__ = [
    "THEMES",
    "get_theme",
    "list_themes",
    "render_cv_docx",
    "render_cv_html",
    "render_cv_pdf",
]
