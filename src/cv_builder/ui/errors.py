"""Translate internal backend exceptions into safe, actionable UI messages."""

from __future__ import annotations

import json
import sqlite3

import requests

from cv_builder.llm.base import LLMError, ProviderConfigError

_CONTEXT_FALLBACKS: dict[str, str] = {
    "build": "Could not rewrite the CV. Check your API key, model, and internet connection.",
    "gap": "Could not analyze skill fit. Please check the job description and try again.",
    "pdf": "PDF export failed. Ensure Google Chrome or Microsoft Edge is installed on this machine.",
    "pdf_import": "Could not read that PDF file. Upload a text-based PDF or paste your CV text.",
    "docx": "DOCX export failed. Please check your CV fields and try again.",
    "settings": "Could not load models. Check your API key and internet connection.",
    "storage": "Could not save or load your CV right now. Please try again.",
    "sample": "Could not load the sample CV file. Please paste your CV text manually.",
    "general": "Something went wrong. Please try again.",
}


def _is_safe_message(text: str) -> bool:
    """Reject strings that look like raw JSON, parser errors, or stack traces."""
    if not text or len(text) > 220:
        return False
    return not any(token in text for token in ("{", "}", "Traceback", "Exception:", "line "))


def _friendly_config_error(error: ProviderConfigError) -> str:
    text = str(error)
    if "GEMINI_API_KEY" in text:
        return "No Google Gemini API key is set. Open Settings to add your API key."
    if "OPENROUTER_API_KEY" in text:
        return "No OpenRouter API key is set. Open Settings to add your API key."
    if "OPENROUTER_MODEL" in text:
        return "No OpenRouter model is selected. Open Settings, load models, and choose one."
    return "Your AI provider is not set up yet. Open Settings to configure it."


def user_facing_error(error: Exception, context: str) -> str:
    """Return a concise, non-technical error message for the given context."""
    if isinstance(error, ProviderConfigError):
        return _friendly_config_error(error)
    if isinstance(error, LLMError):
        return str(error)
    if isinstance(error, (TimeoutError, requests.Timeout)):
        return "The request timed out. Check your internet connection and try again."
    if isinstance(error, requests.RequestException):
        return "Could not reach the AI service. Check your internet connection and try again."
    if isinstance(error, sqlite3.Error):
        return _CONTEXT_FALLBACKS["storage"]
    if isinstance(error, FileNotFoundError):
        if context == "gap":
            return "Job Fit resources are missing. Check your skill taxonomy and Job Fit model setup."
        if context == "pdf":
            return _CONTEXT_FALLBACKS["pdf"]
        if context == "sample":
            return _CONTEXT_FALLBACKS["sample"]
        return "A required file is missing. Check your setup and try again."
    if isinstance(error, PermissionError):
        return "Permission denied while accessing a local file. Check folder permissions and try again."
    if isinstance(error, json.JSONDecodeError):
        return _CONTEXT_FALLBACKS.get(context, _CONTEXT_FALLBACKS["general"])
    if isinstance(error, OSError):
        return _CONTEXT_FALLBACKS.get(context, _CONTEXT_FALLBACKS["general"])
    if isinstance(error, ValueError):
        text = str(error).strip()
        if _is_safe_message(text):
            return text
        return _CONTEXT_FALLBACKS.get(context, _CONTEXT_FALLBACKS["general"])
    return _CONTEXT_FALLBACKS.get(context, _CONTEXT_FALLBACKS["general"])
