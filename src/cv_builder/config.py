"""Single source of truth for project configuration and environment access."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"

_env_loaded = False
_environment_at_import = dict(os.environ)
_runtime_dotenv_values: dict[str, str] = {}


def load_env() -> None:
    """Load the project .env file once without overriding real environment variables."""
    global _env_loaded
    if not _env_loaded:
        load_dotenv(ROOT_DIR / ".env", override=False)
        _env_loaded = True


def get_env(name: str, default: str = "") -> str:
    """Return a stripped environment value, loading .env on first use."""
    load_env()
    host_value = _environment_at_import.get(name)
    if host_value is not None and host_value.strip():
        return host_value.strip()
    if name in _runtime_dotenv_values:
        value = _runtime_dotenv_values[name].strip()
        if value:
            return value
    value = os.getenv(name)
    if value is not None and value.strip():
        return value.strip()
    return default


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the YAML configuration from the given path or the project default."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration at {path} must be a YAML mapping.")
    return config


def resolve_path(value: str | Path) -> Path:
    """Resolve a configuration path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def env_path() -> Path:
    """Return the project .env path."""
    return ROOT_DIR / ".env"


def _read_env_lines() -> list[str]:
    path = env_path()
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _write_env_lines(lines: list[str]) -> None:
    path = env_path()
    if lines:
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    elif path.exists():
        path.write_text("", encoding="utf-8")


def has_saved_env(name: str) -> bool:
    """Return True when the project .env file stores a non-empty value for name."""
    prefix = f"{name}="
    for line in _read_env_lines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            return bool(stripped[len(prefix) :].strip().strip("\"'"))
    return False


def env_key_source(name: str, session_value: str = "") -> str:
    """Classify where a key is active: 'session', 'saved', 'env', or 'none'."""
    if (session_value or "").strip():
        return "session"
    if has_saved_env(name):
        return "saved"
    if get_env(name):
        return "env"
    return "none"


def upsert_dotenv(name: str, value: str) -> None:
    """Create or update one KEY=value entry in .env without changing host variables."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("Environment variable names must be valid identifiers.")
    if "\n" in value or "\r" in value:
        raise ValueError("Environment variable values must not contain newlines.")
    load_env()
    lines = _read_env_lines()
    prefix = f"{name}="
    replacement = f"{name}={value}"
    for index, line in enumerate(lines):
        if line.strip().startswith(prefix):
            lines[index] = replacement
            break
    else:
        lines.append(replacement)
    _write_env_lines(lines)
    _runtime_dotenv_values[name] = value


def remove_saved_env(name: str) -> None:
    """Remove a project .env value without deleting a host-provided variable."""
    prefix = f"{name}="
    _write_env_lines(
        [line for line in _read_env_lines() if not line.strip().startswith(prefix)]
    )
    _runtime_dotenv_values.pop(name, None)
    if name in _environment_at_import:
        os.environ[name] = _environment_at_import[name]
    else:
        os.environ.pop(name, None)
