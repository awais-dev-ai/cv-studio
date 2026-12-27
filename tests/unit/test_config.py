"""Tests for configuration and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cv_builder.config import ROOT_DIR, load_config, resolve_path


def test_load_default_config_has_required_sections():
    config = load_config()

    for key in ("paths", "llm", "ml", "templates", "eval"):
        assert key in config
    assert config["llm"]["provider"] in {"gemini", "openrouter"}
    assert config["paths"]["skills_taxonomy"].endswith("skills_taxonomy.json")
    assert config["paths"]["job_fit_model"].endswith("pipeline.joblib")
    assert config["ml"]["dataset_repo"]


def test_load_config_rejects_non_mapping(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(path)


def test_resolve_path_uses_project_root(tmp_path: Path):
    assert resolve_path("data/ml/train.parquet") == ROOT_DIR / "data/ml/train.parquet"
    absolute = tmp_path / "file.txt"
    assert resolve_path(absolute) == absolute


def test_saved_dotenv_does_not_mutate_process_environment(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_env_loaded", True)
    monkeypatch.delenv("CV_STUDIO_TEST_KEY", raising=False)

    cfg.upsert_dotenv("CV_STUDIO_TEST_KEY", "session-secret")

    assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == (
        "CV_STUDIO_TEST_KEY=session-secret"
    )
    assert "CV_STUDIO_TEST_KEY" not in os.environ
    assert cfg.get_env("CV_STUDIO_TEST_KEY") == "session-secret"

    cfg.remove_saved_env("CV_STUDIO_TEST_KEY")

    assert (tmp_path / ".env").read_text(encoding="utf-8") == ""
    assert "CV_STUDIO_TEST_KEY" not in os.environ
    assert cfg.get_env("CV_STUDIO_TEST_KEY") == ""


def test_upsert_dotenv_rejects_multiline_secret(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)

    with pytest.raises(ValueError, match="newlines"):
        cfg.upsert_dotenv("CV_STUDIO_TEST_KEY", "first-line\nSECOND_KEY=injected")


def test_upsert_dotenv_rejects_invalid_environment_name(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)

    with pytest.raises(ValueError, match="valid identifiers"):
        cfg.upsert_dotenv("CV STUDIO KEY", "secret")


def test_removing_saved_key_preserves_host_environment_value(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_environment_at_import", {"CV_STUDIO_HOST_KEY": "host-key"})
    monkeypatch.setenv("CV_STUDIO_HOST_KEY", "host-key")
    (tmp_path / ".env").write_text("CV_STUDIO_HOST_KEY=saved-key\n", encoding="utf-8")

    cfg.remove_saved_env("CV_STUDIO_HOST_KEY")

    assert os.environ["CV_STUDIO_HOST_KEY"] == "host-key"
    assert "CV_STUDIO_HOST_KEY" not in (tmp_path / ".env").read_text(encoding="utf-8")


def test_upsert_and_remove_saved_env(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_env_loaded", True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cfg, "_environment_at_import", {})

    cfg.upsert_dotenv("GEMINI_API_KEY", "abc123")
    env = tmp_path / ".env"
    assert env.read_text(encoding="utf-8").strip() == "GEMINI_API_KEY=abc123"

    cfg.upsert_dotenv("OTHER", "1")
    cfg.upsert_dotenv("GEMINI_API_KEY", "new")
    content = env.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=new" in content
    assert "OTHER=1" in content

    cfg.remove_saved_env("GEMINI_API_KEY")
    content = env.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in content
    assert "OTHER=1" in content


def test_saved_dotenv_overrides_empty_startup_env_and_reports_source(tmp_path, monkeypatch):
    import cv_builder.config as cfg

    monkeypatch.setattr(cfg, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_env_loaded", True)
    monkeypatch.setattr(cfg, "_environment_at_import", {})
    monkeypatch.setattr(cfg, "_runtime_dotenv_values", {})
    monkeypatch.setenv("GEMINI_API_KEY", "")

    assert cfg.env_key_source("GEMINI_API_KEY") == "none"

    cfg.upsert_dotenv("GEMINI_API_KEY", "saved-after-start")

    assert cfg.get_env("GEMINI_API_KEY") == "saved-after-start"
    assert cfg.has_saved_env("GEMINI_API_KEY") is True
    assert cfg.env_key_source("GEMINI_API_KEY") == "saved"
    assert cfg.env_key_source("GEMINI_API_KEY", "session-override") == "session"
