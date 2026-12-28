"""Tests for config loading: secrets from .env or, without one, from the environment."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common import config


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dotenv: str | None) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("cities: []\n", encoding="utf-8")
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    return cfg_path


def test_without_dotenv_secrets_come_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup(tmp_path, monkeypatch, dotenv=None)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "from-ci-secret")
    assert config.load_config(cfg_path) == {"cities": []}
    assert config.env("HOPSWORKS_API_KEY", required=True) == "from-ci-secret"


def test_dotenv_is_loaded_but_never_overrides_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup(tmp_path, monkeypatch,
                      dotenv="HOPSWORKS_API_KEY=from-file\nHOPSWORKS_PROJECT=file_project\n")
    monkeypatch.setenv("HOPSWORKS_API_KEY", "from-env")
    monkeypatch.delenv("HOPSWORKS_PROJECT", raising=False)
    config.load_config(cfg_path)
    assert config.env("HOPSWORKS_API_KEY") == "from-env"
    assert config.env("HOPSWORKS_PROJECT") == "file_project"
    monkeypatch.delenv("HOPSWORKS_PROJECT")  # load_dotenv set it outside monkeypatch


def test_missing_required_secret_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOPSWORKS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="HOPSWORKS_API_KEY"):
        config.env("HOPSWORKS_API_KEY", required=True)
