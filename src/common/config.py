"""Configuration loading: config.yaml, .env secrets, cities and logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class City:
    """A forecast location."""

    name: str
    latitude: float
    longitude: float
    timezone: str


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load .env (if present) into the environment and return config.yaml as a dict.

    Without a ``.env`` file (e.g. in GitHub Actions) secrets come from the process
    environment. Variables already set in the environment are never overridden.

    Args:
        path: Path to the YAML file. Defaults to ``config.yaml`` at the repo root.

    Returns:
        The parsed configuration.
    """
    dotenv_path = PROJECT_ROOT / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)
        logger.debug("Loaded secrets from %s", dotenv_path)
    else:
        logger.debug("No .env file; reading secrets from environment variables")
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    logger.debug("Loaded config from %s", config_path)
    return cfg


def get_cities(cfg: dict[str, Any], names: list[str] | None = None) -> list[City]:
    """Return configured cities, optionally filtered by name.

    Args:
        cfg: Loaded configuration.
        names: City names to keep (case-insensitive). ``None`` returns all.

    Raises:
        ValueError: If a requested name is not in the config.
    """
    cities = [
        City(
            name=c["name"],
            latitude=float(c["latitude"]),
            longitude=float(c["longitude"]),
            timezone=c["timezone"],
        )
        for c in cfg.get("cities", [])
    ]
    if names is None:
        return cities

    wanted = {n.lower() for n in names}
    unknown = wanted - {c.name.lower() for c in cities}
    if unknown:
        raise ValueError(f"Unknown cities: {sorted(unknown)}")
    return [c for c in cities if c.name.lower() in wanted]


def env(name: str, required: bool = False) -> str | None:
    """Read an environment variable (call ``load_config`` first to load .env).

    Args:
        name: Variable name.
        required: Raise if the variable is missing or empty.

    Raises:
        RuntimeError: If ``required`` and the variable is not set.
    """
    value = os.getenv(name) or None
    if required and value is None:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def setup_logging(cfg: dict[str, Any] | None = None) -> None:
    """Configure root logging from the ``logging`` section of the config."""
    log_cfg = (cfg or {}).get("logging", {})
    logging.basicConfig(
        level=log_cfg.get("level", "INFO"),
        format=log_cfg.get("format", "%(asctime)s %(levelname)s %(name)s: %(message)s"),
    )
