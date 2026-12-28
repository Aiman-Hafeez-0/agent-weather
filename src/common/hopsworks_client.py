"""Hopsworks connection (cached) and feature-group access.

Credentials come from ``.env``: ``HOPSWORKS_API_KEY`` and ``HOPSWORKS_PROJECT``.
``hopsworks`` is imported lazily so that code and tests which never touch the
Feature Store don't pay for (or need) the import.
"""

from __future__ import annotations

import logging
from typing import Any

from src.common.config import env

logger = logging.getLogger(__name__)

_project: Any | None = None
_feature_store: Any | None = None


def get_project(cfg: dict[str, Any] | None = None) -> Any:
    """Log in to Hopsworks once per process and return the project.

    Args:
        cfg: Loaded configuration; ``hopsworks.host`` selects the cluster
            (``None`` = Hopsworks serverless).

    Raises:
        RuntimeError: If the API key or project name is not set.
    """
    global _project
    if _project is None:
        # Validate every credential before importing hopsworks or calling login.
        name = env("HOPSWORKS_PROJECT", required=True)
        api_key = env("HOPSWORKS_API_KEY", required=True)
        host = ((cfg or {}).get("hopsworks") or {}).get("host")

        import hopsworks  # heavy import, only when actually connecting

        logger.info("Logging in to Hopsworks project %s", name)
        _project = hopsworks.login(host=host, project=name, api_key_value=api_key)
    return _project


def get_feature_store(cfg: dict[str, Any] | None = None) -> Any:
    """Return the project's feature store (cached)."""
    global _feature_store
    if _feature_store is None:
        _feature_store = get_project(cfg).get_feature_store()
    return _feature_store


def reset_cache() -> None:
    """Forget the cached connection (used by tests)."""
    global _project, _feature_store
    _project = _feature_store = None


def get_feature_group(fs: Any, cfg: dict[str, Any], kind: str) -> Any:
    """Get or create a configured feature group; safe to call repeatedly.

    Args:
        fs: Feature store from :func:`get_feature_store`.
        cfg: Loaded configuration.
        kind: Key under ``hopsworks.feature_groups`` (``raw`` or ``features``).
    """
    hw = cfg["hopsworks"]
    fg_cfg = hw["feature_groups"][kind]
    return fs.get_or_create_feature_group(
        name=fg_cfg["name"],
        version=fg_cfg["version"],
        description=fg_cfg.get("description", ""),
        primary_key=list(hw["primary_key"]),
        event_time=hw["event_time"],
        online_enabled=False,
    )
