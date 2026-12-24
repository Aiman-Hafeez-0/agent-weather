"""Shared HTTP session with retries, backoff and a default timeout."""

from __future__ import annotations

from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class TimeoutHTTPAdapter(HTTPAdapter):
    """HTTPAdapter that applies a default timeout when none is given."""

    def __init__(self, *args: Any, timeout: float, **kwargs: Any) -> None:
        self.timeout = timeout
        super().__init__(*args, **kwargs)

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self.timeout
        return super().send(request, **kwargs)


def make_session(cfg: dict[str, Any] | None = None) -> requests.Session:
    """Build a ``requests.Session`` that retries 429/5xx with exponential backoff.

    Args:
        cfg: Loaded configuration; settings are read from its ``http`` section.

    Returns:
        A session to be used for every HTTP call in the project.
    """
    http_cfg = (cfg or {}).get("http", {})
    retry = Retry(
        total=http_cfg.get("retries", 5),
        backoff_factor=http_cfg.get("backoff_factor", 1.0),
        status_forcelist=http_cfg.get("status_forcelist", [429, 500, 502, 503, 504]),
        allowed_methods=["GET"],
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = TimeoutHTTPAdapter(max_retries=retry, timeout=http_cfg.get("timeout_seconds", 30))
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
