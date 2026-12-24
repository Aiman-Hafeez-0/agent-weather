"""Shared HTTP session with retries, backoff and a default timeout."""

from __future__ import annotations

import logging
import re
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_REDACT_PARAMS = ("appid", "apikey", "api_key", "key", "token")


class RedactSecretsFilter(logging.Filter):
    """Masks secret query parameters (e.g. ``appid=...``) in log messages.

    urllib3 logs the full request URL on retries, which would put API keys
    into CI logs.
    """

    def __init__(self, params: Iterable[str] = DEFAULT_REDACT_PARAMS) -> None:
        super().__init__()
        names = "|".join(re.escape(p) for p in params)
        self._pattern = re.compile(rf"(?i)\b({names})=[^&\s'\"]+")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = self._pattern.sub(r"\1=***", message)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def install_redaction(params: Iterable[str] = DEFAULT_REDACT_PARAMS) -> None:
    """Attach ``RedactSecretsFilter`` to the urllib3 loggers (idempotent)."""
    for name in ("urllib3.connectionpool", "urllib3.util.retry"):
        target = logging.getLogger(name)
        if not any(isinstance(f, RedactSecretsFilter) for f in target.filters):
            target.addFilter(RedactSecretsFilter(params))


class TimeoutHTTPAdapter(HTTPAdapter):
    """HTTPAdapter that applies a default timeout when none is given."""

    def __init__(self, *args: Any, timeout: float, **kwargs: Any) -> None:
        self.timeout = timeout
        super().__init__(*args, **kwargs)

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self.timeout
        return super().send(request, **kwargs)


def make_session(
    cfg: dict[str, Any] | None = None, overrides: dict[str, Any] | None = None
) -> requests.Session:
    """Build a ``requests.Session`` that retries 429/5xx with exponential backoff.

    Args:
        cfg: Loaded configuration; settings are read from its ``http`` section.
        overrides: Values that replace keys of the ``http`` section, e.g. the
            ``openweather.http`` section for a fail-fast secondary-source session.

    Returns:
        A session to be used for every HTTP call in the project.
    """
    http_cfg = {**(cfg or {}).get("http", {}), **(overrides or {})}
    install_redaction(http_cfg.get("redact_params", DEFAULT_REDACT_PARAMS))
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
