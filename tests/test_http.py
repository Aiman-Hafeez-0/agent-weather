"""Tests for src.common.http."""

from __future__ import annotations

import logging

import pytest

from src.common.http import RedactSecretsFilter, make_session


def test_redact_filter_masks_api_keys_in_urllib3_logs(caplog: pytest.LogCaptureFixture) -> None:
    make_session({})
    log = logging.getLogger("urllib3.connectionpool")
    with caplog.at_level(logging.WARNING, logger="urllib3.connectionpool"):
        log.warning("Retrying after %s: %s", "timeout", "/history?lat=1&appid=SECRET123&end=5")
    assert "SECRET123" not in caplog.text
    assert "appid=***&end=5" in caplog.text


def test_redact_filter_leaves_other_messages_alone() -> None:
    record = logging.LogRecord("x", logging.INFO, "", 0, "lat=%s", (24.8,), None)
    RedactSecretsFilter().filter(record)
    assert record.getMessage() == "lat=24.8"


def test_make_session_overrides_replace_http_section() -> None:
    cfg = {"http": {"retries": 5, "timeout_seconds": 30, "backoff_factor": 1.0}}
    adapter = make_session(cfg, {"retries": 2, "timeout_seconds": 20}).get_adapter("https://x")
    assert adapter.timeout == 20
    assert adapter.max_retries.total == 2
    assert adapter.max_retries.backoff_factor == 1.0  # untouched keys still come from `http`


def test_make_session_installs_filter_once() -> None:
    make_session({})
    make_session({})
    filters = logging.getLogger("urllib3.connectionpool").filters
    assert sum(isinstance(f, RedactSecretsFilter) for f in filters) == 1
