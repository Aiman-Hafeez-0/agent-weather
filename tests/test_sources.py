"""Tests for src.ingestion.sources. All HTTP is mocked; no real API calls."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from src.common.config import City
from src.ingestion import sources

CITY = City(name="karachi", latitude=24.8607, longitude=67.0011, timezone="Asia/Karachi")
HIST_URL = "https://hist.example/v1/forecast"
FCST_URL = "https://fcst.example/v1/forecast"
AIR_URL = "https://air.example/v1/air-quality"
OWM_URL = "https://owm.example/air_pollution/history"


def _response(payload: dict, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = status < 400
    resp.status_code = status
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(
            f"{status} Error for url: {OWM_URL}?appid=SECRET", response=resp
        )
    return resp


def _hourly_payload(params: dict, variables: list[str]) -> dict:
    """Fake Open-Meteo response covering the requested days, value = hour index."""
    start = datetime.fromisoformat(params["start_date"]).replace(tzinfo=timezone.utc)
    days = (date.fromisoformat(params["end_date"]) - start.date()).days + 1
    times = [int((start + timedelta(hours=h)).timestamp()) for h in range(days * 24)]
    hourly = {"time": times}
    hourly.update({v: list(range(len(times))) for v in variables})
    return {"hourly": hourly}


def test_date_chunks_splits_inclusive_ranges() -> None:
    assert sources.date_chunks("2024-01-01", "2024-01-10", 4) == [
        (date(2024, 1, 1), date(2024, 1, 4)),
        (date(2024, 1, 5), date(2024, 1, 8)),
        (date(2024, 1, 9), date(2024, 1, 10)),
    ]


def test_date_chunks_empty_and_invalid() -> None:
    assert sources.date_chunks("2024-01-05", "2024-01-01", 3) == []
    with pytest.raises(ValueError):
        sources.date_chunks("2024-01-01", "2024-01-02", 0)


def test_weather_splits_historical_and_recent() -> None:
    variables = ["temperature_2m", "wind_speed_10m"]
    session = MagicMock()
    session.get.side_effect = lambda url, params: _response(_hourly_payload(params, variables))

    df = sources.fetch_open_meteo_weather(
        session, CITY, "2024-01-01", "2024-01-07", variables, chunk_days=2, recent_days_cutoff=5,
        historical_url=HIST_URL, forecast_url=FCST_URL, today=date(2024, 1, 10),
    )

    calls = [(c.args[0], c.kwargs["params"]) for c in session.get.call_args_list]
    hist = [(p["start_date"], p["end_date"]) for u, p in calls if u == HIST_URL]
    fcst = [(p["start_date"], p["end_date"]) for u, p in calls if u == FCST_URL]
    assert hist == [("2024-01-01", "2024-01-02"), ("2024-01-03", "2024-01-04")]
    assert fcst == [("2024-01-05", "2024-01-06"), ("2024-01-07", "2024-01-07")]
    assert all(p["timezone"] == "GMT" and p["wind_speed_unit"] == "kmh" for _, p in calls)

    assert list(df.columns) == ["timestamp", "om_temperature_2m", "om_wind_speed_10m"]
    assert len(df) == 7 * 24
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")


def test_air_missing_variable_becomes_nan_column() -> None:
    session = MagicMock()
    session.get.side_effect = lambda url, params: _response(_hourly_payload(params, ["us_aqi"]))

    df = sources.fetch_open_meteo_air(
        session, CITY, "2024-01-01", "2024-01-01", ["us_aqi", "dust"], chunk_days=90, url=AIR_URL
    )

    assert list(df.columns) == ["timestamp", "om_us_aqi", "om_dust"]
    assert len(df) == 24
    assert df["om_dust"].isna().all()
    assert "wind_speed_unit" not in session.get.call_args.kwargs["params"]


def test_open_meteo_error_raises() -> None:
    session = MagicMock()
    session.get.return_value = _response({"error": True, "reason": "bad variable"}, status=400)
    with pytest.raises(requests.HTTPError, match="bad variable"):
        sources.fetch_open_meteo_air(
            session, CITY, "2024-01-01", "2024-01-01", ["us_aqi"], chunk_days=90, url=AIR_URL
        )


def test_openweather_without_key_returns_empty() -> None:
    session = MagicMock()
    df = sources.fetch_openweather_air(
        session, CITY, "2024-01-01", "2024-01-02", None, chunk_days=30, url=OWM_URL
    )
    assert list(df.columns) == ["timestamp"]
    assert df.empty
    session.get.assert_not_called()


def test_openweather_floors_and_averages_duplicates() -> None:
    base = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    payload = {
        "list": [
            {"dt": base, "main": {"aqi": 2}, "components": {"pm2_5": 10.0, "co": 200.0}},
            {"dt": base + 1800, "main": {"aqi": 4}, "components": {"pm2_5": 20.0, "co": 400.0}},
            {"dt": base + 3600, "main": {"aqi": 3}, "components": {"pm2_5": 30.0, "co": 300.0}},
        ]
    }
    session = MagicMock()
    session.get.return_value = _response(payload)

    df = sources.fetch_openweather_air(
        session, CITY, "2024-01-01", "2024-01-01", "key", chunk_days=30, url=OWM_URL
    )

    params = session.get.call_args.kwargs["params"]
    assert params["start"] == base
    assert params["end"] == base + 86400 - 1
    assert len(df) == 2
    assert df["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01 00:00", tz="UTC"),
        pd.Timestamp("2024-01-01 01:00", tz="UTC"),
    ]
    assert df["owm_pm2_5"].tolist() == [15.0, 30.0]
    assert df["owm_aqi_index"].tolist() == [2, 3]  # first per hour, not the mean (3)
    assert str(df["owm_aqi_index"].dtype) == "Int64"
    assert {"owm_co", "owm_pm2_5", "owm_aqi_index"} <= set(df.columns)


def test_openweather_circuit_breaker_skips_remaining_chunks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    base = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    ok = _response({"list": [{"dt": base, "main": {"aqi": 1}, "components": {"pm10": 5.0}}]})
    session = MagicMock()
    session.get.side_effect = [ok, requests.Timeout("slow"), ok, ok]

    with caplog.at_level(logging.WARNING):
        df = sources.fetch_openweather_air(
            session, CITY, "2024-01-01", "2024-01-04", "key", chunk_days=1, url=OWM_URL
        )

    assert session.get.call_count == 2  # chunks 3 and 4 never requested
    assert len(df) == 1  # data from the chunk before the failure is kept
    assert "skipping all remaining OpenWeather chunks" in caplog.text


def test_openweather_failure_warns_without_leaking_key(caplog: pytest.LogCaptureFixture) -> None:
    session = MagicMock()
    session.get.return_value = _response({}, status=401)

    with caplog.at_level(logging.WARNING):
        df = sources.fetch_openweather_air(
            session, CITY, "2024-01-01", "2024-01-02", "SECRET", chunk_days=30, url=OWM_URL
        )

    assert list(df.columns) == ["timestamp"]
    assert df.empty
    assert "HTTP 401" in caplog.text
    assert "SECRET" not in caplog.text


def test_openweather_connection_error_is_swallowed() -> None:
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("boom")
    df = sources.fetch_openweather_air(
        session, CITY, "2024-01-01", "2024-01-01", "key", chunk_days=30, url=OWM_URL
    )
    assert df.empty
