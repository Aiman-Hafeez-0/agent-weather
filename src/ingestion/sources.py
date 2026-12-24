"""Raw data fetchers for Open-Meteo (weather, air quality) and OpenWeather (air pollution).

Every fetcher returns one row per UTC hour with a tz-aware ``timestamp`` column
and source-prefixed value columns (``om_`` for Open-Meteo, ``owm_`` for OpenWeather).
The same functions serve both the backfill and the hourly job.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

import pandas as pd
import requests

from src.common.config import City

logger = logging.getLogger(__name__)

OM_PREFIX = "om_"
OWM_PREFIX = "owm_"

DateLike = date | str


def _to_date(value: DateLike) -> date:
    """Convert a ``date``, ``datetime`` or ISO string (``YYYY-MM-DD``) to a ``date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _unix(day: date) -> int:
    """Unix timestamp of midnight UTC at the start of ``day``."""
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def empty_frame(columns: Iterable[str] = ()) -> pd.DataFrame:
    """Return an empty frame with a UTC ``timestamp`` column and float ``columns``."""
    df = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns, UTC]")})
    for col in columns:
        df[col] = pd.Series(dtype="float64")
    return df


def date_chunks(start: DateLike, end: DateLike, days: int) -> list[tuple[date, date]]:
    """Split the inclusive range ``start..end`` into consecutive inclusive chunks.

    Args:
        start: First day.
        end: Last day (inclusive).
        days: Maximum days per chunk.

    Returns:
        ``(chunk_start, chunk_end)`` pairs; empty if ``start`` is after ``end``.

    Raises:
        ValueError: If ``days`` is less than 1.
    """
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")
    current, last = _to_date(start), _to_date(end)
    chunks: list[tuple[date, date]] = []
    while current <= last:
        chunk_end = min(current + timedelta(days=days - 1), last)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def _combine(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Concatenate chunk frames, drop duplicate hours (keep last) and sort by time."""
    frames = [f for f in frames if not f.empty]
    if not frames:
        return empty_frame(columns)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- Open-Meteo


def _request_open_meteo(session: requests.Session, url: str, params: dict[str, Any]) -> dict:
    """GET an Open-Meteo endpoint and return its JSON, raising with the API's reason on error."""
    response = session.get(url, params=params)
    if not response.ok:
        try:
            reason = response.json().get("reason", response.text)
        except ValueError:
            reason = response.text
        raise requests.HTTPError(
            f"Open-Meteo {url} returned {response.status_code}: {reason}", response=response
        )
    return response.json()


def _parse_open_meteo_hourly(payload: dict, variables: list[str]) -> pd.DataFrame:
    """Turn an Open-Meteo ``hourly`` block (unix times) into a prefixed frame."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    missing = [v for v in variables if v not in hourly]
    if missing:
        logger.warning("Open-Meteo response is missing variables %s; filling with NaN", missing)

    df = pd.DataFrame({"timestamp": pd.to_datetime(times, unit="s", utc=True)})
    for var in variables:
        values = pd.Series(hourly.get(var, [None] * len(times)), dtype="object")
        df[OM_PREFIX + var] = pd.to_numeric(values, errors="coerce").astype("float64")
    return df


def _fetch_open_meteo_chunks(
    session: requests.Session,
    url: str,
    city: City,
    chunks: list[tuple[date, date]],
    variables: list[str],
    extra_params: dict[str, Any] | None = None,
) -> list[pd.DataFrame]:
    """Fetch each date chunk from one Open-Meteo endpoint."""
    frames = []
    for chunk_start, chunk_end in chunks:
        params = {
            "latitude": city.latitude,
            "longitude": city.longitude,
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(variables),
            "timezone": "GMT",
            "timeformat": "unixtime",
            **(extra_params or {}),
        }
        logger.info("Open-Meteo %s: %s %s..%s", url, city.name, chunk_start, chunk_end)
        frames.append(_parse_open_meteo_hourly(_request_open_meteo(session, url, params), variables))
    return frames


def fetch_open_meteo_weather(
    session: requests.Session,
    city: City,
    start: DateLike,
    end: DateLike,
    variables: list[str],
    chunk_days: int,
    recent_days_cutoff: int,
    *,
    historical_url: str,
    forecast_url: str,
    today: date | None = None,
) -> pd.DataFrame:
    """Fetch hourly weather for ``start..end`` (inclusive, UTC days).

    Days before ``today - recent_days_cutoff`` come from the Historical Forecast API
    in chunks; later days come from the Forecast API. Both use the same models.

    Args:
        session: Shared HTTP session (see ``src.common.http.make_session``).
        city: Location to fetch.
        start: First day.
        end: Last day (inclusive).
        variables: Open-Meteo hourly variable names.
        chunk_days: Days per request.
        recent_days_cutoff: Days back from today that use the Forecast API.
        historical_url: Historical Forecast API URL (from config).
        forecast_url: Forecast API URL (from config).
        today: Override "today" (UTC); used by tests.

    Returns:
        Frame with a UTC ``timestamp`` column and ``om_<variable>`` columns.

    Raises:
        requests.HTTPError: If Open-Meteo rejects a request.
    """
    start, end = _to_date(start), _to_date(end)
    today = today or datetime.now(timezone.utc).date()
    cutoff = today - timedelta(days=recent_days_cutoff)
    extra = {"wind_speed_unit": "kmh"}

    historical = date_chunks(start, min(end, cutoff - timedelta(days=1)), chunk_days)
    recent = date_chunks(max(start, cutoff), end, chunk_days)

    frames = _fetch_open_meteo_chunks(session, historical_url, city, historical, variables, extra)
    frames += _fetch_open_meteo_chunks(session, forecast_url, city, recent, variables, extra)
    return _combine(frames, [OM_PREFIX + v for v in variables])


def fetch_open_meteo_air(
    session: requests.Session,
    city: City,
    start: DateLike,
    end: DateLike,
    variables: list[str],
    chunk_days: int,
    *,
    url: str,
) -> pd.DataFrame:
    """Fetch hourly air quality (incl. ``us_aqi`` and ``uv_index``) for ``start..end``.

    Args:
        session: Shared HTTP session.
        city: Location to fetch.
        start: First day.
        end: Last day (inclusive).
        variables: Open-Meteo Air Quality hourly variable names.
        chunk_days: Days per request.
        url: Air Quality API URL (from config).

    Returns:
        Frame with a UTC ``timestamp`` column and ``om_<variable>`` columns.

    Raises:
        requests.HTTPError: If Open-Meteo rejects a request.
    """
    chunks = date_chunks(start, end, chunk_days)
    frames = _fetch_open_meteo_chunks(session, url, city, chunks, variables)
    return _combine(frames, [OM_PREFIX + v for v in variables])


# --------------------------------------------------------------------------- OpenWeather


def _describe_error(exc: Exception) -> str:
    """Describe a request error without its URL, which would contain the API key."""
    response = getattr(exc, "response", None)
    if response is not None:
        return f"HTTP {response.status_code}"
    return type(exc).__name__


def _parse_openweather_items(items: list[dict]) -> list[dict[str, Any]]:
    """Flatten OpenWeather ``list`` items into rows of ``timestamp`` + ``owm_`` values."""
    rows = []
    for item in items:
        row: dict[str, Any] = {
            "timestamp": item["dt"],
            OWM_PREFIX + "aqi_index": (item.get("main") or {}).get("aqi"),
        }
        row.update({OWM_PREFIX + k: v for k, v in (item.get("components") or {}).items()})
        rows.append(row)
    return rows


def fetch_openweather_air(
    session: requests.Session,
    city: City,
    start: DateLike,
    end: DateLike,
    api_key: str | None,
    chunk_days: int,
    *,
    url: str,
) -> pd.DataFrame:
    """Fetch OpenWeather air-pollution history for ``start..end`` (inclusive, UTC days).

    This is the secondary source and never raises for missing keys or failed
    requests. It fails fast: the first failed chunk logs a warning and stops
    all further OpenWeather requests for this call (circuit breaker), returning
    whatever was fetched before it.

    Args:
        session: Fail-fast OpenWeather session, built with
            ``make_session(cfg, cfg["openweather"]["http"])``.
        city: Location to fetch.
        start: First day.
        end: Last day (inclusive).
        api_key: OpenWeather API key; if empty, nothing is fetched.
        chunk_days: Days per request.
        url: Air Pollution history URL (from config).

    Returns:
        Frame with a UTC ``timestamp`` column (floored to the hour),
        ``owm_<component>`` columns in µg/m³ (duplicates averaged) and
        ``owm_aqi_index`` (1–5 integer, first value per hour).
        Only the ``timestamp`` column if nothing was fetched.
    """
    if not api_key:
        logger.warning("No OpenWeather API key set; skipping OpenWeather air pollution")
        return empty_frame()

    rows: list[dict[str, Any]] = []
    for chunk_start, chunk_end in date_chunks(start, end, chunk_days):
        params = {
            "lat": city.latitude,
            "lon": city.longitude,
            "start": _unix(chunk_start),
            "end": _unix(chunk_end + timedelta(days=1)) - 1,
            "appid": api_key,
        }
        logger.info("OpenWeather air pollution: %s %s..%s", city.name, chunk_start, chunk_end)
        try:
            response = session.get(url, params=params)
            response.raise_for_status()
            rows.extend(_parse_openweather_items(response.json().get("list", [])))
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Circuit breaker: one failure skips the rest of this run's OpenWeather chunks.
            logger.warning(
                "OpenWeather %s %s..%s failed (%s); skipping all remaining OpenWeather "
                "chunks for this run",
                city.name, chunk_start, chunk_end, _describe_error(exc),
            )
            break

    if not rows:
        return empty_frame()
    return _hourly_openweather(pd.DataFrame(rows))


def _hourly_openweather(df: pd.DataFrame) -> pd.DataFrame:
    """Floor to the hour: average pollutant duplicates, keep the first AQI category."""
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.floor("h")
    df = df.sort_values("timestamp", kind="stable")
    value_cols = [c for c in df.columns if c != "timestamp"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")

    aqi_col = OWM_PREFIX + "aqi_index"
    agg = {c: ("first" if c == aqi_col else "mean") for c in value_cols}
    out = df.groupby("timestamp", as_index=False).agg(agg)
    if aqi_col in out:
        out[aqi_col] = out[aqi_col].astype("Int64")
    return out
