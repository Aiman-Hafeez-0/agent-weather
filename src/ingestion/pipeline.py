"""One ingestion run for one city: fetch -> merge -> impute.

``run_ingestion`` is the single entry point shared by the backfill and the hourly job.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any

import pandas as pd
import requests

from src.common.config import City, env
from src.common.http import make_session
from src.ingestion import sources
from src.ingestion.impute import impute
from src.ingestion.merge import hourly_index, merge_sources

logger = logging.getLogger(__name__)


def _fetch_openweather(
    cfg: dict[str, Any], city: City, start: date | str, end: date | str,
    session: requests.Session | None,
) -> pd.DataFrame | None:
    """Fetch the secondary source, or return ``None`` if it is disabled or empty."""
    owm_cfg = cfg["openweather"]
    if not owm_cfg.get("enabled"):
        logger.info("OpenWeather disabled in config; secondary source skipped")
        return None
    session = session or make_session(cfg, owm_cfg.get("http"))
    frame = sources.fetch_openweather_air(
        session, city, start, end, env("OPENWEATHER_API_KEY"), owm_cfg["chunk_days"],
        url=owm_cfg["air_pollution_history_url"],
    )
    if frame.empty or len(frame.columns) <= 1:
        logger.warning(
            "OpenWeather returned no data for %s %s..%s; secondary-source imputation skipped",
            city.name, start, end,
        )
        return None
    return frame


def ensure_openweather_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add any missing ``openweather.columns`` as empty columns, so the schema is stable.

    ``owm_aqi_index`` is a nullable integer (``Int64``); the pollutants are floats.
    Unexpected extra ``owm_`` columns are kept but logged.
    """
    expected = list(cfg["openweather"].get("columns") or [])
    out = df.copy()
    for col in expected:
        if col not in out:
            out[col] = pd.Series(pd.NA if col == "owm_aqi_index" else float("nan"),
                                 index=out.index,
                                 dtype="Int64" if col == "owm_aqi_index" else "float64")
    extra = [c for c in out.columns if c.startswith("owm_") and c not in expected]
    if extra:
        logger.warning("Unexpected OpenWeather columns %s; add them to openweather.columns", extra)
    return out


def resolve_as_of(as_of: datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    """Return ``as_of`` as a UTC timestamp; ``None`` means now, floored to the hour."""
    if as_of is None:
        return pd.Timestamp.now(tz="UTC").floor("h")
    ts = pd.Timestamp(as_of)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def drop_future_rows(
    df: pd.DataFrame, as_of: datetime | pd.Timestamp | None = None
) -> pd.DataFrame:
    """Drop rows with ``timestamp > as_of`` (see :func:`resolve_as_of`) and log how many."""
    cutoff = resolve_as_of(as_of)
    future = df["timestamp"] > cutoff
    if future.any():
        logger.info("Dropped %d rows after as_of %s (not yet observed)", int(future.sum()), cutoff)
    if future.all():
        logger.warning("No rows at or before as_of %s", cutoff)
    return df.loc[~future].reset_index(drop=True)


def run_ingestion(
    cfg: dict[str, Any],
    city: City,
    start: date | str,
    end: date | str,
    session: requests.Session,
    owm_session: requests.Session | None = None,
    as_of: datetime | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch all sources for ``start..end`` (inclusive UTC days), merge and impute.

    Rows with ``timestamp > as_of`` are dropped before imputation, so forecast
    values for hours that have not happened yet are never stored as observations.

    Args:
        cfg: Loaded configuration.
        city: City to ingest.
        start: First day.
        end: Last day (inclusive).
        session: Shared session for Open-Meteo.
        owm_session: Fail-fast OpenWeather session; built from
            ``openweather.http`` in the config if not given.
        as_of: Latest hour to keep (UTC; a naive value is read as UTC).
            Defaults to now, floored to the hour.

    Returns:
        ``(df, report)``: one row per UTC hour with ``city``, ``timestamp``,
        ``om_``/``owm_`` columns, ``<target>_imputed`` flags and ``n_imputed``;
        and the per-column imputation report.
    """
    om = cfg["open_meteo"]
    imp = cfg["imputation"]
    chunk_days = cfg["backfill"]["chunk_days"]

    frames = [
        sources.fetch_open_meteo_weather(
            session, city, start, end, om["weather_variables"], chunk_days,
            om["recent_days_cutoff"],
            historical_url=om["historical_url"], forecast_url=om["forecast_url"],
        ),
        sources.fetch_open_meteo_air(
            session, city, start, end, om["air_variables"], chunk_days,
            url=om["air_quality_url"],
        ),
    ]
    owm_frame = _fetch_openweather(cfg, city, start, end, owm_session)
    if owm_frame is not None:
        frames.append(owm_frame)

    merged = drop_future_rows(merge_sources(hourly_index(start, end), frames), as_of)
    merged = ensure_openweather_columns(merged, cfg)
    secondary_map = imp.get("secondary_map") if imp.get("fill_from_secondary", True) else {}
    df, report = impute(
        merged,
        list(cfg["targets"].values()),
        imp["ffill_max_hours"],
        imp["same_hour_lookback_days"],
        secondary_map=secondary_map,
        flag_suffix=imp.get("flag_suffix", "_imputed"),
    )
    df.insert(0, "city", city.name)
    return df, report
