"""Feature pipeline: raw data -> validation -> features -> Hopsworks feature groups.

Usage (repo root):

    python -m src.pipelines.feature_pipeline --mode backfill [--source parquet|api] [--cities karachi]
    python -m src.pipelines.feature_pipeline --mode hourly   [--cities karachi]

Both modes validate the raw rows first, then build features from the valid rows
only, so a bad value never reaches its neighbours' lags or rolling windows.

* ``backfill``: inserts every row into both groups. ``--source parquet`` (default)
  reads ``<paths.raw_dir>/<city>.parquet`` (written by ``python -m src.ingestion.backfill``);
  ``--source api`` fetches ``backfill.start_date`` up to now with ``run_ingestion``
  (for CI runners without local files).
* ``hourly``: runs ``run_ingestion`` for the recent past up to now, then inserts
  only rows newer than the latest timestamp already stored for the city.

Inserts are idempotent: rows already stored are filtered out, and every insert is
an upsert on the primary key ``(city, timestamp)``, so re-running the same hour
never duplicates rows. Inserts are sent in batches (``hopsworks.insert``), each
retried with backoff; if a batch still fails the run exits with code 1.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from src.common.config import PROJECT_ROOT, City, get_cities, load_config, setup_logging
from src.common.hopsworks_client import get_feature_group, get_feature_store
from src.common.http import make_session
from src.features.engineering import build_features
from src.features.validation import validate
from src.ingestion.pipeline import ensure_openweather_columns, resolve_as_of, run_ingestion

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers


def hourly_history_hours(cfg: dict[str, Any]) -> int:
    """Hours of raw history the hourly mode ingests.

    Covers the longest look-back of features and of imputation step 3, plus a margin.
    """
    longest = max(
        cfg["features"]["required_history_hours"],
        cfg["imputation"]["same_hour_lookback_days"] * 24,
    )
    return longest + cfg["feature_pipeline"]["hourly_margin_hours"]


# Read errors that mean "the group exists but nothing was written yet" (delta-format
# offline store). Any other read error is a real failure and must stop the run.
_EMPTY_GROUP_MESSAGES = ("no delta logs found", "no data has been written yet")


class InsertError(RuntimeError):
    """A batch could not be written to a feature group after all retries."""


def _is_empty_group_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(m in message for m in _EMPTY_GROUP_MESSAGES)


def latest_timestamp(fg: Any, city: str) -> pd.Timestamp | None:
    """Latest stored timestamp for ``city`` in ``fg``; ``None`` if the group is empty.

    Only a group that was never saved (``id`` is ``None``) or the "no delta logs /
    no data has been written yet" read error count as empty.

    Raises:
        Exception: Any other read error, unchanged, so the run fails instead of
            silently re-inserting everything.
    """
    name = getattr(fg, "name", "feature group")
    if getattr(fg, "id", 0) is None:  # get_or_create returned a group not yet saved
        logger.info("%s has not been created yet; treating it as empty", name)
        return None
    try:
        stored = fg.select(["city", "timestamp"]).filter(fg.city == city).read()
    except Exception as exc:
        if _is_empty_group_error(exc):
            logger.info("%s has no data yet; treating it as empty", name)
            return None
        logger.error("Could not read latest timestamp of %s for %s: %s: %s",
                     name, city, type(exc).__name__, exc)
        raise
    if stored is None or len(stored) == 0:
        return None
    return pd.to_datetime(stored["timestamp"], utc=True).max()


def to_insert_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with ``timestamp`` cast to microseconds (the store's precision)."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.as_unit("us")
    return out


def _insert_batch(fg: Any, batch: pd.DataFrame, wait: bool, label: str,
                  retries: int, backoff: float) -> None:
    """Upsert one batch, retrying up to ``retries`` extra times with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            fg.insert(batch, operation="upsert", wait=wait)
            return
        except Exception as exc:  # noqa: BLE001 - network/storage errors vary by engine
            if attempt == retries:
                raise InsertError(f"{label} failed after {retries + 1} attempts: "
                                  f"{type(exc).__name__}: {exc}") from exc
            delay = backoff * 2 ** attempt
            logger.warning("%s failed (attempt %d/%d: %s: %s); retrying in %.0fs",
                           label, attempt + 1, retries + 1, type(exc).__name__, exc, delay)
            time.sleep(delay)


def insert_rows(fg: Any, df: pd.DataFrame, wait: bool, cfg: dict[str, Any]) -> int:
    """Upsert ``df`` into ``fg`` in batches; return rows written (no-op when empty).

    Batch size, retries and backoff come from ``hopsworks.insert``. Batches are
    upserts on the primary key, so retrying a partly written batch is safe.

    Raises:
        InsertError: If any batch still fails after its retries.
    """
    if df.empty:
        return 0
    ins = cfg["hopsworks"].get("insert") or {}
    size = int(ins.get("batch_rows", 5000))
    retries = int(ins.get("retries", 3))
    backoff = float(ins.get("backoff_seconds", 5))
    name = getattr(fg, "name", "fg")
    data = to_insert_frame(df)
    n_batches = -(-len(data) // size)
    written = 0
    for i in range(n_batches):
        batch = data.iloc[i * size:(i + 1) * size]
        label = f"{name} batch {i + 1}/{n_batches}"
        started = time.perf_counter()
        _insert_batch(fg, batch, wait, label, retries, backoff)
        written += len(batch)
        logger.info("%s: wrote %d rows (%d/%d) in %.1fs", label, len(batch), written,
                    len(data), time.perf_counter() - started)
    return written


def insert_new_rows(fg: Any, df: pd.DataFrame, city: str, wait: bool,
                    cfg: dict[str, Any]) -> int:
    """Insert only rows newer than the latest stored timestamp for ``city``."""
    latest = latest_timestamp(fg, city)
    new = df if latest is None else df[df["timestamp"] > latest]
    logger.info("%s %s: latest stored %s, %d new of %d rows",
                getattr(fg, "name", "fg"), city, latest, len(new), len(df))
    return insert_rows(fg, new, wait, cfg)


def canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """``city``, ``timestamp``, then the other columns sorted by name.

    A feature group's schema is fixed by its first insert, so every insert must
    send the same columns whatever the source (old parquet file or live ingestion).
    """
    keys = ["city", "timestamp"]
    return df[keys + sorted(c for c in df.columns if c not in keys)]


def _prepare(raw: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Complete the schema, validate raw rows, then build features from the valid rows."""
    valid = validate(ensure_openweather_columns(raw, cfg), cfg)
    return canonical_columns(valid), canonical_columns(build_features(valid, cfg))


# --------------------------------------------------------------------------- modes


def _backfill_raw_from_parquet(cfg: dict[str, Any], city: City) -> pd.DataFrame | None:
    """Read ``<paths.raw_dir>/<city>.parquet``; ``None`` (logged) if missing."""
    path = PROJECT_ROOT / cfg["paths"]["raw_dir"] / f"{city.name}.parquet"
    if not path.exists():
        logger.error("%s: %s not found; run `python -m src.ingestion.backfill` first "
                     "or use --source api", city.name, path)
        return None
    return pd.read_parquet(path)


def run_backfill(
    cfg: dict[str, Any],
    cities: list[City],
    fs: Any,
    source: str = "parquet",
    session: requests.Session | None = None,
    owm_session: requests.Session | None = None,
    as_of: pd.Timestamp | None = None,
    start: date | None = None,
    end: date | None = None,
) -> list[dict[str, Any]]:
    """Insert each city's full history into both feature groups.

    Args:
        source: ``parquet`` reads ``<paths.raw_dir>/<city>.parquet``; ``api`` fetches
            ``start`` up to ``as_of`` with :func:`run_ingestion` (needs ``session``),
            e.g. on a CI runner without local files.
        start: First day for ``api`` (default ``backfill.start_date``).
        end: Last day for ``api``, inclusive up to 23:00 UTC (default: up to ``as_of``,
            i.e. now). Never later than ``as_of``.

    Returns:
        Per-city stats; a city whose parquet file is missing is skipped (and logged).

    Raises:
        InsertError: If any insert batch fails after its retries.
    """
    if source not in ("parquet", "api"):
        raise ValueError(f"Unknown backfill source: {source}")
    if source == "api" and session is None:
        raise ValueError("--source api needs an HTTP session")
    if source == "parquet" and (start or end):
        raise ValueError("--start/--end apply to --source api only")
    now = resolve_as_of(as_of)
    if source == "api":
        start = start or date.fromisoformat(str(cfg["backfill"]["start_date"]))
        if end is not None:
            now = min(now, pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23))
        if start > now.date():
            raise ValueError(f"start {start} is after end {now.date()}")
    raw_fg, feat_fg = get_feature_group(fs, cfg, "raw"), get_feature_group(fs, cfg, "features")
    wait = bool(cfg["hopsworks"].get("wait_for_insert_job", False))
    stats = []
    for city in cities:
        started = time.perf_counter()
        if source == "api":
            logger.info("%s: fetching history %s .. %s from the APIs", city.name, start, now)
            raw, _report = run_ingestion(cfg, city, start, now.date(), session,
                                         owm_session=owm_session, as_of=now)
        else:
            raw = _backfill_raw_from_parquet(cfg, city)
            if raw is None:
                continue
        valid, features = _prepare(raw, cfg)
        n_raw = insert_rows(raw_fg, valid, wait, cfg)
        n_feat = insert_rows(feat_fg, features, wait, cfg)
        stats.append(_log_stats(city.name, "backfill", raw, valid, n_raw, n_feat, started))
    return stats


def run_hourly(
    cfg: dict[str, Any],
    cities: list[City],
    fs: Any,
    session: requests.Session,
    owm_session: requests.Session | None = None,
    as_of: pd.Timestamp | None = None,
) -> list[dict[str, Any]]:
    """Ingest the recent past up to ``as_of`` and insert rows not yet stored."""
    raw_fg, feat_fg = get_feature_group(fs, cfg, "raw"), get_feature_group(fs, cfg, "features")
    wait = bool(cfg["hopsworks"].get("wait_for_insert_job", False))
    now = resolve_as_of(as_of)
    start = (now - timedelta(hours=hourly_history_hours(cfg))).date()
    stats = []
    for city in cities:
        started = time.perf_counter()
        raw, _report = run_ingestion(cfg, city, start, now.date(), session,
                                     owm_session=owm_session, as_of=now)
        valid, features = _prepare(raw, cfg)
        n_raw = insert_new_rows(raw_fg, valid, city.name, wait, cfg)
        n_feat = insert_new_rows(feat_fg, features, city.name, wait, cfg)
        stats.append(_log_stats(city.name, "hourly", raw, valid, n_raw, n_feat, started))
    return stats


def _log_stats(city: str, mode: str, raw: pd.DataFrame, valid: pd.DataFrame,
               n_raw: int, n_feat: int, started: float) -> dict[str, Any]:
    stats = {"city": city, "mode": mode, "fetched": len(raw), "validated": len(valid),
             "inserted_raw": n_raw, "inserted_features": n_feat,
             "seconds": round(time.perf_counter() - started, 1)}
    logger.info("%s %s: fetched %d, validated %d, inserted raw %d / features %d in %.1fs",
                city, mode, stats["fetched"], stats["validated"], n_raw, n_feat,
                stats["seconds"])
    return stats


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Insert raw data and features into Hopsworks.")
    parser.add_argument("--mode", choices=["backfill", "hourly"], required=True)
    parser.add_argument("--cities", nargs="+", help="City names from config.yaml (default: all)")
    parser.add_argument("--source", choices=["parquet", "api"], default="parquet",
                        help="Backfill input: local data/raw parquet files (default) or "
                             "fetch history from the APIs with run_ingestion")
    parser.add_argument("--start", type=date.fromisoformat,
                        help="Backfill --source api: first day, YYYY-MM-DD "
                             "(default: backfill.start_date)")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="Backfill --source api: last day, YYYY-MM-DD (default: now)")
    parser.add_argument("--wait", action="store_true",
                        help="Wait for materialization jobs (overrides hopsworks.wait_for_insert_job)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the selected mode for the selected cities.

    Exits with code 1 unless every city was processed and every batch was written.
    """
    args = parse_args(argv)
    if (args.start or args.end) and (args.mode != "backfill" or args.source != "api"):
        raise SystemExit("--start/--end need --mode backfill --source api")
    cfg = load_config()
    setup_logging(cfg)
    started = time.perf_counter()
    if args.wait:
        cfg["hopsworks"]["wait_for_insert_job"] = True
    cities = get_cities(cfg, args.cities)
    fs = get_feature_store(cfg)
    session = make_session(cfg)
    owm_session = make_session(cfg, cfg["openweather"].get("http"))
    try:
        if args.mode == "backfill":
            stats = run_backfill(cfg, cities, fs, source=args.source, session=session,
                                 owm_session=owm_session, start=args.start, end=args.end)
        else:
            stats = run_hourly(cfg, cities, fs, session, owm_session=owm_session)
    except InsertError as exc:
        logger.error("Feature pipeline (%s) FAILED: %s", args.mode, exc)
        raise SystemExit(1) from exc
    done = {s["city"] for s in stats}
    missing = [c.name for c in cities if c.name not in done]
    if missing:
        logger.error("Feature pipeline (%s) FAILED: no data written for %s", args.mode, missing)
        raise SystemExit(1)
    logger.info("Feature pipeline (%s) finished: all batches written for %s in %.1fs",
                args.mode, sorted(done), time.perf_counter() - started)


if __name__ == "__main__":
    main()
