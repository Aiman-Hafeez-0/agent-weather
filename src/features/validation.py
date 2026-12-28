"""Range checks before inserting into the Feature Store.

Each configured column must lie in ``[min, max]`` (``None`` = unbounded). Missing
values (NaN) pass: gaps are handled by imputation, not validation. Rows that
fail any check are logged and dropped; validation never raises on bad data.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _ranges_for(cfg_val: dict[str, Any], city: str) -> dict[str, list]:
    """Global ranges with per-city overrides applied."""
    ranges = dict(cfg_val.get("ranges") or {})
    ranges.update((cfg_val.get("city_ranges") or {}).get(city) or {})
    return ranges


def _out_of_range(values: pd.Series, low: float | None, high: float | None) -> pd.Series:
    """True where a value is present and outside ``[low, high]``."""
    bad = pd.Series(False, index=values.index)
    if low is not None:
        bad |= values < low
    if high is not None:
        bad |= values > high
    return bad & values.notna()


def _log_failures(df: pd.DataFrame, col: str, bad: pd.Series, bounds: list, limit: int) -> None:
    sample = df.loc[bad, ["city", "timestamp", col]].head(limit)
    logger.warning(
        "Validation: %d rows with %s outside %s, e.g.:\n%s",
        int(bad.sum()), col, bounds, sample.to_string(index=False),
    )


def validate(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Drop rows that fail the configured range checks.

    Args:
        df: Frame with ``city`` and ``timestamp`` columns; one or more cities.
        cfg: Loaded configuration (``validation`` section).

    Returns:
        The rows that pass every check, in the original order.
    """
    cfg_val = cfg.get("validation") or {}
    limit = int(cfg_val.get("max_logged_rows", 10))
    bad_rows = pd.Series(False, index=df.index)

    for city, rows in df.groupby("city", sort=False):
        for col, bounds in _ranges_for(cfg_val, city).items():
            if col not in rows:
                logger.debug("Validation: column %s not in frame; check skipped", col)
                continue
            low, high = bounds
            values = pd.to_numeric(rows[col], errors="coerce")
            bad = _out_of_range(values, low, high)
            if bad.any():
                _log_failures(rows, col, bad, bounds, limit)
                bad_rows.loc[bad[bad].index] = True

    if bad_rows.any():
        logger.warning("Validation dropped %d of %d rows", int(bad_rows.sum()), len(df))
    return df.loc[~bad_rows]
