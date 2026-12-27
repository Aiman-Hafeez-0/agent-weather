"""Merge per-source frames onto a complete hourly UTC index (one row per hour)."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

logger = logging.getLogger(__name__)


def hourly_index(start: date | str, end: date | str) -> pd.DatetimeIndex:
    """Every UTC hour from ``start`` 00:00 to ``end`` 23:00 (inclusive).

    Args:
        start: First day.
        end: Last day (inclusive).

    Returns:
        A tz-aware (UTC) hourly ``DatetimeIndex`` named ``timestamp``.

    Raises:
        ValueError: If ``end`` is before ``start``.
    """
    first = pd.Timestamp(pd.Timestamp(start).date(), tz="UTC")
    last = pd.Timestamp(pd.Timestamp(end).date(), tz="UTC") + pd.Timedelta(hours=23)
    if last < first:
        raise ValueError(f"end ({end}) is before start ({start})")
    return pd.date_range(first, last, freq="h", name="timestamp")


def _prepare(frame: pd.DataFrame, dtype: object) -> pd.DataFrame:
    """Align a source frame's timestamp dtype with the index and drop duplicate hours."""
    frame = frame.copy()
    frame["timestamp"] = frame["timestamp"].astype(dtype)
    duplicates = frame["timestamp"].duplicated(keep="last")
    if duplicates.any():
        logger.warning("Dropping %d duplicate timestamps from a source frame", duplicates.sum())
        frame = frame[~duplicates]
    return frame


def merge_sources(index: pd.DatetimeIndex, frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Left-join every source frame onto ``index`` by ``timestamp``.

    Hours missing from a source become NaN; hours outside ``index`` are dropped.

    Args:
        index: Complete hourly index from :func:`hourly_index`.
        frames: Source frames, each with a ``timestamp`` column (may be empty).

    Returns:
        One row per index hour: ``timestamp`` followed by all source columns.

    Raises:
        ValueError: If two frames share a value column name.
    """
    merged = pd.DataFrame({"timestamp": index})
    for frame in frames:
        overlap = (set(frame.columns) & set(merged.columns)) - {"timestamp"}
        if overlap:
            raise ValueError(f"Columns present in more than one source: {sorted(overlap)}")
        merged = merged.merge(_prepare(frame, index.dtype), on="timestamp", how="left")
    return merged
