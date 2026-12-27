"""Causal imputation of the merged hourly table.

Strategy
--------
Every Open-Meteo (``om_``) column and every target column is imputed per column,
in the order below. Only values from the same hour or earlier are ever used, so
the hourly job and the historical backfill produce identical results.

1. **Forward-fill short gaps.** A missing hour takes the last observed value, for
   at most ``ffill_max_hours`` (default 3) consecutive hours after it. The value
   is carried forward, never interpolated: interpolation would need the next
   observed value, which lies in the future. In a longer gap only the first
   ``ffill_max_hours`` hours are filled here. Measuring the gap's full length
   first would also need future information, which the hourly job does not have.
2. **Secondary source.** Hours still missing in an Open-Meteo pollutant column
   take the OpenWeather value for the same hour (both in µg/m³):

   - om_pm2_5            -> owm_pm2_5
   - om_pm10             -> owm_pm10
   - om_ozone            -> owm_o3
   - om_nitrogen_dioxide -> owm_no2
   - om_sulphur_dioxide  -> owm_so2
   - om_carbon_monoxide  -> owm_co

   If OpenWeather returned no data, this step is skipped and logged.
3. **Same hour on previous days.** Hours still missing take the value at the same
   hour 1 day earlier, else 2 days earlier, and so on up to
   ``same_hour_lookback_days`` (default 7). Only values available after steps 1-2
   are used, so values filled in this step are never copied forward again.

Hours that are still missing after step 3 stay NaN.

Flags
-----
For every target column, ``<col>_imputed`` is True where the source had no value
and one of the steps filled it. ``n_imputed`` is the number of imputed targets
in the row. Imputed target values are never used as training labels.

The report has one row per imputed column with the hours originally missing,
the hours filled by each step, and the hours still missing afterwards.
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping

import pandas as pd

logger = logging.getLogger(__name__)

OM_PREFIX = "om_"
DEFAULT_FLAG_SUFFIX = "_imputed"
DEFAULT_SECONDARY_MAP: dict[str, str] = {
    "om_pm2_5": "owm_pm2_5",
    "om_pm10": "owm_pm10",
    "om_ozone": "owm_o3",
    "om_nitrogen_dioxide": "owm_no2",
    "om_sulphur_dioxide": "owm_so2",
    "om_carbon_monoxide": "owm_co",
}
REPORT_COLUMNS = ["column", "missing", "ffill", "secondary", "same_hour", "remaining"]


def _check_hourly(timestamps: pd.Series) -> None:
    """Raise unless ``timestamps`` are unique and exactly one hour apart."""
    steps = timestamps.diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("impute() needs a complete, sorted hourly index (use merge_sources)")


def _ffill(s: pd.Series, limit: int) -> pd.Series:
    """Step 1: carry the last value forward for at most ``limit`` hours."""
    return s.ffill(limit=limit) if limit > 0 else s


def _secondary(
    s: pd.Series, df: pd.DataFrame, col: str, secondary_map: Mapping[str, str]
) -> pd.Series:
    """Step 2: fill from the mapped OpenWeather column for the same hour."""
    sec_col = secondary_map.get(col)
    if sec_col is None:
        return s
    if sec_col not in df or df[sec_col].notna().sum() == 0:
        logger.info("No secondary data in %s; step 2 skipped for %s", sec_col, col)
        return s
    secondary = pd.to_numeric(df[sec_col], errors="coerce").astype("float64")
    return s.fillna(secondary)


def _same_hour(s: pd.Series, max_days: int) -> pd.Series:
    """Step 3: fill from the same hour 1..``max_days`` days earlier (nearest first)."""
    result = s.copy()
    for days in range(1, max_days + 1):
        result = result.fillna(s.shift(24 * days))
    return result


def _filled(before: pd.Series, after: pd.Series) -> int:
    return int((before.isna() & after.notna()).sum())


def impute(
    df: pd.DataFrame,
    target_cols: Iterable[str],
    ffill_limit: int,
    seasonal_max_days: int,
    *,
    secondary_map: Mapping[str, str] | None = None,
    flag_suffix: str = DEFAULT_FLAG_SUFFIX,
    columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute gaps causally (see module docstring) and flag imputed targets.

    Args:
        df: Merged hourly frame with a complete ``timestamp`` column.
        target_cols: Target column names; each gets a ``<col><flag_suffix>`` flag.
        ffill_limit: Step 1, maximum hours to carry a value forward.
        seasonal_max_days: Step 3, maximum days to look back for the same hour.
        secondary_map: Step 2, Open-Meteo column -> OpenWeather column. ``None``
            uses ``DEFAULT_SECONDARY_MAP``; an empty mapping disables step 2.
        flag_suffix: Suffix of the flag columns.
        columns: Columns to impute. Defaults to all ``om_`` columns plus the targets.

    Returns:
        ``(imputed_frame, report)``. The report lists, per column, the hours
        missing, filled by each step, and still missing.

    Raises:
        ValueError: If a target column is missing or the index is not hourly.
    """
    targets = list(target_cols)
    absent = [c for c in targets if c not in df]
    if absent:
        raise ValueError(f"Target columns not in frame: {absent}")
    secondary_map = DEFAULT_SECONDARY_MAP if secondary_map is None else dict(secondary_map)

    out = df.sort_values("timestamp").reset_index(drop=True)
    _check_hourly(out["timestamp"])
    if columns is None:
        cols = [c for c in out.columns if c.startswith(OM_PREFIX)]
        cols += [t for t in targets if t not in cols]
    else:
        cols = list(columns)

    rows = []
    for col in cols:
        original = pd.to_numeric(out[col], errors="coerce").astype("float64")
        step1 = _ffill(original, ffill_limit)
        step2 = _secondary(step1, out, col, secondary_map)
        step3 = _same_hour(step2, seasonal_max_days)
        out[col] = step3
        rows.append({
            "column": col,
            "missing": int(original.isna().sum()),
            "ffill": _filled(original, step1),
            "secondary": _filled(step1, step2),
            "same_hour": _filled(step2, step3),
            "remaining": int(step3.isna().sum()),
        })
        if col in targets:
            out[col + flag_suffix] = original.isna() & step3.notna()

    flag_cols = [t + flag_suffix for t in targets]
    out["n_imputed"] = out[flag_cols].sum(axis=1).astype("int64") if flag_cols else 0
    return out, pd.DataFrame(rows, columns=REPORT_COLUMNS)
