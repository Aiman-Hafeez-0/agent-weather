"""Model-ready features from the raw ingested hourly frame.

All features are causal: the value at hour ``t`` uses only hours ``<= t``. They are
computed per city, on a complete hourly grid, sorted by timestamp:

1. Time features from **local** time (city timezone from config): ``hour``,
   ``day_of_week`` (Monday = 0), ``month``, ``day_of_year``, ``is_weekend``, and
   sin/cos encodings of hour and day of year.
2. Lags of each target: ``<col>_lag_<k>h`` = value ``k`` hours earlier.
3. Rolling mean/std of each target over windows that end at the current hour:
   ``<col>_roll_mean_<w>h``, ``<col>_roll_std_<w>h`` (NaN until the window is full).
4. Rate of change: ``<col>_diff_<k>h`` = value now minus value ``k`` hours earlier.
5. Derived: wind ``wind_u``/``wind_v`` components in km/h (meteorological
   convention: direction is where the wind blows *from*; ``u`` east, ``v`` north),
   ``heat_index`` (NWS formula, °C), and
   ``is_day`` (UV index > 0, or local hour within ``features.day_hours``).

Circular targets (wind direction, in degrees) are encoded as ``<col>_sin`` and
``<col>_cos``; their lags, rolling stats and diffs use those components, because
averaging raw angles is wrong (the mean of 350° and 10° is not 180°).

Targets (values 24 h ahead) are **not** created here. They are created at
training time, because the newest 24 hours have no target yet.

Note for the hourly job: load at least the last ``features.required_history_hours``
(48) hours of raw data per city so the 24 h lags and rolling windows are complete,
run ``build_features``, then keep only the newest rows.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_cities

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- derived


def wind_components(speed: pd.Series, direction_deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return ``(u, v)`` from speed and the direction the wind blows from (degrees).

    ``u`` is positive towards the east and ``v`` towards the north, in the speed's units.
    """
    rad = np.deg2rad(direction_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def wind_direction_from_uv(u: pd.Series, v: pd.Series) -> pd.Series:
    """Inverse of :func:`wind_components`: direction (degrees, 0-360) the wind blows from."""
    return np.mod(np.rad2deg(np.arctan2(-u, -v)), 360.0)


def heat_index_c(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Heat index in °C from air temperature (°C) and relative humidity (%).

    Uses the US National Weather Service algorithm: Steadman's simple formula,
    switching to the Rothfusz regression (with its low/high humidity adjustments)
    when the simple estimate averaged with the temperature is at least 80 °F.
    """
    t = temp_c * 9.0 / 5.0 + 32.0
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    rothfusz = (
        -42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
        - 0.00683783 * t**2 - 0.05481717 * rh**2 + 0.00122874 * t**2 * rh
        + 0.00085282 * t * rh**2 - 0.00000199 * t**2 * rh**2
    )
    dry = (rh < 13) & (t >= 80) & (t <= 112)
    rothfusz = rothfusz - np.where(
        dry, ((13 - rh) / 4) * np.sqrt(np.clip((17 - np.abs(t - 95)) / 17, 0, None)), 0.0
    )
    humid = (rh > 85) & (t >= 80) & (t <= 87)
    rothfusz = rothfusz + np.where(humid, ((rh - 85) / 10) * ((87 - t) / 5), 0.0)
    hi_f = pd.Series(np.where((simple + t) / 2 >= 80, rothfusz, simple), index=temp_c.index)
    return (hi_f - 32.0) * 5.0 / 9.0


# --------------------------------------------------------------------------- per-city blocks


def _time_features(index: pd.DatetimeIndex, tz: str, weekend_days: list[int]) -> dict:
    """Calendar features from local time."""
    local = index.tz_convert(tz)
    hour = local.hour.to_numpy()
    doy = local.dayofyear.to_numpy()
    dow = local.dayofweek.to_numpy()
    return {
        "hour": hour,
        "day_of_week": dow,
        "month": local.month.to_numpy(),
        "day_of_year": doy,
        "is_weekend": np.isin(dow, weekend_days),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }


def _base_series(frame: pd.DataFrame, targets: list[str], circular: set[str]) -> dict:
    """Series that get lags/rolling/diffs: targets, with circular ones as sin/cos."""
    base: dict[str, pd.Series] = {}
    for col in targets:
        values = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        if col in circular:
            rad = np.deg2rad(values)
            base[f"{col}_sin"] = np.sin(rad)
            base[f"{col}_cos"] = np.cos(rad)
        else:
            base[col] = values
    return base


def _history_features(base: dict[str, pd.Series], fcfg: dict[str, Any]) -> dict:
    """Lags, rolling mean/std and differences; every window ends at the current hour."""
    feats: dict[str, pd.Series] = {}
    for name, s in base.items():
        for k in fcfg["lags_hours"]:
            feats[f"{name}_lag_{k}h"] = s.shift(k)
        for w in fcfg["rolling_windows_hours"]:
            roll = s.rolling(window=w, min_periods=w)
            feats[f"{name}_roll_mean_{w}h"] = roll.mean()
            feats[f"{name}_roll_std_{w}h"] = roll.std()
        for k in fcfg["diff_hours"]:
            feats[f"{name}_diff_{k}h"] = s - s.shift(k)
    return feats


def _derived_features(frame: pd.DataFrame, cfg: dict[str, Any], local_hour: np.ndarray) -> dict:
    """Wind u/v, heat index and is_day."""
    t, fcfg = cfg["targets"], cfg["features"]
    num = lambda c: pd.to_numeric(frame[c], errors="coerce").astype("float64")  # noqa: E731
    u, v = wind_components(num(t["wind_speed"]), num(t["wind_direction"]))
    first, last = fcfg["day_hours"]
    uv_up = num(t["uv"]).fillna(0) > 0
    return {
        "wind_u": u,
        "wind_v": v,
        "heat_index": heat_index_c(num(t["temperature"]), num(t["humidity"])),
        "is_day": uv_up.to_numpy() | ((local_hour >= first) & (local_hour <= last)),
    }


def _city_features(group: pd.DataFrame, tz: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """Features for one city. Missing hours are added for the computation, then removed."""
    fcfg = cfg["features"]
    targets = list(cfg["targets"].values())
    group = group.sort_values("timestamp")
    if group["timestamp"].duplicated().any():
        raise ValueError(f"Duplicate timestamps for city {group['city'].iloc[0]}")

    observed = group.set_index("timestamp")
    full = observed.asfreq("h")  # complete grid so shift(k) means exactly k hours
    if len(full) != len(observed):
        logger.info("%s: %d missing hours treated as NaN for features",
                    group["city"].iloc[0], len(full) - len(observed))

    time_feats = _time_features(full.index, tz, fcfg["weekend_days"])
    base = _base_series(full, targets, set(fcfg.get("circular_targets", [])))
    feats = {
        **time_feats,
        **{k: v for k, v in base.items() if k not in full.columns},
        **_history_features(base, fcfg),
        **_derived_features(full, cfg, time_feats["hour"]),
    }
    out = pd.concat([full, pd.DataFrame(feats, index=full.index)], axis=1)
    out = out.loc[observed.index].reset_index()
    return out[list(group.columns) + list(feats)]  # input columns first, in input order


# --------------------------------------------------------------------------- public


def build_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add causal, per-city features to the raw ingested frame.

    Args:
        df: Raw frame from ``run_ingestion`` (``city``, UTC ``timestamp``, source
            columns, ``<target>_imputed`` flags); one or more cities.
        cfg: Loaded configuration (``cities``, ``targets``, ``features``).

    Returns:
        All input columns plus the feature columns, sorted by city and timestamp.
        Rows are the same as the input's; no target (future) columns are added.

    Raises:
        ValueError: If a city is not configured, a target column is missing,
            or a city has duplicate timestamps.
    """
    missing = [c for c in cfg["targets"].values() if c not in df]
    if missing:
        raise ValueError(f"Target columns not in frame: {missing}")
    tz_by_city = {c.name: c.timezone for c in get_cities(cfg)}
    unknown = sorted(set(df["city"].unique()) - set(tz_by_city))
    if unknown:
        raise ValueError(f"Cities not in config: {unknown}")

    parts = [
        _city_features(group, tz_by_city[name], cfg)
        for name, group in df.groupby("city", sort=True)
    ]
    if not parts:
        return df.copy()
    return pd.concat(parts, ignore_index=True)
