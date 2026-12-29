"""EDA computations on the ``weather_raw`` feature group (no plotting here).

All time-of-day / season analysis uses each city's **local** time (columns added by
:func:`add_local_time`); storage stays in UTC. Imputed target values are excluded
wherever a target is scored (CLAUDE.md: never evaluate/train on imputed targets).
"""

from __future__ import annotations

import json
import logging
import operator
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.features.engineering import heat_index_c

logger = logging.getLogger(__name__)

OPS: dict[str, Callable[[Any, Any], Any]] = {
    ">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le,
}


# --------------------------------------------------------------------------- loading


def load_raw(cfg: dict[str, Any], fs: Any) -> pd.DataFrame:
    """Read the whole ``weather_raw`` feature group, sorted by city and UTC timestamp."""
    from src.common.hopsworks_client import get_feature_group

    df = get_feature_group(fs, cfg, "raw").read()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["city", "timestamp"]).reset_index(drop=True)


def add_local_time(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add local-time columns per city: ``local_time`` (naive), hour, dow, month, date, year."""
    tz_by_city = {c["name"]: c["timezone"] for c in cfg["cities"]}
    out = df.copy()
    local = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    for city, idx in out.groupby("city").groups.items():
        tz = tz_by_city.get(city, "UTC")
        local.loc[idx] = out.loc[idx, "timestamp"].dt.tz_convert(tz).dt.tz_localize(None)
    out["local_time"] = local
    out["local_hour"] = local.dt.hour
    out["local_dow"] = local.dt.dayofweek
    out["local_month"] = local.dt.month
    out["local_date"] = local.dt.date
    out["local_year"] = local.dt.year
    return out


def add_derived(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add ``heat_index`` (°C) and ``rain_24h`` (trailing 24 h precipitation sum, mm)."""
    t = cfg["targets"]
    out = df.copy()
    out["heat_index"] = heat_index_c(out[t["temperature"]].astype(float),
                                     out[t["humidity"]].astype(float))
    rain = []
    for _city, g in out.groupby("city", sort=False):
        s = g.set_index("timestamp")[t["precipitation"]].astype(float)
        rain.append(pd.Series(s.rolling("24h").sum().to_numpy(), index=g.index))
    out["rain_24h"] = pd.concat(rain)
    return out


def hourly_series(df: pd.DataFrame, col: str, city: str | None = None) -> pd.Series:
    """``col`` on a complete hourly UTC grid (missing hours = NaN) for one city."""
    g = df if city is None else df[df["city"] == city]
    s = g.set_index("timestamp")[col].astype(float)
    return s.asfreq("h")


def analysis_series(df: pd.DataFrame, cfg: dict[str, Any],
                    city: str | None = None) -> dict[str, pd.Series]:
    """Hourly series per target used for ACF/ADF; circular targets become sin/cos."""
    circular = set(cfg["features"]["circular_targets"])
    out: dict[str, pd.Series] = {}
    for name, col in cfg["targets"].items():
        s = hourly_series(df, col, city)
        if col in circular:
            rad = np.deg2rad(s)
            out[f"{name}_sin"], out[f"{name}_cos"] = np.sin(rad), np.cos(rad)
        else:
            out[name] = s
    return out


# --------------------------------------------------------------------------- 0. verify


def completeness(df: pd.DataFrame) -> pd.DataFrame:
    """Per city: first/last hour, expected vs present hours, missing hours, longest gap."""
    rows = []
    for city, g in df.groupby("city"):
        ts = g["timestamp"].drop_duplicates().sort_values()
        expected = int((ts.iloc[-1] - ts.iloc[0]) / pd.Timedelta(hours=1)) + 1
        gaps = ts.diff().dropna() / pd.Timedelta(hours=1) - 1
        rows.append({"city": city, "first": ts.iloc[0], "last": ts.iloc[-1],
                     "rows": len(g), "expected_hours": expected,
                     "missing_hours": expected - len(ts),
                     "completeness_pct": round(100 * len(ts) / expected, 3),
                     "longest_gap_hours": int(gaps.max()) if len(gaps) else 0})
    return pd.DataFrame(rows)


def imputed_share(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per target: imputed hours and their share (%), from ``<col><flag_suffix>``."""
    suffix = cfg["imputation"]["flag_suffix"]
    rows = []
    for name, col in cfg["targets"].items():
        flag = f"{col}{suffix}"
        n = int(df[flag].fillna(False).astype(bool).sum()) if flag in df else 0
        rows.append({"target": name, "column": col, "imputed_hours": n,
                     "imputed_pct": round(100 * n / max(len(df), 1), 3),
                     "missing_values": int(df[col].isna().sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 1. stats


def summary_stats(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Mean, std, min, max, skew and % zeros per target (circular mean for directions)."""
    circular = set(cfg["features"]["circular_targets"])
    rows = []
    for name, col in cfg["targets"].items():
        s = df[col].astype(float).dropna()
        row = {"target": name, "column": col, "count": len(s), "mean": s.mean(),
               "std": s.std(), "min": s.min(), "max": s.max(), "skew": s.skew(),
               "pct_zeros": 100 * (s == 0).mean()}
        if col in circular:
            rad = np.deg2rad(s)
            row["circular_mean"] = float(np.mod(np.rad2deg(
                np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())), 360))
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# --------------------------------------------------------------------------- 3-4. seasonality


def rain_by_month(df: pd.DataFrame, col: str, threshold: float) -> pd.DataFrame:
    """Per local month: % of rainy hours (``> threshold``) and mean rainy-hour amount."""
    rainy = df[col] > threshold
    out = df.assign(rainy=rainy).groupby("local_month").agg(
        hours=("rainy", "size"), rainy_hours=("rainy", "sum"))
    out["pct_rainy"] = 100 * out["rainy_hours"] / out["hours"]
    out["mean_rainy_amount_mm"] = df[rainy].groupby("local_month")[col].mean()
    return out.round(3)


def profiles(df: pd.DataFrame, col: str) -> dict[str, pd.Series]:
    """Mean of ``col`` by local hour, day of week (Mon = 0) and month."""
    return {key: df.groupby(f"local_{key}")[col].mean() for key in ("hour", "dow", "month")}


def hour_month_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Mean of ``col`` per local hour (rows) x month (columns)."""
    return df.pivot_table(index="local_hour", columns="local_month", values=col, aggfunc="mean")


# --------------------------------------------------------------------------- 5-6. ACF / ADF


def lag_autocorr(series: dict[str, pd.Series], lag: int = 24) -> dict[str, float]:
    """Autocorrelation at ``lag`` hours of each hourly series (missing pairs skipped)."""
    return {name: round(float(s.autocorr(lag=lag)), 4) for name, s in series.items()}


def adf_table(series: dict[str, pd.Series], alpha: float = 0.05) -> pd.DataFrame:
    """Augmented Dickey-Fuller test per series (AIC lag selection).

    Short gaps are linearly interpolated first so the test sees a regular grid.
    """
    from statsmodels.tsa.stattools import adfuller

    rows = []
    for name, s in series.items():
        x = s.interpolate(limit_direction="both").dropna()
        stat, p, used_lag, nobs, crit, _ = adfuller(x.to_numpy(), autolag="AIC",
                                                    result_object=False)
        rows.append({"series": name, "adf_stat": round(stat, 3), "p_value": float(f"{p:.3g}"),
                     "used_lag": used_lag, "nobs": nobs, "crit_5pct": round(crit["5%"], 3),
                     "stationary": bool(p < alpha)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 7. relationships


def binned_means(df: pd.DataFrame, x: str, y: str, bins: int = 20) -> pd.DataFrame:
    """Mean, 25th/75th percentile of ``y`` per quantile bin of ``x``."""
    d = df[[x, y]].dropna()
    d = d.assign(bin=pd.qcut(d[x], q=bins, duplicates="drop"))
    g = d.groupby("bin", observed=True)
    return pd.DataFrame({"x": g[x].mean(), "mean": g[y].mean(),
                         "q25": g[y].quantile(0.25), "q75": g[y].quantile(0.75),
                         "n": g.size()}).reset_index(drop=True)


def wind_rose_table(direction: pd.Series, speed: pd.Series, sectors: int,
                    speed_bins: list[float]) -> pd.DataFrame:
    """Share of hours (%) per direction sector (rows, centre degrees) x speed bin (columns)."""
    d = pd.DataFrame({"dir": direction, "spd": speed}).dropna()
    width = 360 / sectors
    sector = np.floor(np.mod(d["dir"] + width / 2, 360) / width).astype(int)
    edges = list(speed_bins) + [np.inf]
    labels = [f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in zip(edges, edges[1:])]
    spd = pd.cut(d["spd"], bins=edges, labels=labels, right=False, include_lowest=True)
    table = pd.crosstab(sector, spd, normalize=True) * 100
    table = table.reindex(index=range(sectors), columns=labels, fill_value=0.0)
    table.index = table.index * width
    return table


# --------------------------------------------------------------------------- 8. alerts


def exceedances(df: pd.DataFrame, alerts: dict[str, Any]) -> pd.DataFrame:
    """Hours and local days per local year on which each alert level was exceeded.

    ``df`` needs :func:`add_local_time` and :func:`add_derived` columns. ``days`` counts
    local dates with at least one exceeding hour; ``coverage_days`` is how many local
    dates of that year are in the data (partial years have fewer).
    """
    coverage = df.groupby("local_year")["local_date"].nunique()
    hours_per_year = df.groupby("local_year").size()
    rows = []
    for name, rule in alerts.items():
        values = df[rule["column"]].astype(float)
        for level_no, level in enumerate(rule["levels"], start=1):
            hit = OPS[rule["op"]](values, level).fillna(False)
            g = df[hit].groupby("local_year")
            hours, days = g.size(), g["local_date"].nunique()
            for year in coverage.index:
                rows.append({"alert": name, "column": rule["column"],
                             "rule": f"{rule['op']} {level:g}", "level": level_no,
                             "year": int(year), "hours": int(hours.get(year, 0)),
                             "days": int(days.get(year, 0)),
                             "pct_hours": round(100 * hours.get(year, 0) / hours_per_year[year], 2),
                             "coverage_days": int(coverage[year])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 9. baseline


def regression_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and R² (no scikit-learn needed)."""
    err = pred - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")}


def persistence_baseline(df: pd.DataFrame, cfg: dict[str, Any],
                         horizon_hours: int = 24) -> pd.DataFrame:
    """Persistence forecast (value ``horizon_hours`` ago) scored per target, all cities pooled.

    Hours whose target is imputed (``<col>_imputed``) or whose lagged value is missing
    are excluded. Circular targets are scored on the angular error in degrees
    (R² is not defined for angles and is reported as NaN).
    """
    suffix = cfg["imputation"]["flag_suffix"]
    circular = set(cfg["features"]["circular_targets"])
    rows = []
    for name, col in cfg["targets"].items():
        ys, preds = [], []
        for city in df["city"].unique():
            s = hourly_series(df, col, city)
            flag = f"{col}{suffix}"
            if flag in df:
                imputed = hourly_series(df.assign(**{flag: df[flag].fillna(False).astype(float)}),
                                        flag, city).fillna(0).astype(bool)
                s_target = s.mask(imputed)
            else:
                s_target = s
            pred = s.shift(horizon_hours)
            ok = s_target.notna() & pred.notna()
            ys.append(s_target[ok].to_numpy())
            preds.append(pred[ok].to_numpy())
        y, p = np.concatenate(ys), np.concatenate(preds)
        if col in circular:
            ang = np.abs(np.mod(p - y + 180, 360) - 180)
            scores = {"rmse": float(np.sqrt((ang ** 2).mean())), "mae": float(ang.mean()),
                      "r2": float("nan")}
        else:
            scores = regression_scores(y, p)
        rows.append({"target": name, "column": col, "n": len(y), **scores})
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- 10. split


def split_ranges(df: pd.DataFrame, split_cfg: dict[str, Any]) -> pd.DataFrame:
    """Train / validation / test UTC ranges and row counts from ``split`` config dates."""
    train_end = pd.Timestamp(split_cfg["train_end"], tz="UTC") + pd.Timedelta(hours=23)
    val_end = pd.Timestamp(split_cfg["validation_end"], tz="UTC") + pd.Timedelta(hours=23)
    ts = df["timestamp"]
    parts = {"train": ts <= train_end, "validation": (ts > train_end) & (ts <= val_end),
             "test": ts > val_end}
    rows = []
    for name, mask in parts.items():
        sel = ts[mask]
        rows.append({"split": name, "start": sel.min(), "end": sel.max(), "rows": int(mask.sum()),
                     "pct": round(100 * mask.mean(), 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- output


def to_jsonable(obj: Any) -> Any:
    """Convert DataFrames, numpy scalars, timestamps and NaN into JSON-safe values."""
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(obj) else pd.Timestamp(obj).isoformat()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def save_summary(summary: dict[str, Any], path: Path) -> Path:
    """Write ``summary`` as pretty JSON (parent folders created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    logger.info("Saved EDA summary to %s", path)
    return path
