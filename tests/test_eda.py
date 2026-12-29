"""Tests for src.eda.analysis on small synthetic frames (no Hopsworks, no API calls)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.eda import analysis as A

TARGETS = {
    "aqi": "om_us_aqi", "temperature": "om_temperature_2m", "precipitation": "om_precipitation",
    "humidity": "om_relative_humidity_2m", "uv": "om_uv_index",
    "wind_speed": "om_wind_speed_10m", "wind_direction": "om_wind_direction_10m",
}
CFG = {
    "cities": [{"name": "karachi", "latitude": 24.86, "longitude": 67.0,
                "timezone": "Asia/Karachi"}],
    "targets": TARGETS,
    "features": {"circular_targets": ["om_wind_direction_10m"]},
    "imputation": {"flag_suffix": "_imputed"},
}


def _frame(hours: int = 24 * 10, start: str = "2024-01-01") -> pd.DataFrame:
    ts = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    hour = ts.hour.to_numpy()
    daily = np.sin(2 * np.pi * hour / 24)           # repeats every 24 h exactly
    df = pd.DataFrame({"city": "karachi", "timestamp": ts,
                       "om_us_aqi": 100 + 20 * daily, "om_temperature_2m": 25 + 5 * daily,
                       "om_precipitation": 0.0, "om_relative_humidity_2m": 60 + 10 * daily,
                       "om_uv_index": np.clip(5 * daily, 0, None),
                       "om_wind_speed_10m": 10 + 2 * daily, "om_wind_direction_10m": 200.0})
    for col in TARGETS.values():
        df[f"{col}_imputed"] = False
    return df


def test_local_time_uses_city_timezone() -> None:
    out = A.add_local_time(_frame(hours=3), CFG)
    assert list(out["local_hour"]) == [5, 6, 7]     # UTC+5
    assert out["local_time"].dt.tz is None


def test_completeness_counts_missing_hours_and_longest_gap() -> None:
    df = _frame(hours=48).drop(index=[10, 11, 12, 30])
    row = A.completeness(df).iloc[0]
    assert row["expected_hours"] == 48 and row["missing_hours"] == 4
    assert row["longest_gap_hours"] == 3


def test_imputed_share() -> None:
    df = _frame(hours=100)
    df.loc[:9, "om_us_aqi_imputed"] = True
    t = A.imputed_share(df, CFG).set_index("target")
    assert t.loc["aqi", "imputed_hours"] == 10 and t.loc["aqi", "imputed_pct"] == 10.0
    assert t.loc["uv", "imputed_hours"] == 0


def test_persistence_is_perfect_on_daily_periodic_series_and_skips_imputed() -> None:
    df = _frame()
    df.loc[100:109, "om_us_aqi_imputed"] = True
    df.loc[150, "om_us_aqi"] = 999.0                # corrupt, but flagged imputed -> excluded
    df.loc[150, "om_us_aqi_imputed"] = True
    b = A.persistence_baseline(df, CFG).set_index("target")
    assert b.loc["temperature", "rmse"] == pytest.approx(0, abs=1e-9)
    assert b.loc["temperature", "r2"] == pytest.approx(1.0)
    assert b.loc["temperature", "n"] == len(df) - 24
    assert b.loc["aqi", "n"] == len(df) - 24 - 11   # imputed hours excluded as targets
    assert np.isnan(b.loc["wind_direction", "r2"])


def test_persistence_angular_error_wraps_around() -> None:
    df = _frame(hours=48)
    df["om_wind_direction_10m"] = np.where(df.index < 24, 355.0, 5.0)
    b = A.persistence_baseline(df, CFG).set_index("target")
    assert b.loc["wind_direction", "mae"] == pytest.approx(10.0)   # not 350


def test_rain_24h_is_trailing_sum_and_heat_index_added() -> None:
    df = _frame(hours=30)
    df.loc[0, "om_precipitation"] = 2.0
    df.loc[5, "om_precipitation"] = 3.0
    out = A.add_derived(df, CFG)
    assert out.loc[5, "rain_24h"] == 5.0
    assert out.loc[23, "rain_24h"] == 5.0
    assert out.loc[24, "rain_24h"] == 3.0          # hour 0 left the 24 h window
    assert out["heat_index"].notna().all()


def test_exceedances_hours_days_and_ops() -> None:
    df = A.add_local_time(_frame(hours=48), CFG)
    df["om_us_aqi"] = 50.0
    df.loc[[0, 1, 30], "om_us_aqi"] = 160.0
    alerts = {"aqi": {"column": "om_us_aqi", "op": ">", "levels": [100, 150, 200]},
              "cold": {"column": "om_temperature_2m", "op": "<", "levels": [100]}}
    e = A.exceedances(df, alerts).set_index(["alert", "rule"])
    assert e.loc[("aqi", "> 100"), "hours"] == 3
    assert e.loc[("aqi", "> 100"), "days"] == 2
    assert e.loc[("aqi", "> 200"), "hours"] == 0
    assert e.loc[("cold", "< 100"), "hours"] == 48


def test_wind_rose_sectors_wrap_north_and_sum_to_100() -> None:
    rose = A.wind_rose_table(pd.Series([355.0, 5.0, 90.0, 180.0]), pd.Series([3.0, 12.0, 50.0, 7.0]),
                             sectors=4, speed_bins=[0, 5, 10])
    assert rose.loc[0.0].sum() == pytest.approx(50.0)  # 355° and 5° are both north
    assert rose.loc[90.0, ">=10"] == pytest.approx(25.0)
    assert rose.to_numpy().sum() == pytest.approx(100.0)


def test_lag_autocorr_and_adf_on_periodic_series() -> None:
    s = A.analysis_series(_frame(), CFG)
    assert set(s) >= {"aqi", "wind_direction_sin", "wind_direction_cos"}
    assert A.lag_autocorr({"aqi": s["aqi"]})["aqi"] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(size=500))
    assert bool(A.adf_table({"noise": noise}).loc[0, "stationary"]) is True


def test_split_ranges_cover_all_rows_without_overlap() -> None:
    df = _frame(hours=24 * 5, start="2024-12-30")
    r = A.split_ranges(df, {"train_end": "2024-12-31", "validation_end": "2025-01-01"})
    assert list(r["rows"]) == [48, 24, 48] and r["rows"].sum() == len(df)
    assert r.loc[1, "start"] == pd.Timestamp("2025-01-01", tz="UTC")


def test_save_summary_is_valid_json(tmp_path) -> None:
    path = A.save_summary({"df": pd.DataFrame({"a": [1.0, np.nan]}), "n": np.int64(3),
                           "t": pd.Timestamp("2024-01-01", tz="UTC"), "ok": np.bool_(True)},
                          tmp_path / "x" / "s.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"df": [{"a": 1.0}, {"a": None}], "n": 3,
                    "t": "2024-01-01T00:00:00+00:00", "ok": True}
