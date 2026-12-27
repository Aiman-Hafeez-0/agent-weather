"""Tests for src.features.engineering. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    build_features,
    heat_index_c,
    wind_components,
    wind_direction_from_uv,
)

TARGETS = {
    "aqi": "om_us_aqi",
    "temperature": "om_temperature_2m",
    "precipitation": "om_precipitation",
    "humidity": "om_relative_humidity_2m",
    "uv": "om_uv_index",
    "wind_speed": "om_wind_speed_10m",
    "wind_direction": "om_wind_direction_10m",
}
CFG = {
    "cities": [
        {"name": "karachi", "latitude": 24.86, "longitude": 67.0, "timezone": "Asia/Karachi"},
        {"name": "lahore", "latitude": 31.52, "longitude": 74.36, "timezone": "Asia/Karachi"},
    ],
    "targets": TARGETS,
    "features": {
        "lags_hours": [1, 2, 3, 6, 12, 24],
        "rolling_windows_hours": [3, 6, 24],
        "diff_hours": [1, 3, 24],
        "circular_targets": ["om_wind_direction_10m"],
        "day_hours": [6, 18],
        "weekend_days": [5, 6],
    },
}


def _raw(city: str = "karachi", hours: int = 72, offset: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    df = pd.DataFrame({"city": city, "timestamp": ts})
    for col in TARGETS.values():
        df[col] = rng.uniform(1, 100, hours) + offset
    df["om_wind_direction_10m"] = rng.uniform(0, 360, hours)
    df["om_relative_humidity_2m"] = rng.uniform(10, 95, hours)
    return df


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("city", "timestamp") and c not in TARGETS.values()]


def test_changing_a_future_value_never_changes_past_features() -> None:
    raw = _raw()
    base = build_features(raw, CFG)
    t0 = 40
    changed = raw.copy()
    for col in TARGETS.values():
        changed.loc[t0:, col] = changed.loc[t0:, col] * 7 + 123  # rewrite the "future"
    after = build_features(changed, CFG)

    cols = _feature_cols(base)
    pd.testing.assert_frame_equal(base.loc[: t0 - 1, cols], after.loc[: t0 - 1, cols])
    # sanity: the change does reach features at and after t0
    assert not base.loc[t0:, "om_us_aqi_lag_1h"].equals(after.loc[t0:, "om_us_aqi_lag_1h"])


def test_lags_rolling_and_diffs_are_correct() -> None:
    raw = _raw()
    raw["om_us_aqi"] = np.arange(72, dtype=float)
    out = build_features(raw, CFG)

    for k in CFG["features"]["lags_hours"]:
        lag = out[f"om_us_aqi_lag_{k}h"]
        assert lag.iloc[:k].isna().all()
        assert (lag.iloc[k:] == np.arange(72 - k)).all()
    assert out.loc[30, "om_us_aqi_roll_mean_3h"] == pytest.approx((28 + 29 + 30) / 3)
    assert np.isnan(out.loc[1, "om_us_aqi_roll_mean_3h"])  # window not full yet
    assert out.loc[30, "om_us_aqi_roll_std_24h"] == pytest.approx(np.arange(7, 31).std(ddof=1))
    assert out.loc[30, "om_us_aqi_diff_24h"] == 24.0
    assert out.loc[30, "om_us_aqi_diff_1h"] == 1.0


def test_lag_uses_time_not_row_position_when_hours_are_missing() -> None:
    raw = _raw()
    raw["om_us_aqi"] = np.arange(72, dtype=float)
    gappy = raw.drop(index=[10, 11]).reset_index(drop=True)
    out = build_features(gappy, CFG).set_index("timestamp")

    assert len(out) == 70  # missing hours are not added to the output
    ts12 = pd.Timestamp("2024-01-01 12:00", tz="UTC")
    assert np.isnan(out.loc[ts12, "om_us_aqi_lag_1h"])  # 11:00 is missing
    assert out.loc[ts12, "om_us_aqi_lag_3h"] == 9.0


def test_multi_city_does_not_leak_across_cities() -> None:
    a = _raw("karachi", offset=0, seed=1)
    b = _raw("lahore", offset=1000, seed=2)
    combined = build_features(pd.concat([b, a], ignore_index=True), CFG)

    for name, raw in (("karachi", a), ("lahore", b)):
        alone = build_features(raw, CFG)
        together = combined[combined["city"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(alone, together)
    first_lahore = combined[combined["city"] == "lahore"].iloc[0]
    assert np.isnan(first_lahore["om_us_aqi_lag_1h"])


def test_wind_uv_round_trips_to_direction() -> None:
    direction = pd.Series([0.0, 45.0, 90.0, 180.0, 270.0, 359.0, 12.5])
    speed = pd.Series([10.0, 5.0, 20.0, 1.0, 7.5, 3.0, 40.0])
    u, v = wind_components(speed, direction)

    back = wind_direction_from_uv(u, v)
    err = np.abs((back - direction + 180) % 360 - 180)
    assert (err < 1e-9).all()
    assert np.allclose(np.hypot(u, v), speed)
    # northerly wind (from 0°) blows towards the south: v < 0, u ~ 0
    assert v[0] < 0 and abs(u[0]) < 1e-12


def test_wind_uv_features_in_frame_round_trip() -> None:
    out = build_features(_raw(), CFG)
    back = wind_direction_from_uv(out["wind_u"], out["wind_v"])
    err = np.abs((back - out["om_wind_direction_10m"] + 180) % 360 - 180)
    assert (err < 1e-9).all()


def test_wind_direction_uses_sin_cos_for_history_features() -> None:
    out = build_features(_raw(), CFG)
    assert "om_wind_direction_10m_sin_lag_1h" in out
    assert "om_wind_direction_10m_cos_roll_mean_24h" in out
    assert "om_wind_direction_10m_lag_1h" not in out


def test_heat_index_matches_nws_values() -> None:
    temp_c = pd.Series([(90 - 32) * 5 / 9, (100 - 32) * 5 / 9, 20.0])
    rh = pd.Series([70.0, 40.0, 50.0])
    hi = heat_index_c(temp_c, rh)
    hi_f = hi * 9 / 5 + 32
    assert hi_f[0] == pytest.approx(106, abs=1.0)   # NWS table: 90 °F, 70 % -> 106 °F
    assert hi_f[1] == pytest.approx(109, abs=1.0)   # NWS table: 100 °F, 40 % -> 109 °F
    assert hi[2] == pytest.approx(19.6, abs=0.5)    # mild: simple formula, close to air temp


def test_time_features_use_local_time() -> None:
    out = build_features(_raw(), CFG)
    first = out.iloc[0]  # 2024-01-01 00:00 UTC = 05:00 in Karachi (UTC+5), Monday
    assert first["hour"] == 5
    assert first["day_of_week"] == 0 and not first["is_weekend"]
    assert first["hour_sin"] == pytest.approx(np.sin(2 * np.pi * 5 / 24))
    assert out.loc[out["day_of_week"] == 5, "is_weekend"].all()


def test_is_day_from_uv_or_local_hour() -> None:
    raw = _raw()
    raw["om_uv_index"] = 0.0
    raw.loc[0, "om_uv_index"] = 0.5  # 05:00 local but UV > 0 -> day
    out = build_features(raw, CFG)
    assert out.loc[0, "is_day"]
    assert out.loc[out["hour"].between(6, 18), "is_day"].all()
    assert not out.loc[(out["hour"] > 18) | (out["hour"] < 5), "is_day"].any()


def test_no_target_columns_created_and_rows_preserved() -> None:
    raw = _raw()
    out = build_features(raw, CFG)
    assert len(out) == len(raw)
    assert not any("target" in c or "lead" in c or "ahead" in c for c in out.columns)
    pd.testing.assert_frame_equal(out[raw.columns], raw)


def test_unknown_city_is_rejected() -> None:
    with pytest.raises(ValueError, match="multan"):
        build_features(_raw("multan"), CFG)
