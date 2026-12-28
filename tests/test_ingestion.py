"""Tests for merge, impute and the ingestion pipeline. All data is synthetic; no API calls."""

from __future__ import annotations

import logging
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from src.common.config import City
from src.ingestion import pipeline, sources
from src.ingestion.impute import impute
from src.ingestion.merge import hourly_index, merge_sources
from src.ingestion.sources import date_chunks

CITY = City(name="karachi", latitude=24.8607, longitude=67.0011, timezone="Asia/Karachi")


def _frame(index: pd.DatetimeIndex, **cols: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": index, **cols})


# ----------------------------------------------------------------- date_chunks


def test_date_chunks_cover_range_without_gaps_or_overlap() -> None:
    chunks = date_chunks(date(2023, 1, 1), date(2023, 12, 31), 90)
    assert chunks[0][0] == date(2023, 1, 1)
    assert chunks[-1][1] == date(2023, 12, 31)
    for (_, prev_end), (next_start, _) in zip(chunks, chunks[1:]):
        assert (next_start - prev_end).days == 1
    assert all((end - start).days < 90 for start, end in chunks)


def test_date_chunks_single_day() -> None:
    assert date_chunks("2024-01-01", "2024-01-01", 30) == [(date(2024, 1, 1), date(2024, 1, 1))]


# ----------------------------------------------------------------- merge


def test_hourly_index_is_complete_utc() -> None:
    idx = hourly_index("2024-01-01", "2024-01-03")
    assert len(idx) == 72
    assert idx[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert idx[-1] == pd.Timestamp("2024-01-03 23:00", tz="UTC")
    assert (idx.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert idx.name == "timestamp"


def test_hourly_index_rejects_reversed_range() -> None:
    with pytest.raises(ValueError):
        hourly_index("2024-01-02", "2024-01-01")


def test_merge_keeps_missing_hours_as_nan_rows() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    weather = _frame(idx.delete([5, 6]), om_temperature_2m=[20.0] * 22)  # hours 5-6 absent
    air = _frame(idx[:12], om_us_aqi=[100.0] * 12)  # second half absent
    empty_owm = sources.empty_frame()

    merged = merge_sources(idx, [weather, air, empty_owm])

    assert len(merged) == 24
    assert merged["timestamp"].tolist() == list(idx)
    assert merged.loc[[5, 6], "om_temperature_2m"].isna().all()
    assert merged["om_temperature_2m"].notna().sum() == 22
    assert merged.loc[12:, "om_us_aqi"].isna().all()


def test_merge_aligns_timestamp_resolution_and_drops_outside_hours() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    extra = pd.date_range("2024-01-01", periods=30, freq="h", tz="UTC").astype("datetime64[s, UTC]")
    merged = merge_sources(idx, [pd.DataFrame({"timestamp": extra, "om_x": range(30)})])
    assert len(merged) == 24
    assert merged["om_x"].tolist() == list(range(24))


def test_merge_rejects_duplicate_columns() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    a = _frame(idx, om_x=[1.0] * 24)
    with pytest.raises(ValueError, match="om_x"):
        merge_sources(idx, [a, a])


# ----------------------------------------------------------------- impute


def _impute(df: pd.DataFrame, targets: list[str], **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    return impute(df, targets, ffill_limit=3, seasonal_max_days=7, **kw)


def test_ffill_carries_value_and_does_not_interpolate() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    values = [float(v) for v in range(24)]
    values[4:6] = [np.nan, np.nan]  # 2-hour gap between 3.0 and 6.0
    out, report = _impute(_frame(idx, om_temperature_2m=values), ["om_temperature_2m"])

    assert out.loc[4:5, "om_temperature_2m"].tolist() == [3.0, 3.0]  # not 4.0, 5.0
    row = report.set_index("column").loc["om_temperature_2m"]
    assert (row["missing"], row["ffill"], row["secondary"], row["same_hour"]) == (2, 2, 0, 0)


def test_long_gap_uses_secondary_after_ffill_limit() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    om = [10.0] * 24
    om[6:14] = [np.nan] * 8  # 8-hour gap
    owm = [float(100 + h) for h in range(24)]
    out, report = _impute(_frame(idx, om_pm2_5=om, owm_pm2_5=owm), ["om_pm2_5"])

    assert out.loc[6:8, "om_pm2_5"].tolist() == [10.0] * 3  # step 1, limit 3
    assert out.loc[9:13, "om_pm2_5"].tolist() == owm[9:14]  # step 2, same hour
    assert out["owm_pm2_5"].tolist() == owm  # secondary column itself is untouched
    row = report.set_index("column").loc["om_pm2_5"]
    assert (row["ffill"], row["secondary"], row["same_hour"], row["remaining"]) == (3, 5, 0, 0)


def test_same_hour_previous_day_when_no_secondary() -> None:
    idx = hourly_index("2024-01-01", "2024-01-03")
    temps = [float(h % 24) for h in range(72)]  # value = hour of day
    temps[50:58] = [np.nan] * 8  # day 3, hours 02-09
    out, report = _impute(_frame(idx, om_temperature_2m=temps), ["om_temperature_2m"])

    assert out.loc[50:52, "om_temperature_2m"].tolist() == [1.0] * 3  # ffill from 01:00
    assert out.loc[53:57, "om_temperature_2m"].tolist() == [5.0, 6.0, 7.0, 8.0, 9.0]  # day before
    row = report.set_index("column").loc["om_temperature_2m"]
    assert (row["ffill"], row["secondary"], row["same_hour"]) == (3, 0, 5)


def test_same_hour_looks_back_more_than_one_day_but_not_past_limit() -> None:
    idx = hourly_index("2024-01-01", "2024-01-10")
    s = [float(h % 24) for h in range(240)]
    s[24:48] = [np.nan] * 24  # day 2 fully missing
    s[48 + 12] = np.nan  # day 3 12:00 missing; day 2 12:00 also missing -> use day 1
    s[48 + 11] = np.nan
    s[48 + 10] = np.nan
    s[48 + 9] = np.nan  # gap 09-12 on day 3; ffill covers 09-11, 12:00 needs day 1
    out, _ = impute(_frame(idx, om_x=s), ["om_x"], ffill_limit=3, seasonal_max_days=2)
    assert out.loc[60, "om_x"] == 12.0  # from 2 days back

    out_short, report = impute(_frame(idx, om_x=s), ["om_x"], ffill_limit=3, seasonal_max_days=1)
    assert np.isnan(out_short.loc[60, "om_x"])  # 1 day back is also missing; stays NaN
    assert report.loc[0, "remaining"] > 0


def test_imputation_never_uses_future_values() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    s = [np.nan] * 3 + [5.0] * 21  # leading gap: only future values exist
    out, report = _impute(_frame(idx, om_x=s), ["om_x"])
    assert out.loc[:2, "om_x"].isna().all()
    assert report.loc[0, "remaining"] == 3


def test_flags_and_n_imputed_count_only_filled_targets() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    t = [20.0] * 24
    h = [50.0] * 24
    feat = [1.0] * 24
    t[3] = np.nan          # imputed target
    h[3] = np.nan          # imputed target, same row
    h[10] = np.nan         # imputed target
    feat[15] = np.nan      # imputed feature: no flag, not counted
    df = _frame(idx, om_t=t, om_h=h, om_feat=feat)

    out, _ = _impute(df, ["om_t", "om_h"])

    assert out["om_t_imputed"].sum() == 1
    assert out["om_h_imputed"].sum() == 2
    assert "om_feat_imputed" not in out
    assert out.loc[3, "n_imputed"] == 2
    assert out.loc[10, "n_imputed"] == 1
    assert out.loc[15, "n_imputed"] == 0
    assert out["n_imputed"].sum() == 3
    assert out["om_feat"].notna().all()


def test_unfilled_target_is_not_flagged() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    t = [np.nan] + [20.0] * 23  # first hour: nothing in the past to fill from
    out, _ = _impute(_frame(idx, om_t=t), ["om_t"])
    assert np.isnan(out.loc[0, "om_t"])
    assert not out.loc[0, "om_t_imputed"]


def test_secondary_step_skipped_and_logged_without_openweather(
    caplog: pytest.LogCaptureFixture,
) -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    om = [10.0] * 24
    om[6:14] = [np.nan] * 8
    with caplog.at_level(logging.INFO):
        out, report = _impute(_frame(idx, om_pm2_5=om), ["om_pm2_5"])
    row = report.set_index("column").loc["om_pm2_5"]
    assert (row["ffill"], row["secondary"]) == (3, 0)
    assert "step 2 skipped for om_pm2_5" in caplog.text


def test_impute_rejects_non_hourly_index() -> None:
    idx = hourly_index("2024-01-01", "2024-01-01").delete(5)
    with pytest.raises(ValueError, match="hourly"):
        _impute(_frame(idx, om_t=[1.0] * 23), ["om_t"])


# ----------------------------------------------------------------- pipeline


CFG = {
    "backfill": {"chunk_days": 90},
    "open_meteo": {
        "historical_url": "h", "forecast_url": "f", "air_quality_url": "a",
        "recent_days_cutoff": 5,
        "weather_variables": ["temperature_2m"], "air_variables": ["us_aqi", "pm2_5"],
    },
    "openweather": {"enabled": True, "chunk_days": 30, "air_pollution_history_url": "o",
                    "http": {"retries": 2, "timeout_seconds": 20}},
    "imputation": {"ffill_max_hours": 3, "fill_from_secondary": True,
                   "same_hour_lookback_days": 7, "flag_suffix": "_imputed",
                   "secondary_map": {"om_pm2_5": "owm_pm2_5"}},
    "targets": {"aqi": "om_us_aqi", "temperature": "om_temperature_2m"},
}


def _mock_sources(monkeypatch: pytest.MonkeyPatch, owm: pd.DataFrame) -> pd.DatetimeIndex:
    idx = hourly_index("2024-01-01", "2024-01-01")
    temp = [25.0] * 24
    temp[2] = np.nan
    pm = [40.0] * 24
    pm[10:18] = [np.nan] * 8
    monkeypatch.setattr(sources, "fetch_open_meteo_weather",
                        lambda *a, **k: _frame(idx, om_temperature_2m=temp))
    monkeypatch.setattr(sources, "fetch_open_meteo_air",
                        lambda *a, **k: _frame(idx.delete(20), om_us_aqi=[90.0] * 23,
                                               om_pm2_5=pm[:20] + pm[21:]))
    monkeypatch.setattr(sources, "fetch_openweather_air", lambda *a, **k: owm)
    return idx


def test_run_ingestion_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = hourly_index("2024-01-01", "2024-01-01")
    owm = _frame(idx, owm_pm2_5=[70.0] * 24)
    _mock_sources(monkeypatch, owm)

    df, report = pipeline.run_ingestion(CFG, CITY, "2024-01-01", "2024-01-01", session=None,
                                        owm_session=object())

    assert list(df.columns[:2]) == ["city", "timestamp"]
    assert (df["city"] == "karachi").all()
    assert len(df) == 24
    assert df.loc[13:17, "om_pm2_5"].tolist() == [70.0] * 5  # secondary used
    assert df.loc[2, "om_temperature_2m_imputed"]
    assert df.loc[20, "om_us_aqi_imputed"]  # missing hour from merge, ffilled
    assert df["n_imputed"].sum() == 2
    assert set(report["column"]) == {"om_temperature_2m", "om_us_aqi", "om_pm2_5"}


def test_run_ingestion_without_openweather_data(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _mock_sources(monkeypatch, sources.empty_frame())

    with caplog.at_level(logging.INFO):
        df, report = pipeline.run_ingestion(CFG, CITY, "2024-01-01", "2024-01-01",
                                            session=None, owm_session=object())

    assert len(df) == 24
    assert not any(c.startswith("owm_") for c in df.columns)
    row = report.set_index("column").loc["om_pm2_5"]
    assert row["secondary"] == 0
    assert row["same_hour"] == 0  # only one day of data: nothing to look back on
    assert row["remaining"] == 5
    assert "OpenWeather returned no data" in caplog.text


# ----------------------------------------------------------------- as_of (no future rows)


def test_run_ingestion_drops_rows_after_as_of(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _mock_sources(monkeypatch, sources.empty_frame())
    as_of = pd.Timestamp("2024-01-01 09:00", tz="UTC")

    with caplog.at_level(logging.INFO):
        df, _ = pipeline.run_ingestion(CFG, CITY, "2024-01-01", "2024-01-01", session=None,
                                       owm_session=object(), as_of=as_of)

    assert len(df) == 10  # 00:00..09:00 inclusive
    assert df["timestamp"].max() == as_of
    assert "Dropped 14 rows after as_of" in caplog.text


def test_imputation_never_sees_rows_after_as_of(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = hourly_index("2024-01-01", "2024-01-02")
    temp = [20.0] * 48
    temp[10:13] = [np.nan] * 3          # gap right before as_of (12:00)
    temp[13:] = [99.0] * 35             # "forecast" values after as_of
    monkeypatch.setattr(sources, "fetch_open_meteo_weather",
                        lambda *a, **k: _frame(idx, om_temperature_2m=temp))
    monkeypatch.setattr(sources, "fetch_open_meteo_air",
                        lambda *a, **k: _frame(idx, om_us_aqi=[90.0] * 48, om_pm2_5=[40.0] * 48))
    monkeypatch.setattr(sources, "fetch_openweather_air", lambda *a, **k: sources.empty_frame())

    seen: list[pd.DataFrame] = []
    real_impute = pipeline.impute

    def spy(df: pd.DataFrame, *args, **kwargs):
        seen.append(df.copy())
        return real_impute(df, *args, **kwargs)

    monkeypatch.setattr(pipeline, "impute", spy)
    as_of = pd.Timestamp("2024-01-01 12:00", tz="UTC")

    df, _ = pipeline.run_ingestion(CFG, CITY, "2024-01-01", "2024-01-02", session=None,
                                   owm_session=object(), as_of=as_of)

    assert seen[0]["timestamp"].max() == as_of
    assert 99.0 not in seen[0]["om_temperature_2m"].tolist()
    assert df.loc[10:12, "om_temperature_2m"].tolist() == [20.0] * 3  # filled from the past only
    assert 99.0 not in df["om_temperature_2m"].tolist()


def test_resolve_as_of_defaults_and_timezones() -> None:
    now = pipeline.resolve_as_of()
    assert now == now.floor("h") and str(now.tz) == "UTC"
    assert pipeline.resolve_as_of(datetime(2024, 1, 1, 9)) == pd.Timestamp("2024-01-01 09:00", tz="UTC")
    pkt = pd.Timestamp("2024-01-01 14:00", tz="Asia/Karachi")  # UTC+5
    assert pipeline.resolve_as_of(pkt) == pd.Timestamp("2024-01-01 09:00", tz="UTC")


def test_default_as_of_keeps_past_ranges_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_sources(monkeypatch, sources.empty_frame())
    df, _ = pipeline.run_ingestion(CFG, CITY, "2024-01-01", "2024-01-01", session=None,
                                   owm_session=object())
    assert len(df) == 24


def test_run_ingestion_adds_empty_openweather_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_sources(monkeypatch, sources.empty_frame())
    cfg = {**CFG, "openweather": {**CFG["openweather"],
                                  "columns": ["owm_aqi_index", "owm_pm2_5", "owm_o3"]}}
    df, _ = pipeline.run_ingestion(cfg, CITY, "2024-01-01", "2024-01-01", session=None,
                                   owm_session=object())
    assert {"owm_aqi_index", "owm_pm2_5", "owm_o3"} <= set(df.columns)
    assert df["owm_pm2_5"].isna().all() and df["owm_pm2_5"].dtype == "float64"
    assert str(df["owm_aqi_index"].dtype) == "Int64"
