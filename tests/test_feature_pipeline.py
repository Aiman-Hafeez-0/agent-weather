"""Tests for validation, the Hopsworks client and the feature pipeline. Hopsworks is mocked."""

from __future__ import annotations

import logging
import sys
import types
from datetime import date
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.common import hopsworks_client
from src.common.config import City
from src.features.validation import validate
from src.pipelines import feature_pipeline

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
    "cities": [{"name": "karachi", "latitude": 24.86, "longitude": 67.0,
                "timezone": "Asia/Karachi"}],
    "targets": TARGETS,
    "imputation": {"same_hour_lookback_days": 7},
    "features": {
        "lags_hours": [1, 24], "rolling_windows_hours": [3], "diff_hours": [1],
        "circular_targets": ["om_wind_direction_10m"], "day_hours": [6, 18],
        "weekend_days": [5, 6], "required_history_hours": 48,
    },
    "feature_pipeline": {"hourly_margin_hours": 24},
    "backfill": {"start_date": "2024-03-01"},
    "openweather": {"columns": ["owm_aqi_index", "owm_pm2_5", "owm_o3"]},
    "hopsworks": {
        "host": None, "wait_for_insert_job": False,
        "insert": {"batch_rows": 5000, "retries": 3, "backoff_seconds": 0},
        "primary_key": ["city", "timestamp"], "event_time": "timestamp",
        "feature_groups": {
            "raw": {"name": "weather_raw", "version": 1, "description": "raw"},
            "features": {"name": "weather_features", "version": 1, "description": "feat"},
        },
    },
    "validation": {
        "ranges": {
            "om_relative_humidity_2m": [0, 100], "om_us_aqi": [0, None],
            "om_uv_index": [0, None], "om_precipitation": [0, None],
            "om_wind_speed_10m": [0, None], "om_wind_direction_10m": [0, 360],
            "om_temperature_2m": [-10, 55],
        },
        "city_ranges": {},
        "max_logged_rows": 5,
    },
}
KARACHI = City("karachi", 24.86, 67.0, "Asia/Karachi")


def _raw(hours: int = 48, end: str | None = None, city: str = "karachi") -> pd.DataFrame:
    if end is None:
        ts = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    else:
        ts = pd.date_range(end=end, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({
        "city": city,
        "timestamp": ts,
        "om_us_aqi": 80.0,
        "om_temperature_2m": 25.0,
        "om_precipitation": 0.0,
        "om_relative_humidity_2m": 60.0,
        "om_uv_index": 2.0,
        "om_wind_speed_10m": 12.0,
        "om_wind_direction_10m": 200.0,
        "om_us_aqi_imputed": False,
        "n_imputed": 0,
    })


# ----------------------------------------------------------------- validation


@pytest.mark.parametrize("col,bad_value", [
    ("om_relative_humidity_2m", 101.0),
    ("om_relative_humidity_2m", -1.0),
    ("om_us_aqi", -5.0),
    ("om_uv_index", -0.1),
    ("om_precipitation", -0.2),
    ("om_wind_speed_10m", -1.0),
    ("om_wind_direction_10m", 361.0),
    ("om_wind_direction_10m", -1.0),
    ("om_temperature_2m", 56.0),
    ("om_temperature_2m", -11.0),
])
def test_validation_drops_out_of_range_rows(col: str, bad_value: float,
                                            caplog: pytest.LogCaptureFixture) -> None:
    df = _raw()
    df.loc[[3, 7], col] = bad_value
    with caplog.at_level(logging.WARNING):
        out = validate(df, CFG)
    assert len(out) == len(df) - 2
    assert not out.index.isin([3, 7]).any()
    assert col in caplog.text and "dropped 2 of 48" in caplog.text


def test_validation_keeps_boundaries_and_nan() -> None:
    df = _raw()
    df.loc[0, "om_relative_humidity_2m"] = 100.0
    df.loc[1, "om_wind_direction_10m"] = 360.0
    df.loc[2, "om_temperature_2m"] = -10.0
    df.loc[3, "om_us_aqi"] = np.nan  # gaps are not validation failures
    assert len(validate(df, CFG)) == len(df)


def test_validation_city_override_and_missing_column() -> None:
    cfg = {**CFG, "validation": {**CFG["validation"],
                                 "city_ranges": {"lahore": {"om_temperature_2m": [-20, 50]}}}}
    df = pd.concat([_raw(city="karachi"), _raw(city="lahore")], ignore_index=True)
    df["om_temperature_2m"] = -15.0  # bad for karachi, fine for lahore
    out = validate(df.drop(columns=["om_uv_index"]), cfg)  # missing column: check skipped
    assert set(out["city"]) == {"lahore"}


def test_validation_tolerates_non_numeric_values() -> None:
    df = _raw()
    df["om_us_aqi"] = df["om_us_aqi"].astype(object)
    df.loc[0, "om_us_aqi"] = "n/a"
    assert len(validate(df, CFG)) == len(df)


# ----------------------------------------------------------------- hopsworks client


def test_get_project_logs_in_once_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("hopsworks")
    fake.login = MagicMock(return_value=MagicMock(name="project"))
    monkeypatch.setitem(sys.modules, "hopsworks", fake)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "k")
    monkeypatch.setenv("HOPSWORKS_PROJECT", "agent_weather")
    hopsworks_client.reset_cache()
    try:
        fs1 = hopsworks_client.get_feature_store(CFG)
        fs2 = hopsworks_client.get_feature_store(CFG)
        assert fs1 is fs2
        fake.login.assert_called_once_with(host=None, project="agent_weather", api_key_value="k")
    finally:
        hopsworks_client.reset_cache()


@pytest.mark.parametrize("present,missing", [
    ("HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY"),
    ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"),
])
def test_get_project_requires_credentials(monkeypatch: pytest.MonkeyPatch,
                                          present: str, missing: str) -> None:
    fake = types.ModuleType("hopsworks")
    fake.login = MagicMock()
    monkeypatch.setitem(sys.modules, "hopsworks", fake)
    monkeypatch.setenv(present, "set")
    monkeypatch.delenv(missing, raising=False)
    hopsworks_client.reset_cache()
    with pytest.raises(RuntimeError, match=missing):
        hopsworks_client.get_project(CFG)
    fake.login.assert_not_called()


def test_feature_groups_use_config_and_get_or_create() -> None:
    fs = MagicMock()
    hopsworks_client.get_feature_group(fs, CFG, "features")
    fs.get_or_create_feature_group.assert_called_once_with(
        name="weather_features", version=1, description="feat",
        primary_key=["city", "timestamp"], event_time="timestamp", online_enabled=False,
    )


# ----------------------------------------------------------------- pipeline


class FakeFeatureGroup:
    """In-memory stand-in for a Hopsworks feature group with upsert semantics."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.id = 1
        self.city = MagicMock()
        self.stored = pd.DataFrame()
        self.insert_calls: list[pd.DataFrame] = []

    def select(self, _cols: list[str]) -> "FakeFeatureGroup":
        return self

    def filter(self, _cond: object) -> "FakeFeatureGroup":
        return self

    def read(self) -> pd.DataFrame:
        if self.stored.empty:
            # What Hopsworks raises for a delta group nothing was written to yet.
            raise RuntimeError("Generic error: No delta logs found; no data has been "
                               "written yet")
        return self.stored[["city", "timestamp"]]

    def insert(self, df: pd.DataFrame, operation: str, wait: bool) -> tuple[None, None]:
        assert operation == "upsert"
        self.insert_calls.append(df.copy())
        merged = pd.concat([self.stored, df]) if not self.stored.empty else df.copy()
        self.stored = merged.drop_duplicates(["city", "timestamp"], keep="last")
        return None, None


@pytest.fixture
def fake_fs() -> tuple[MagicMock, dict[str, FakeFeatureGroup]]:
    groups = {"weather_raw": FakeFeatureGroup("weather_raw"),
              "weather_features": FakeFeatureGroup("weather_features")}
    fs = MagicMock()
    fs.get_or_create_feature_group.side_effect = lambda name, **_: groups[name]
    return fs, groups


def _mock_ingestion(monkeypatch: pytest.MonkeyPatch, calls: list[dict]) -> None:
    def fake_run_ingestion(cfg, city, start, end, session, owm_session=None, as_of=None):
        calls.append({"start": start, "end": end, "as_of": as_of})
        hours = int((as_of - pd.Timestamp(start, tz="UTC")) / pd.Timedelta(hours=1)) + 1
        return _raw(hours=hours, end=str(as_of)), pd.DataFrame()
    monkeypatch.setattr(feature_pipeline, "run_ingestion", fake_run_ingestion)


def test_hourly_window_covers_imputation_lookback() -> None:
    assert feature_pipeline.hourly_history_hours(CFG) == 7 * 24 + 24


def test_hourly_inserts_only_rows_newer_than_stored(
    monkeypatch: pytest.MonkeyPatch, fake_fs
) -> None:
    fs, groups = fake_fs
    calls: list[dict] = []
    _mock_ingestion(monkeypatch, calls)
    stored_until = pd.Timestamp("2024-03-10 09:00", tz="UTC")
    for fg in groups.values():
        fg.stored = _raw(hours=500, end=str(stored_until))
    as_of = pd.Timestamp("2024-03-10 12:00", tz="UTC")

    stats = feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None, as_of=as_of)

    assert calls[0]["as_of"] == as_of
    for fg in groups.values():
        assert len(fg.insert_calls) == 1
        inserted = fg.insert_calls[0]["timestamp"]
        assert inserted.min() > stored_until
        expected = pd.date_range(pd.Timestamp("2024-03-10 10:00", tz="UTC"), as_of, freq="h")
        assert list(inserted) == list(expected)
    assert stats[0]["inserted_raw"] == 3 and stats[0]["inserted_features"] == 3
    assert "om_us_aqi_lag_24h" in groups["weather_features"].insert_calls[0]


def test_hourly_rerun_same_hour_inserts_nothing(monkeypatch: pytest.MonkeyPatch, fake_fs) -> None:
    fs, groups = fake_fs
    _mock_ingestion(monkeypatch, [])
    as_of = pd.Timestamp("2024-03-10 12:00", tz="UTC")
    for fg in groups.values():
        fg.stored = _raw(hours=500, end="2024-03-10 09:00")

    feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None, as_of=as_of)
    sizes = {name: len(fg.stored) for name, fg in groups.items()}
    stats = feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None, as_of=as_of)

    assert stats[0]["inserted_raw"] == 0 and stats[0]["inserted_features"] == 0
    for name, fg in groups.items():
        assert len(fg.insert_calls) == 1  # second run made no insert
        assert len(fg.stored) == sizes[name]
        assert not fg.stored.duplicated(["city", "timestamp"]).any()


def test_hourly_into_empty_groups_inserts_everything(
    monkeypatch: pytest.MonkeyPatch, fake_fs
) -> None:
    fs, groups = fake_fs
    _mock_ingestion(monkeypatch, [])
    as_of = pd.Timestamp("2024-03-10 12:00", tz="UTC")

    stats = feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None, as_of=as_of)

    assert stats[0]["inserted_raw"] == stats[0]["fetched"] > 0
    assert groups["weather_raw"].stored["timestamp"].max() == as_of


def test_hourly_drops_invalid_rows_before_insert(monkeypatch: pytest.MonkeyPatch, fake_fs) -> None:
    fs, groups = fake_fs
    as_of = pd.Timestamp("2024-03-10 12:00", tz="UTC")

    def bad_ingestion(cfg, city, start, end, session, owm_session=None, as_of=None):
        df = _raw(hours=10, end=str(as_of))
        df.loc[df.index[-1], "om_relative_humidity_2m"] = 150.0
        return df, pd.DataFrame()

    monkeypatch.setattr(feature_pipeline, "run_ingestion", bad_ingestion)
    stats = feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None, as_of=as_of)

    assert stats[0]["fetched"] == 10 and stats[0]["validated"] == 9
    for fg in groups.values():
        assert as_of not in set(fg.stored["timestamp"])


def test_backfill_reads_parquet_and_inserts_both_groups(
    monkeypatch: pytest.MonkeyPatch, tmp_path, fake_fs
) -> None:
    fs, groups = fake_fs
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw = _raw(hours=72)
    raw.loc[5, "om_us_aqi"] = -1.0  # invalid row
    raw.to_parquet(raw_dir / "karachi.parquet", index=False)
    monkeypatch.setattr(feature_pipeline, "PROJECT_ROOT", tmp_path)
    cfg = {**CFG, "paths": {"raw_dir": "data/raw"}}

    stats = feature_pipeline.run_backfill(cfg, [KARACHI], fs)
    again = feature_pipeline.run_backfill(cfg, [KARACHI], fs)  # re-run: upsert, no duplicates

    assert stats[0]["validated"] == 71 and stats[0]["inserted_features"] == 71
    assert again[0]["inserted_raw"] == 71
    assert len(groups["weather_raw"].stored) == 71
    assert len(groups["weather_features"].stored) == 71
    assert "hour_sin" in groups["weather_features"].stored
    assert "hour_sin" not in groups["weather_raw"].stored


def test_backfill_missing_parquet_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path, fake_fs, caplog: pytest.LogCaptureFixture
) -> None:
    fs, _ = fake_fs
    monkeypatch.setattr(feature_pipeline, "PROJECT_ROOT", tmp_path)
    with caplog.at_level(logging.ERROR):
        stats = feature_pipeline.run_backfill({**CFG, "paths": {"raw_dir": "x"}}, [KARACHI], fs)
    assert stats == [] and "not found" in caplog.text


# ----------------------------------------------------------------- stable schema


def test_schema_is_identical_with_and_without_openweather_data() -> None:
    without = _raw()  # e.g. an old parquet file or a run where OpenWeather failed
    with_owm = _raw()
    with_owm["owm_pm2_5"] = 30.0
    with_owm["owm_o3"] = 50.0
    with_owm["owm_aqi_index"] = pd.array([2] * len(with_owm), dtype="Int64")

    raw_a, feat_a = feature_pipeline._prepare(without, CFG)
    raw_b, feat_b = feature_pipeline._prepare(with_owm[list(reversed(with_owm.columns))], CFG)

    assert list(raw_a.columns) == list(raw_b.columns)
    assert list(feat_a.columns) == list(feat_b.columns)
    assert list(raw_a.columns[:2]) == ["city", "timestamp"]
    assert raw_a["owm_pm2_5"].isna().all() and raw_a["owm_pm2_5"].dtype == "float64"
    assert raw_a["owm_aqi_index"].dtype == raw_b["owm_aqi_index"].dtype == "Int64"
    assert dict(raw_a.dtypes) == dict(raw_b.dtypes)


# ----------------------------------------------------------------- strict empty-group detection


def test_latest_timestamp_empty_group_message_returns_none() -> None:
    fg = FakeFeatureGroup("weather_raw")  # read() raises the "no delta logs" error
    assert feature_pipeline.latest_timestamp(fg, "karachi") is None


def test_latest_timestamp_unsaved_group_returns_none() -> None:
    fg = FakeFeatureGroup("weather_raw")
    fg.id = None
    fg.read = MagicMock(side_effect=AssertionError("must not read"))
    assert feature_pipeline.latest_timestamp(fg, "karachi") is None


def test_latest_timestamp_other_read_errors_fail_the_run(
    monkeypatch: pytest.MonkeyPatch, fake_fs
) -> None:
    fs, groups = fake_fs
    _mock_ingestion(monkeypatch, [])
    for fg in groups.values():
        fg.read = MagicMock(side_effect=ConnectionError("Arrow Flight read timed out"))
    with pytest.raises(ConnectionError):
        feature_pipeline.run_hourly(CFG, [KARACHI], fs, session=None,
                                    as_of=pd.Timestamp("2024-03-10 12:00", tz="UTC"))
    assert all(not fg.insert_calls for fg in groups.values())  # nothing silently inserted


# ----------------------------------------------------------------- batched inserts


def _cfg_insert(**insert: object) -> dict:
    return {**CFG, "hopsworks": {**CFG["hopsworks"],
                                 "insert": {**CFG["hopsworks"]["insert"], **insert}}}


def test_insert_rows_batches_and_casts_timestamp_to_us(
    caplog: pytest.LogCaptureFixture
) -> None:
    fg = FakeFeatureGroup("weather_raw")
    df = _raw(hours=12)
    assert df["timestamp"].dt.unit == "ns"
    with caplog.at_level(logging.INFO):
        n = feature_pipeline.insert_rows(fg, df, False, _cfg_insert(batch_rows=5))
    assert n == 12
    assert [len(b) for b in fg.insert_calls] == [5, 5, 2]
    assert all(b["timestamp"].dt.unit == "us" for b in fg.insert_calls)
    assert str(fg.insert_calls[0]["timestamp"].dt.tz) == "UTC"
    assert df["timestamp"].dt.unit == "ns"  # caller's frame untouched
    assert "batch 3/3" in caplog.text and "(12/12)" in caplog.text


def test_insert_rows_retries_failed_batch_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(feature_pipeline.time, "sleep", sleeps.append)
    fg = FakeFeatureGroup("weather_raw")
    real_insert = fg.insert
    failures = iter([True, True])  # 2nd batch fails twice, then succeeds

    def flaky(df, operation, wait):
        if len(fg.insert_calls) == 1 and next(failures, False):
            raise OSError("IOError 10053: connection aborted")
        return real_insert(df, operation=operation, wait=wait)

    fg.insert = flaky
    n = feature_pipeline.insert_rows(fg, _raw(hours=10), False,
                                     _cfg_insert(batch_rows=5, backoff_seconds=2))
    assert n == 10 and len(fg.stored) == 10
    assert sleeps == [2, 4]


def test_insert_rows_raises_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feature_pipeline.time, "sleep", lambda _s: None)
    fg = FakeFeatureGroup("weather_raw")
    fg.insert = MagicMock(side_effect=OSError("IOError 10053"))
    with pytest.raises(feature_pipeline.InsertError, match="batch 1/2 failed after 4 attempts"):
        feature_pipeline.insert_rows(fg, _raw(hours=10), False, _cfg_insert(batch_rows=5))
    assert fg.insert.call_count == 4  # 1 attempt + 3 retries, later batches never sent


def _patch_main(monkeypatch: pytest.MonkeyPatch, run_backfill) -> None:
    monkeypatch.setattr(feature_pipeline, "load_config", lambda: {**CFG, "logging": {}})
    monkeypatch.setattr(feature_pipeline, "get_feature_store", lambda cfg: MagicMock())
    monkeypatch.setattr(feature_pipeline, "make_session", lambda cfg, http=None: MagicMock())
    monkeypatch.setattr(feature_pipeline, "run_backfill", run_backfill)


def test_main_exits_nonzero_when_a_batch_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def failing(*_a, **_k):
        raise feature_pipeline.InsertError("weather_raw batch 3/7 failed after 4 attempts")
    _patch_main(monkeypatch, failing)
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exit_info:
        feature_pipeline.main(["--mode", "backfill"])
    assert exit_info.value.code == 1
    assert "FAILED" in caplog.text and "finished" not in caplog.text


def test_main_exits_nonzero_when_a_city_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_main(monkeypatch, lambda *_a, **_k: [])  # e.g. parquet file missing
    with pytest.raises(SystemExit) as exit_info:
        feature_pipeline.main(["--mode", "backfill"])
    assert exit_info.value.code == 1


def test_main_passes_source_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def ok(cfg, cities, fs, source, session, owm_session, start, end):
        seen.update(source=source, start=start, end=end)
        return [{"city": "karachi"}]
    _patch_main(monkeypatch, ok)
    feature_pipeline.main(["--mode", "backfill", "--source", "api",
                           "--start", "2024-01-01", "--end", "2024-01-31"])  # no SystemExit
    assert seen == {"source": "api", "start": date(2024, 1, 1), "end": date(2024, 1, 31)}


def test_main_rejects_dates_without_api_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_main(monkeypatch, lambda *_a, **_k: [{"city": "karachi"}])
    with pytest.raises(SystemExit) as exit_info:
        feature_pipeline.main(["--mode", "backfill", "--start", "2024-01-01"])
    assert exit_info.value.code != 0


# ----------------------------------------------------------------- backfill --source api


def test_backfill_from_api_uses_run_ingestion(
    monkeypatch: pytest.MonkeyPatch, tmp_path, fake_fs
) -> None:
    fs, groups = fake_fs
    calls: list[dict] = []
    _mock_ingestion(monkeypatch, calls)
    monkeypatch.setattr(feature_pipeline, "PROJECT_ROOT", tmp_path)  # no parquet files here
    as_of = pd.Timestamp("2024-03-03 12:00", tz="UTC")

    stats = feature_pipeline.run_backfill(CFG, [KARACHI], fs, source="api",
                                          session=MagicMock(), as_of=as_of)

    assert calls[0]["start"].isoformat() == "2024-03-01" and calls[0]["as_of"] == as_of
    assert stats[0]["inserted_raw"] == stats[0]["fetched"] > 0
    assert groups["weather_features"].stored["timestamp"].max() == as_of


def test_backfill_from_api_honours_start_and_end(monkeypatch: pytest.MonkeyPatch, fake_fs) -> None:
    fs, groups = fake_fs
    calls: list[dict] = []
    _mock_ingestion(monkeypatch, calls)
    feature_pipeline.run_backfill(CFG, [KARACHI], fs, source="api", session=MagicMock(),
                                  as_of=pd.Timestamp("2024-03-10 12:00", tz="UTC"),
                                  start=date(2024, 3, 2), end=date(2024, 3, 4))
    assert calls[0]["start"] == date(2024, 3, 2)
    assert calls[0]["end"] == date(2024, 3, 4)
    assert calls[0]["as_of"] == pd.Timestamp("2024-03-04 23:00", tz="UTC")
    assert groups["weather_raw"].stored["timestamp"].max() == calls[0]["as_of"]


def test_backfill_from_api_requires_session(fake_fs) -> None:
    fs, _ = fake_fs
    with pytest.raises(ValueError, match="session"):
        feature_pipeline.run_backfill(CFG, [KARACHI], fs, source="api")
