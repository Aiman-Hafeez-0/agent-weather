"""Manual check of the three data sources. Makes REAL API calls.

Fetches 2024-01-01..2024-01-03 for Karachi and prints shape, first rows and
NaN counts per source. Run from the repo root with either:

    python scripts/check_sources.py
    python -m scripts.check_sources
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/check_sources.py`: put the repo root on the import path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.common.config import env, get_cities, load_config, setup_logging  # noqa: E402
from src.common.http import make_session  # noqa: E402
from src.ingestion import sources  # noqa: E402

START = "2024-01-01"
END = "2024-01-03"
EXPECTED_ROWS = 72  # 3 days x 24 hours


def summarize(name: str, df: pd.DataFrame) -> None:
    """Print shape, time range, first rows and NaN counts for one source."""
    print(f"\n===== {name}: shape {df.shape} (expected {EXPECTED_ROWS} rows)")
    if df.empty:
        print("(empty)")
        return
    print(f"range: {df['timestamp'].min()} .. {df['timestamp'].max()}")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df.head().to_string())
    print("NaN counts:")
    print(df.isna().sum().to_string())


def main() -> None:
    """Fetch and summarize all sources for Karachi."""
    cfg = load_config()
    setup_logging(cfg)
    city = get_cities(cfg, ["karachi"])[0]
    session = make_session(cfg)
    om, owm, chunk_days = cfg["open_meteo"], cfg["openweather"], cfg["backfill"]["chunk_days"]

    weather = sources.fetch_open_meteo_weather(
        session, city, START, END, om["weather_variables"], chunk_days, om["recent_days_cutoff"],
        historical_url=om["historical_url"], forecast_url=om["forecast_url"],
    )
    summarize("Open-Meteo weather", weather)

    air = sources.fetch_open_meteo_air(
        session, city, START, END, om["air_variables"], chunk_days, url=om["air_quality_url"],
    )
    summarize("Open-Meteo air quality", air)

    if owm.get("enabled"):
        owm_session = make_session(cfg, owm.get("http"))
        ow_air = sources.fetch_openweather_air(
            owm_session, city, START, END, env("OPENWEATHER_API_KEY"), owm["chunk_days"],
            url=owm["air_pollution_history_url"],
        )
        summarize("OpenWeather air pollution", ow_air)
    else:
        print("\nOpenWeather disabled in config.yaml; skipped.")


if __name__ == "__main__":
    main()
