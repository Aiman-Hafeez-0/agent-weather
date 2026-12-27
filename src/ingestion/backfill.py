"""Historical backfill: ingest a date range per city and save it as parquet.

Usage (repo root):

    python -m src.ingestion.backfill
    python -m src.ingestion.backfill --cities karachi --start 2024-01-01 --end 2024-01-31

Defaults: all configured cities, ``backfill.start_date`` to yesterday (UTC).
Output: ``<paths.raw_dir>/<city>.parquet`` (overwritten).
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta, timezone

from src.common.config import PROJECT_ROOT, get_cities, load_config, setup_logging
from src.common.http import make_session
from src.ingestion.pipeline import run_ingestion

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Backfill raw hourly data per city.")
    parser.add_argument("--cities", nargs="+", help="City names from config.yaml (default: all)")
    parser.add_argument("--start", type=date.fromisoformat,
                        help="First day, YYYY-MM-DD (default: backfill.start_date)")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="Last day, YYYY-MM-DD (default: yesterday, UTC)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the backfill for every selected city."""
    args = parse_args(argv)
    cfg = load_config()
    setup_logging(cfg)

    start = args.start or date.fromisoformat(str(cfg["backfill"]["start_date"]))
    end = args.end or datetime.now(timezone.utc).date() - timedelta(days=1)
    if start > end:
        raise SystemExit(f"--start {start} is after --end {end}")

    session = make_session(cfg)
    owm_session = make_session(cfg, cfg["openweather"].get("http"))
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    for city in get_cities(cfg, args.cities):
        logger.info("Backfilling %s from %s to %s", city.name, start, end)
        df, report = run_ingestion(cfg, city, start, end, session, owm_session=owm_session)
        path = raw_dir / f"{city.name}.parquet"
        df.to_parquet(path, index=False)
        logger.info(
            "%s: saved %d rows to %s; %d rows with imputed targets",
            city.name, len(df), path, int((df["n_imputed"] > 0).sum()),
        )
        logger.info("%s imputation report (hours):\n%s", city.name, report.to_string(index=False))


if __name__ == "__main__":
    main()
