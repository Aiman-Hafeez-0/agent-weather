"""Manual check of the Hopsworks connection. Connects to the REAL project.

Prints the connected project, its feature store and every feature group with
version, row count and time range. Run from the repo root with either:

    python scripts/check_hopsworks.py
    python -m scripts.check_hopsworks
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import Any  # noqa: E402

import pandas as pd  # noqa: E402

from src.common.config import load_config, setup_logging  # noqa: E402
from src.common.hopsworks_client import get_feature_store, get_project  # noqa: E402


def describe(fg: Any) -> str:
    """One line per feature group: version, rows, cities and time range."""
    names = [c.name for c in fg.columns]
    if not names:
        return f"{fg.name:<20} v{fg.version}  rows: 0  features: 0 (no schema yet)"
    keys = [k for k in ("city", "timestamp") if k in names]
    try:
        rows = fg.select(keys or names[:1]).read()
    except Exception as exc:  # noqa: BLE001 - report and keep listing the other groups
        if "no delta logs found" in str(exc).lower():
            return f"{fg.name:<20} v{fg.version}  rows: 0  features: {len(names)} (nothing committed)"
        return f"{fg.name:<20} v{fg.version}  rows: unreadable ({type(exc).__name__}: {exc})"
    line = f"{fg.name:<20} v{fg.version}  rows: {len(rows):>7}  features: {len(names)}"
    if len(rows) and "timestamp" in rows:
        ts = pd.to_datetime(rows["timestamp"], utc=True)
        cities = sorted(rows["city"].unique()) if "city" in rows else []
        line += f"  cities: {cities}  range: {ts.min()} .. {ts.max()}"
    return line


def main() -> None:
    """Print project, feature store and feature groups."""
    cfg = load_config()
    setup_logging(cfg)
    project = get_project(cfg)
    fs = get_feature_store(cfg)
    print(f"\nProject:       {project.name} (id {project.id})")
    print(f"Feature store: {fs.name}")
    groups = fs.get_feature_groups()
    print(f"Feature groups: {len(groups)}")
    for listed in sorted(groups, key=lambda g: (g.name, g.version)):
        # The listing returns stubs without columns; fetch each group in full.
        fg = fs.get_feature_group(listed.name, version=listed.version)
        print("  " + describe(fg))


if __name__ == "__main__":
    main()
