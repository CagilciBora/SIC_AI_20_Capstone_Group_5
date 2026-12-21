"""Collector for archived deterministic forecasts (Open-Meteo Previous Runs API).

For every hour the API returns the value that the ECMWF forecast issued
1, 2, … 7 days earlier gave for that hour. This is the only archive of
forecasts "as issued" that reaches back into the test period (it starts in
early February 2024), so it drives days 1–7 of the honest hindcast.

One raw CSV per point and calendar year is saved unchanged to
data/raw/open_meteo/previous_runs/<side>__<first day>_<last day>.csv.
Days already on disk are not asked for again: each run downloads only from
two days before the newest saved day to yesterday (a whole year at once is
often refused with "too many requests"). Run with:

    uv run python -m reservoir.collect.previous_runs
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import requests

from reservoir import config

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs025"
ARCHIVE_START = date(2024, 2, 1)  # nothing is returned before early February 2024
LEADS = tuple(range(1, 8))
HOURLY_BASE = ("precipitation", "temperature_2m", "et0_fao_evapotranspiration")
TIMEZONE = "Europe/Istanbul"
RAW_DIR = config.RAW_OPEN_METEO / "previous_runs"


def hourly_variables() -> str:
    return ",".join(f"{base}_previous_day{lead}" for base in HOURLY_BASE for lead in LEADS)


def collect(raw_dir: Path = RAW_DIR, today: date | None = None) -> list[Path]:
    """Download, year by year, the days from the archive start to yesterday that are not on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    last = (today or date.today()) - timedelta(days=1)
    written = []
    for point in config.WEATHER_POINTS:
        for year in range(ARCHIVE_START.year, last.year + 1):
            first_day = max(ARCHIVE_START, date(year, 1, 1))
            last_day = min(last, date(year, 12, 31))
            saved_until = [
                date.fromisoformat(existing.stem.split("_")[-1])
                for existing in raw_dir.glob(f"{point.side}__{year}-*.csv")
            ]
            if saved_until:
                if max(saved_until) >= last_day:
                    continue
                first_day = max(first_day, max(saved_until) - timedelta(days=2))
            path = raw_dir / f"{point.side}__{first_day.isoformat()}_{last_day.isoformat()}.csv"
            response = requests.get(
                URL,
                params={
                    "latitude": point.latitude,
                    "longitude": point.longitude,
                    "start_date": first_day.isoformat(),
                    "end_date": last_day.isoformat(),
                    "hourly": hourly_variables(),
                    "models": MODEL,
                    "timezone": TIMEZONE,
                    "format": "csv",
                },
                timeout=300,
            )
            response.raise_for_status()
            path.write_bytes(response.content)
            written.append(path)
            time.sleep(2.0)
    return written


def main() -> None:
    for path in collect():
        print("saved", path.relative_to(config.ROOT), f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
