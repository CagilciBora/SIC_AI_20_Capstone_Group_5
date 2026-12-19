"""Fetcher that extends the Open-Meteo daily weather files.

The two original CSVs in data/raw/open_meteo/ are never rewritten. Each run
saves the new days as a separate file next to them, exactly as returned:

    om_<side>__<first day>_<last day>.csv

A few days before the last stored day are requested again, because the most
recent reanalysis days are provisional and can be revised. Run with:

    uv run python -m reservoir.collect.open_meteo
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import requests

from reservoir import config
from reservoir.clean import weather

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARIABLES = (
    "temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
    "precipitation_sum,rain_sum,snowfall_sum,et0_fao_evapotranspiration"
)
OVERLAP_DAYS = 10
TIMEZONE = "Europe/Istanbul"


def fetch_point(point: config.WeatherPoint, first: date, last: date, model: str | None = None) -> bytes:
    """Daily weather for one point as CSV bytes, in the same layout as the originals.

    Without `model` Open-Meteo answers with its default mix (ERA5 until 2016,
    ECMWF IFS from 2017); `model="era5"` asks for pure ERA5.
    """
    response = requests.get(
        ARCHIVE_URL,
        params={
            **({"models": model} if model else {}),
            "latitude": point.latitude,
            "longitude": point.longitude,
            "start_date": first.isoformat(),
            "end_date": last.isoformat(),
            "daily": DAILY_VARIABLES,
            "timezone": TIMEZONE,
            "format": "csv",
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.content


def extend(raw_dir: Path = config.RAW_OPEN_METEO, today: date | None = None) -> list[Path]:
    """Download the days after the last stored one for both points."""
    today = today or date.today()
    last = today - timedelta(days=1)
    written = []
    for point in config.WEATHER_POINTS:
        stored = weather.load_point_files(raw_dir, point)
        first = stored.index.max().date() - timedelta(days=OVERLAP_DAYS - 1)
        if first > last:
            continue
        stem = Path(point.filename).stem
        path = raw_dir / f"{stem}__{first.isoformat()}_{last.isoformat()}.csv"
        path.write_bytes(fetch_point(point, first, last))
        written.append(path)
    return written


def fetch_era5(raw_dir: Path = config.RAW_OPEN_METEO, today: date | None = None) -> list[Path]:
    """Download pure ERA5 for the whole period, one new file per point.

    ERA5 is published with a delay of about five days; the most recent days
    come back empty and are dropped by the parser.
    """
    last = (today or date.today()) - timedelta(days=1)
    first = date(2000, 1, 1)
    written = []
    for point in config.WEATHER_POINTS:
        path = raw_dir / f"era5_{point.side}__{first.isoformat()}_{last.isoformat()}.csv"
        path.write_bytes(fetch_point(point, first, last, model="era5"))
        written.append(path)
    return written


def main() -> None:
    for path in fetch_era5():
        print("saved", path.relative_to(config.ROOT))
    era5 = weather.load_weather(product="era5")
    print(f"pure ERA5 table: {era5.index.min().date()} -> {era5.index.max().date()} ({len(era5)} days)")
    before = weather.load_weather()
    for path in extend():
        print("saved", path.relative_to(config.ROOT))
    after = weather.load_weather()
    print(f"weather table: {before.index.max().date()} -> {after.index.max().date()} ({len(after)} days)")
    shared = before.index.intersection(after.index)
    numeric = [c for c in before.columns if c != "source"]
    changed = (before.loc[shared, numeric] - after.loc[shared, numeric]).abs()
    revised = changed[(changed > 1e-9).any(axis=1)]
    print(f"days whose earlier values were revised: {len(revised)}")
    if len(revised):
        print(revised.loc[:, (revised > 1e-9).any()].round(2).to_string())


if __name__ == "__main__":
    main()
