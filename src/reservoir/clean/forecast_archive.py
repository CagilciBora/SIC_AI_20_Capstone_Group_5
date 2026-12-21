"""Parser for the archived deterministic forecasts (Previous Runs API).

Turns the hourly raw files into one daily table:

    date (the day the forecast is for), side, lead_days, precip_mm, tmean_c, et0_mm

`lead_days = 3` means the value was forecast three days before `date`. A day
is kept only when all 24 of its hours are present for that lead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from reservoir import config
from reservoir.collect.previous_runs import LEADS, RAW_DIR

_COLUMN = re.compile(r"^(precipitation|temperature_2m|et0_fao_evapotranspiration)_previous_day(\d) ")
_SHORT = {"precipitation": "precip_mm", "temperature_2m": "tmean_c", "et0_fao_evapotranspiration": "et0_mm"}


def load_side(raw_dir: Path, side: str) -> pd.DataFrame:
    """Daily forecast values for one side, long format."""
    hourly_parts = []
    for path in sorted(raw_dir.glob(f"{side}__*.csv")):
        hourly_parts.append(pd.read_csv(path, skiprows=3, parse_dates=["time"]).set_index("time"))
    if not hourly_parts:
        raise FileNotFoundError(f"No previous-runs files for {side} in {raw_dir}")
    hourly = pd.concat(hourly_parts)
    hourly = hourly[~hourly.index.duplicated(keep="last")].sort_index()

    frames = []
    for lead in LEADS:
        columns = {}
        for name in hourly.columns:
            match = _COLUMN.match(name)
            if match and int(match.group(2)) == lead:
                columns[_SHORT[match.group(1)]] = hourly[name]
        table = pd.DataFrame(columns)
        day = table.index.normalize()
        complete = table.notna().all(axis=1).groupby(day).sum() == 24
        daily = pd.DataFrame(
            {
                "precip_mm": table["precip_mm"].groupby(day).sum(),
                "tmean_c": table["tmean_c"].groupby(day).mean(),
                "et0_mm": table["et0_mm"].groupby(day).sum(),
            }
        )[complete]
        daily["lead_days"] = lead
        frames.append(daily)
    out = pd.concat(frames).rename_axis("date").reset_index()
    out["side"] = side
    return out[["date", "side", "lead_days", "precip_mm", "tmean_c", "et0_mm"]]


def load_forecast_archive(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Both sides, all leads."""
    return pd.concat([load_side(raw_dir, p.side) for p in config.WEATHER_POINTS], ignore_index=True)


def main() -> None:
    """Write data/processed/forecast_archive_daily.parquet, read by the hindcast and the live forecast."""
    archive = load_forecast_archive()
    archive.to_parquet(config.PROCESSED / "forecast_archive_daily.parquet", index=False)
    print(f"wrote data/processed/forecast_archive_daily.parquet: {len(archive)} rows to {archive['date'].max().date()}")


if __name__ == "__main__":
    main()
