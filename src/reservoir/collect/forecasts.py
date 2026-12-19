"""Daily archive of the weather forecasts issued today.

Open-Meteo keeps no archive of ensemble, EC46 or SEAS5 forecasts (checked
December 2026; see docs/project_brief.md section 9). To evaluate and replay forecasts
honestly in the future, this collector saves today's forecasts unchanged,
once per day, for both grid points:

    data/raw/open_meteo/forecasts/<issue date>/<product>_<side>.json

Run it every day (files already saved for today are skipped):

    uv run python -m reservoir.collect.forecasts
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from reservoir import config

DAILY_VARIABLES = "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration"
TIMEZONE = "Europe/Istanbul"
PAUSE_SECONDS = 1.5


@dataclass(frozen=True)
class Product:
    """One forecast product to archive."""

    name: str
    url: str
    model: str
    days: int


PRODUCTS: tuple[Product, ...] = (
    # 51 members, about 15 days ahead.
    Product("ensemble", "https://ensemble-api.open-meteo.com/v1/ensemble", "ecmwf_ifs025", 16),
    # ECMWF extended range, 51 members, 46 days.
    Product("ec46", "https://seasonal-api.open-meteo.com/v1/seasonal", "ecmwf_ec46", 46),
    # ECMWF seasonal, 51 members; the first 92 days cover the forecast horizon.
    Product("seas5", "https://seasonal-api.open-meteo.com/v1/seasonal", "ecmwf_seas5", 92),
    # Single deterministic run, for comparison with the Previous Runs archive.
    Product("deterministic", "https://api.open-meteo.com/v1/forecast", "ecmwf_ifs025", 16),
)


def collect(raw_dir: Path = config.RAW_OPEN_METEO / "forecasts", today: date | None = None) -> dict:
    """Save today's forecasts for every product and point that is not saved yet."""
    today = today or date.today()
    out_dir = raw_dir / today.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"already_present": 0, "downloaded": 0, "failed": 0}
    for product in PRODUCTS:
        for point in config.WEATHER_POINTS:
            path = out_dir / f"{product.name}_{point.side}.json"
            if path.exists():
                counts["already_present"] += 1
                continue
            try:
                response = requests.get(
                    product.url,
                    params={
                        "latitude": point.latitude,
                        "longitude": point.longitude,
                        "daily": DAILY_VARIABLES,
                        "models": product.model,
                        "forecast_days": product.days,
                        "timezone": TIMEZONE,
                    },
                    timeout=120,
                )
                response.raise_for_status()
            except requests.RequestException as error:
                counts["failed"] += 1
                print("failed", product.name, point.side, error, flush=True)
            else:
                path.write_bytes(response.content)
                counts["downloaded"] += 1
            time.sleep(PAUSE_SECONDS)
    return counts


def main() -> None:
    print(collect())


if __name__ == "__main__":
    main()
