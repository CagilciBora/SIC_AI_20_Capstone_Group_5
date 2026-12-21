"""Project configuration: dams, capacities by period, coordinates and paths.

Everything that other modules need to agree on lives here, so there is one
place to change it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

# --- Paths -----------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

RAW_IBB = RAW / "ibb"
RAW_ISKI = RAW / "iski"
RAW_EDEVLET = RAW / "edevlet"
RAW_NEWS = RAW / "news"
RAW_OPEN_METEO = RAW / "open_meteo"

# --- Dams ------------------------------------------------------------------

ANATOLIAN = "anatolian"
EUROPEAN = "european"

# Canonical ASCII names, in the column order of the İBB daily occupancy file.
DAM_SIDE: dict[str, str] = {
    "Omerli": ANATOLIAN,
    "Darlik": ANATOLIAN,
    "Elmali": ANATOLIAN,
    "Terkos": EUROPEAN,
    "Alibey": EUROPEAN,
    "Buyukcekmece": EUROPEAN,
    "Sazlidere": EUROPEAN,
    "Kazandere": EUROPEAN,
    "Pabucdere": EUROPEAN,
    "Istrancalar": EUROPEAN,
}
DAMS: tuple[str, ...] = tuple(DAM_SIDE)

DAM_LABEL: dict[str, str] = {
    "Omerli": "Ömerli",
    "Darlik": "Darlık",
    "Elmali": "Elmalı",
    "Terkos": "Terkos",
    "Alibey": "Alibey",
    "Buyukcekmece": "Büyükçekmece",
    "Sazlidere": "Sazlıdere",
    "Kazandere": "Kazandere",
    "Pabucdere": "Pabuçdere",
    "Istrancalar": "Istrancalar",
}


def dams_on(side: str) -> tuple[str, ...]:
    """Dams on one side of the city ("anatolian" or "european")."""
    return tuple(d for d, s in DAM_SIDE.items() if s == side)


# --- Capacities by period ----------------------------------------------------


@dataclass(frozen=True)
class CapacityPeriod:
    """Maximum storage volume per dam (m³), valid from `start` (inclusive)."""

    start: date
    source: str
    m3: dict[str, int]

    @property
    def total_m3(self) -> int:
        return sum(self.m3.values())


# Percentages computed against different capacity periods must never be mixed
# directly: convert through m³ first. Later periods (e.g. the capacities shown
# on e-Devlet in 2026) are added here once M3 has verified them.
CAPACITY_PERIODS: tuple[CapacityPeriod, ...] = (
    CapacityPeriod(
        start=date(2000, 10, 23),
        source="İBB Open Data: İstanbul Barajları Maksimum Biriktirme Hacimleri",
        m3={
            "Omerli": 235_371_000,
            "Darlik": 107_500_000,
            "Elmali": 9_600_000,
            "Terkos": 162_241_000,
            "Alibey": 34_143_000,
            "Buyukcekmece": 148_943_000,
            "Sazlidere": 88_730_000,
            "Kazandere": 17_424_000,
            "Pabucdere": 58_500_000,
            "Istrancalar": 6_231_000,
        },
    ),
    # İSKİ's own figures. Volume divided by percentage gives 868.6–868.8
    # million m³ up to 19 Dec 2024 and 867.8–867.9 from 10 Dec 2025, so the
    # change happened between those dates; the exact day is not known. The
    # period starts on the first day for which the new total is evidenced.
    CapacityPeriod(
        start=date(2025, 12, 10),
        source="İSKİ dam page (listesi), captured 2026-12-19",
        m3={
            "Omerli": 244_540_000,
            "Darlik": 102_463_000,
            "Elmali": 9_600_000,
            "Terkos": 195_974_000,
            "Alibey": 34_143_000,
            "Buyukcekmece": 129_892_000,
            "Sazlidere": 88_730_000,
            "Kazandere": 21_096_000,
            "Pabucdere": 35_222_000,
            "Istrancalar": 6_231_000,
        },
    ),
)


def capacity_on(day: date) -> CapacityPeriod:
    """Capacity period that applies on `day`."""
    applicable = [p for p in CAPACITY_PERIODS if p.start <= day]
    if not applicable:
        raise ValueError(f"No capacity period covers {day}")
    return max(applicable, key=lambda p: p.start)


# --- Weather grid points (Open-Meteo) ----------------------------------------


@dataclass(frozen=True)
class WeatherPoint:
    """A point requested from Open-Meteo and the raw CSV that stores it."""

    side: str
    latitude: float
    longitude: float
    filename: str


WEATHER_POINTS: tuple[WeatherPoint, ...] = (
    WeatherPoint(EUROPEAN, 41.35, 28.55, "om_europe.csv"),
    WeatherPoint(ANATOLIAN, 41.07, 29.37, "om_anatolia.csv"),
)

# --- Modelling constants -----------------------------------------------------

THRESHOLD_PCT = 30.0
HORIZON_DAYS = 90
WARNING_HORIZONS = (30, 60, 90)
SEED = 42

# Chronological splits (docs/project_brief.md section 2.6).
TRAIN_END = date(2021, 12, 31)
VALID_END = date(2023, 12, 31)

# Allowed values of the `source` column in processed data.
SOURCES = ("ibb_file", "iski_web", "edevlet", "news", "third_party", "news_compiled", "derived", "interpolated")
