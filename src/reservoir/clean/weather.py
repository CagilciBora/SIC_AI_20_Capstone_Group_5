"""Parser for the Open-Meteo daily weather CSVs in data/raw/open_meteo/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from reservoir import config

# Open-Meteo header → short name. The two raw files list the variables in a
# different order, so columns are always selected by name.
_COLUMNS = {
    "precipitation_sum (mm)": "precip_mm",
    "rain_sum (mm)": "rain_mm",
    "snowfall_sum (cm)": "snow_cm",
    "temperature_2m_mean (°C)": "tmean_c",
    "temperature_2m_max (°C)": "tmax_c",
    "temperature_2m_min (°C)": "tmin_c",
    "et0_fao_evapotranspiration (mm)": "et0_mm",
}
VARIABLES: tuple[str, ...] = tuple(_COLUMNS.values())


def load_point(path: Path) -> pd.DataFrame:
    """One grid point: daily values indexed by date, short column names.

    The first three lines of the file are metadata (grid coordinates), so the
    table starts on line four.
    """
    df = pd.read_csv(path, skiprows=3, parse_dates=["time"])
    missing = set(_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
    df = df.rename(columns=_COLUMNS).rename(columns={"time": "date"}).set_index("date")
    df = df[list(VARIABLES)].sort_index()
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate dates in {path.name}")
    return df


def load_grid_metadata(path: Path) -> dict:
    """Grid latitude, longitude and elevation from the metadata lines."""
    meta = pd.read_csv(path, nrows=1)
    row = meta.iloc[0]
    return {
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "elevation": float(row["elevation"]),
    }


def load_weather(raw_dir: Path = config.RAW_OPEN_METEO) -> pd.DataFrame:
    """Both sides in one table: columns `<variable>_<side>`, e.g. `precip_mm_european`."""
    frames = [
        load_point(raw_dir / point.filename).add_suffix(f"_{point.side}")
        for point in config.WEATHER_POINTS
    ]
    out = pd.concat(frames, axis=1, join="outer")
    out["source"] = "open_meteo"
    return out
