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


def load_point_files(raw_dir: Path, point: config.WeatherPoint) -> pd.DataFrame:
    """The original file of one point plus every extension file saved after it.

    Extension files are named `<stem>__<first>_<last>.csv`. Where files
    overlap, the later download wins, because recent reanalysis days are
    provisional. Days that a download returned empty (not yet available) are
    dropped.
    """
    stem = Path(point.filename).stem
    frames = [load_point(raw_dir / point.filename)]
    frames += [load_point(path) for path in sorted(raw_dir.glob(f"{stem}__*.csv"))]
    combined = pd.concat([frame.dropna(how="all") for frame in frames])
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def load_era5_point(raw_dir: Path, point: config.WeatherPoint) -> pd.DataFrame:
    """Pure ERA5 for one point from the newest `era5_<side>__*.csv` download."""
    files = sorted(raw_dir.glob(f"era5_{point.side}__*.csv"))
    if not files:
        raise FileNotFoundError(f"No era5_{point.side}__*.csv in {raw_dir}; run reservoir.collect.open_meteo")
    return load_point(files[-1]).dropna(how="all")


def load_weather(raw_dir: Path = config.RAW_OPEN_METEO, product: str = "original") -> pd.DataFrame:
    """Both sides in one table: columns `<variable>_<side>`, e.g. `precip_mm_european`.

    `product="original"` reads the files used in assignment 1. They are
    Open-Meteo's default mix: ERA5 until 2016 and the ECMWF IFS 9 km analysis
    from 2017, which is 20–35% wetter. `product="era5"` reads pure ERA5,
    which is one consistent product for the whole period and is the one to
    use for modelling. Only days present for both sides are kept.
    """
    loader = {"original": load_point_files, "era5": load_era5_point}[product]
    frames = [loader(raw_dir, point).add_suffix(f"_{point.side}") for point in config.WEATHER_POINTS]
    out = pd.concat(frames, axis=1, join="inner").dropna()
    out["source"] = "open_meteo_era5" if product == "era5" else "open_meteo_default_mix"
    return out
