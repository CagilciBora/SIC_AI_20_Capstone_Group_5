"""Weather scenarios for the 90-day roll-out.

ESP (ensemble streamflow prediction, here applied to storage): the unknown
future weather is replaced, in turn, by what each past year brought from the
same calendar date. Every past year gives one scenario; together they describe
what the climate has been able to do from this date onwards.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, features

HORIZON = config.HORIZON_DAYS
HISTORY_DAYS = features.LONGEST_WINDOW  # observed days needed before the origin


def _same_day_in(year: int, day: pd.Timestamp) -> pd.Timestamp:
    """The same calendar day in another year (29 February becomes 28 February)."""
    if day.month == 2 and day.day == 29:
        return pd.Timestamp(year, 2, 28)
    return pd.Timestamp(year, day.month, day.day)


def esp_years(origin: pd.Timestamp, weather: pd.DataFrame) -> list[int]:
    """Past years whose weather may stand in for the future of `origin`.

    Only years before the origin's own year, so a scenario never contains
    weather from after the forecast was made.
    """
    first = weather.index[0].year
    return list(range(first, origin.year))


def esp_weather(origin: pd.Timestamp, weather: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[int]]:
    """Weather arrays of shape (years, 90 + 89): observed history, then each past year.

    Columns 0..89 are the observed days origin-89 ... origin (the same in every
    row); columns 90..178 are the days origin+1 ... origin+89 taken from a past
    year. The last roll-out step starts on day origin+89, so nothing later is
    needed.
    """
    years = esp_years(origin, weather)
    history = weather.loc[origin - pd.Timedelta(days=HISTORY_DAYS - 1) : origin]
    if len(history) != HISTORY_DAYS or history[list(features.WEATHER_INPUTS)].isna().any().any():
        raise ValueError(f"observed weather incomplete in the 90 days up to {origin.date()}")
    position = weather.index.get_indexer([_same_day_in(year, origin) for year in years])
    out = {}
    for column in features.WEATHER_INPUTS:
        values = weather[column].to_numpy()
        future = np.stack([values[p + 1 : p + HORIZON] for p in position])
        past = np.broadcast_to(history[column].to_numpy(), (len(years), HISTORY_DAYS))
        out[column] = np.hstack([past, future])
    return out, years


def driver_paths(
    origin: pd.Timestamp, weather: dict[str, np.ndarray], driver_columns: list[str]
) -> np.ndarray:
    """Driver features for the 90 roll-out steps, shape (scenarios, 90, columns).

    `weather` is laid out as in `esp_weather`. Calendar features come from the
    real future dates; weather features from the scenario weather.
    """
    days = pd.date_range(origin, periods=HORIZON)
    weather_part = features.weather_feature_arrays(weather)
    calendar = features.calendar_features(days)
    n = next(iter(weather.values())).shape[0]
    columns = []
    for name in driver_columns:
        if name in weather_part:
            columns.append(weather_part[name][:, HISTORY_DAYS - 1 :])
        elif name in calendar:
            columns.append(np.broadcast_to(calendar[name].to_numpy(dtype=float), (n, HORIZON)))
        else:
            raise KeyError(f"no scenario rule for feature '{name}'")
    return np.stack(columns, axis=-1)


def withdrawal_offset(
    consumption_change_mm3: np.ndarray | float,
    transfer_change_mm3: np.ndarray | float,
    capacity_m3: float,
) -> np.ndarray:
    """Daily storage change, in percentage points, caused by a demand scenario.

    Both inputs are differences from the reference profile in million m³ per
    day. Water that is not consumed stays in the reservoirs, and transferred
    water replaces water that would have been drawn from them, so the effect on
    storage is (transfer change - consumption change) / capacity.
    """
    net = np.asarray(transfer_change_mm3, dtype=float) - np.asarray(consumption_change_mm3, dtype=float)
    return net * 1e6 / capacity_m3 * 100.0


# --- live forecast: ECMWF ensemble, then extended range, then ESP ----------------

FORECAST_VARIABLES = {
    "precip_mm": "precipitation_sum",
    "tmean_c": "temperature_2m_mean",
    "et0_mm": "et0_fao_evapotranspiration",
}
ARCHIVE_VARIABLES = ("precip_mm", "tmean_c", "et0_mm")


def known_weather(weather: pd.DataFrame, forecast_archive: pd.DataFrame, last_day: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Observed weather up to `last_day`, with the newest days filled in.

    ERA5 arrives about five days late. The missing recent days are taken from
    the archived one-day-ahead forecasts, the closest thing to an observation
    that exists on the day. Where the one-day-ahead forecast of a day was not
    archived, the shortest lead that was is used instead. Returns the table
    and the number of days filled.
    """
    columns = list(features.WEATHER_INPUTS)
    table = weather[columns].reindex(pd.date_range(weather.index[0], last_day))
    complete = forecast_archive.dropna(subset=list(ARCHIVE_VARIABLES)).sort_values("lead_days")
    lead1 = complete.drop_duplicates(["side", "date"], keep="first")
    filled = pd.Series(False, index=table.index)
    for side in features.SIDES:
        side_rows = lead1[lead1["side"] == side].set_index("date")
        for variable in ARCHIVE_VARIABLES:
            column = f"{variable}_{side}"
            missing = table[column].isna()
            table.loc[missing, column] = side_rows[variable].reindex(table.index[missing]).to_numpy()
            filled |= missing
    if table.iloc[-HISTORY_DAYS:].isna().any().any():
        raise ValueError(f"weather still incomplete in the 90 days up to {last_day.date()}")
    return table, int(filled.sum())


def read_members(folder: Path, product: str) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Members of one saved forecast product: arrays (members, complete days) per weather column."""
    out, days = {}, None
    for side in features.SIDES:
        daily = pd.DataFrame(json.loads((folder / f"{product}_{side}.json").read_text())["daily"])
        daily = daily.set_index(pd.to_datetime(daily.pop("time"))).dropna()
        days = daily.index if days is None else days.intersection(daily.index)
        for ours, theirs in FORECAST_VARIABLES.items():
            out[f"{ours}_{side}"] = daily[[c for c in daily.columns if c.startswith(theirs)]]
    return days, {column: frame.loc[days].to_numpy().T for column, frame in out.items()}


def live_weather(
    origin: pd.Timestamp,
    known: pd.DataFrame,
    esp_source: pd.DataFrame,
    forecast_folder: Path,
    rng: np.random.Generator,
    n_paths: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Weather arrays (paths, 179) for a forecast made now, and which source fills which day.

    Days up to the last known day come from `known`. After that each path
    takes one ECMWF ensemble member as far as the ensemble reaches (about 15
    days), then one extended-range (EC46) member (to about day 45), then the
    weather of one past year (ESP). Member and year are drawn independently
    for each path, so the weather is not continuous across the two joins.
    """
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON - 1)
    ens_days, ensemble = read_members(forecast_folder, "ensemble")
    ext_days, extended = read_members(forecast_folder, "ec46")
    years = np.array(esp_years(origin, esp_source))
    year_start = esp_source.index.get_indexer([_same_day_in(year, origin) for year in years])

    source = np.where(future <= known.index[-1], "observed",
             np.where(future.isin(ens_days), "ensemble",
             np.where(future.isin(ext_days), "ec46", "esp")))
    pick_ens = rng.integers(0, next(iter(ensemble.values())).shape[0], n_paths)
    pick_ext = rng.integers(0, next(iter(extended.values())).shape[0], n_paths)
    pick_year = rng.integers(0, len(years), n_paths)

    out = {}
    for column in features.WEATHER_INPUTS:
        history = known[column].loc[origin - pd.Timedelta(days=HISTORY_DAYS - 1) : origin].to_numpy()
        values = np.empty((n_paths, HORIZON - 1))
        past = esp_source[column].to_numpy()
        for k, (day, kind) in enumerate(zip(future, source)):
            if kind == "observed":
                values[:, k] = known.at[day, column]
            elif kind == "ensemble":
                values[:, k] = ensemble[column][pick_ens, ens_days.get_loc(day)]
            elif kind == "ec46":
                values[:, k] = extended[column][pick_ext, ext_days.get_loc(day)]
            else:
                values[:, k] = past[year_start[pick_year] + k + 1]
        out[column] = np.hstack([np.broadcast_to(history, (n_paths, HISTORY_DAYS)), values])
    return out, pd.DataFrame({"date": future, "weather_source": source})
