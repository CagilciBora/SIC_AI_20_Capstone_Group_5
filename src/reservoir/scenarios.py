"""Weather scenarios for the 90-day roll-out.

ESP (ensemble streamflow prediction, here applied to storage): the unknown
future weather is replaced, in turn, by what each past year brought from the
same calendar date. Every past year gives one scenario; together they describe
what the climate has been able to do from this date onwards.
"""

from __future__ import annotations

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
