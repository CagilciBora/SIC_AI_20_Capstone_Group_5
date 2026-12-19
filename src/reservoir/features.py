"""Model features and the target.

One row per calendar day t. Every feature in row t uses only information
available at the end of day t; the target is the change in total storage from
the reading of day t to the reading of day t + 1, in percentage points.

Why this alignment: the published level of a day behaves like a morning
reading. In the data, the change from day t to day t + 1 is most strongly tied
to the rain that fell on day t (correlation 0.58), much less to the rain of day
t + 1 (0.15 with the gauges). So weather up to and including day t is the right
driver for the step t -> t + 1, and nothing from the future is needed.

The features fall into two kinds, which matters for the 90-day roll-out:
- drivers (weather, demand, transfers, calendar) do not depend on storage, so
  they can be computed once for a whole observed or scenario weather path;
- state features depend on storage and are recomputed at every roll-out step.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

SIDES = ("european", "anatolian")
RAIN_WINDOWS = (1, 3, 7, 14, 30, 60, 90)
ET0_WINDOWS = (1, 7, 30)
BALANCE_WINDOWS = (30, 90)
WET_DAY_MM = 1.0
HEAVY_DAY_MM = 10.0
DAYS_SINCE_CAP = 90
LONGEST_WINDOW = 90

TARGET = "target_dv_pct"
TARGET_OK = "target_observed"

# Values that are not known at the end of day t in real use. In training they
# are the recorded monthly figures; in a forecast they come from a scenario
# (by default last year's profile). They are excluded from the leakage test.
SCENARIO_INPUTS = ("transfer_mm3_day", "melen_share")

OBSERVED_SOURCES = ("ibb_file", "iski_web", "edevlet", "news", "third_party")


def _days_since(event: pd.Series, cap: int) -> pd.Series:
    """Days since the last True in `event` (0 on the day itself), capped."""
    position = pd.Series(np.arange(len(event)), index=event.index, dtype=float)
    last = position.where(event).ffill()
    return (position - last).clip(upper=cap).fillna(cap)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Rain, snow, evaporation, temperature and water-balance features per side.

    Accumulations need a full window, so the first 89 days of any weather frame
    have missing 90-day values.
    """
    out: dict[str, pd.Series] = {}
    for side in SIDES:
        rain = weather[f"precip_mm_{side}"]
        et0 = weather[f"et0_mm_{side}"]
        tmean = weather[f"tmean_c_{side}"]
        for n in RAIN_WINDOWS:
            out[f"rain_{n}d_{side}"] = rain.rolling(n, min_periods=n).sum()
        out[f"wet_days_30d_{side}"] = (rain >= WET_DAY_MM).rolling(30, min_periods=30).sum()
        # Capped at 90 days, so a 90-day history is enough to compute it exactly.
        since = _days_since(rain >= HEAVY_DAY_MM, DAYS_SINCE_CAP)
        since.iloc[: DAYS_SINCE_CAP - 1] = np.nan
        out[f"days_since_10mm_{side}"] = since
        out[f"snow_7d_{side}"] = weather[f"snow_cm_{side}"].rolling(7, min_periods=7).sum()
        for n in ET0_WINDOWS:
            out[f"et0_{n}d_{side}"] = et0.rolling(n, min_periods=n).sum()
        out[f"tmean_{side}"] = tmean
        out[f"tmean_7d_{side}"] = tmean.rolling(7, min_periods=7).mean()
        for n in BALANCE_WINDOWS:
            out[f"rain_minus_et0_{n}d_{side}"] = (rain - et0).rolling(n, min_periods=n).sum()
    return pd.DataFrame(out, index=weather.index)


def demand_features(consumption_m3: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """City consumption in million m³ per day: the day itself and its 7-day mean."""
    daily = consumption_m3.reindex(index) / 1e6
    return pd.DataFrame(
        {
            "consumption_mm3": daily,
            "consumption_7d_mm3": daily.rolling(7, min_periods=4).mean(),
        },
        index=index,
    )


def transfer_features(transfers: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Melen and Yeşilçay transfer of the month, as million m³ per day, and Melen's share."""
    month = index.to_period("M").to_timestamp()
    days = pd.Series(index.days_in_month, index=index)
    total = pd.Series(transfers["transfer_m3"].reindex(month).to_numpy(), index=index)
    melen = pd.Series(transfers["melen_m3"].reindex(month).to_numpy(), index=index)
    return pd.DataFrame(
        {"transfer_mm3_day": total / days / 1e6, "melen_share": melen / total}, index=index
    )


def bayram_days(first_year: int, last_year: int) -> pd.DatetimeIndex:
    """Days of Ramazan and Kurban Bayramı, from the `holidays` package.

    The package computes the Islamic dates from the calendar, so a holiday can
    be a day off the officially announced one.
    """
    calendar = holidays.Turkey(years=range(first_year, last_year + 1))
    days = [day for day, name in calendar.items() if "Eid" in name]
    return pd.DatetimeIndex(sorted(days))


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    angle = 2 * np.pi * index.day_of_year / 365.25
    bayram = bayram_days(index[0].year, index[-1].year)
    return pd.DataFrame(
        {
            "doy_sin": np.sin(angle),
            "doy_cos": np.cos(angle),
            "month": index.month,
            "is_bayram": index.isin(bayram).astype(int),
        },
        index=index,
    )


def driver_features(
    weather: pd.DataFrame, consumption_m3: pd.Series, transfers: pd.DataFrame
) -> pd.DataFrame:
    """All features that do not depend on storage, on the weather frame's days."""
    index = weather.index
    drivers = pd.concat(
        [
            weather_features(weather),
            demand_features(consumption_m3, index),
            transfer_features(transfers, index),
            calendar_features(index),
        ],
        axis=1,
    )
    tmean_7d = drivers[[f"tmean_7d_{side}" for side in SIDES]].mean(axis=1)
    drivers["consumption_x_tmean"] = drivers["consumption_7d_mm3"] * tmean_7d
    return drivers


def state_features(total_pct: pd.Series | np.ndarray | float) -> dict:
    """Features of the storage level itself. Works on a series or on one value."""
    level = np.asarray(total_pct, dtype=float)
    return {
        "storage_pct": level,
        "room_to_full_pct": 100.0 - level,
        "below_50": np.where(np.isnan(level), np.nan, (level < 50).astype(float)),
    }


STATE_COLUMNS = tuple(state_features(0.0))


def build(
    storage: pd.DataFrame,
    weather: pd.DataFrame,
    consumption: pd.DataFrame,
    transfers: pd.DataFrame,
) -> pd.DataFrame:
    """Feature table on the storage days, with the target and its quality mark.

    `target_observed` is True only when both readings behind the target were
    published values. Train and score on those rows only: interpolated days
    would teach the model a straight line that nobody measured.
    """
    index = storage.index
    drivers = driver_features(weather, consumption["consumption_m3"], transfers).reindex(index)
    state = pd.DataFrame(state_features(storage["total_pct"]), index=index)
    table = pd.concat([state, drivers], axis=1)

    level = storage["total_pct"]
    observed = storage["source"].isin(OBSERVED_SOURCES) & level.notna()
    table[TARGET] = level.shift(-1) - level
    table[TARGET_OK] = observed & observed.shift(-1, fill_value=False)
    return table


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in (TARGET, TARGET_OK)]
