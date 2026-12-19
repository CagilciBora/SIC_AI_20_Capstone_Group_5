"""Baselines the main model has to beat.

- Persistence: the level stays where it is.
- Climatology: the level changes each day by the average change that calendar
  day saw in the training years.
- SARIMAX: a classical time-series model of the daily change, with calendar
  terms, in two versions: without weather, and with rainfall and evaporation.

Run `uv run python -m reservoir.models.baselines` to score them on 2022-2023.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config, evaluate, features
from ..rollout import roll_forward

HORIZON = config.HORIZON_DAYS
CLIMATOLOGY_SMOOTH_DAYS = 15
SARIMAX_ORDERS = ((1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (3, 0, 1), (2, 0, 2))
WEATHER_DRIVERS = ("rain_1d", "rain_3d", "rain_7d", "rain_30d", "rain_90d", "et0_7d")
CALENDAR_DRIVERS = ("doy_sin", "doy_cos")


class Persistence:
    name = "Persistence"

    def __init__(self, level: pd.Series):
        self.level = level

    def __call__(self, origin: pd.Timestamp) -> np.ndarray:
        return np.full(HORIZON, self.level[origin])


class Climatology:
    """Mean daily change per calendar day, learned from the training years only.

    The raw day-of-year means of about 21 years are noisy (one storm moves a
    single day's mean), so they are smoothed with a 15-day centred average that
    wraps around the turn of the year. 29 February uses the value of day 365.
    """

    name = "Day-of-year climatology"

    def __init__(self, level: pd.Series, change: pd.Series, train_end: str):
        self.level = level
        train = change[:train_end].dropna()
        by_day = train.groupby(np.minimum(train.index.day_of_year, 365)).mean()
        by_day = by_day.reindex(range(1, 366)).interpolate()
        pad = CLIMATOLOGY_SMOOTH_DAYS // 2
        wrapped = pd.concat([by_day.iloc[-pad:], by_day, by_day.iloc[:pad]])
        smooth = wrapped.rolling(CLIMATOLOGY_SMOOTH_DAYS, center=True).mean()
        self.by_day = smooth.iloc[pad:-pad]

    def __call__(self, origin: pd.Timestamp) -> np.ndarray:
        # The change from day t to t + 1 is indexed by day t, so the 90 steps
        # start on the origin day itself.
        days = pd.date_range(origin, periods=HORIZON).day_of_year.to_numpy().clip(max=365)
        return roll_forward(self.level[origin], self.by_day.loc[days].to_numpy())


class HistoricalChanges:
    """Ensemble baseline: the level does what it did from this date in each past year.

    One path per earlier year: today's level plus the change that year recorded
    over the following 1 ... 90 days. It needs no weather and no model, and it
    is the natural yardstick for the probability forecasts.
    """

    name = "Historical-change ensemble"

    def __init__(self, level: pd.Series, record: pd.Series):
        self.level = level  # observed levels, used for the starting point
        self.record = record  # full daily record, used for past years' changes
        self._values = record.to_numpy()

    def paths(self, origin: pd.Timestamp) -> np.ndarray:
        rows = []
        for year in range(self.record.index[0].year, origin.year):
            day = pd.Timestamp(year, origin.month, min(origin.day, 28) if origin.month == 2 else origin.day)
            if day < self.record.index[0] or day + pd.Timedelta(days=HORIZON) >= origin:
                continue
            i = self.record.index.get_loc(day)
            track = self._values[i : i + HORIZON + 1]
            if not np.isnan(track).any():
                rows.append(np.clip(self.level[origin] + track[1:] - track[0], 0.0, 100.0))
        return np.stack(rows)

    def __call__(self, origin: pd.Timestamp) -> np.ndarray:
        return np.median(self.paths(origin), axis=0)


class Sarimax:
    """ARMA model of the daily change with regression terms.

    The parameters are estimated once on the training years and then frozen;
    for each forecast the model only reads the history up to the origin.

    With `use_weather=True` the future rainfall and evaporation are the
    *observed* values. That is knowledge no real forecast has, so this version
    is an upper bound for SARIMAX, not a fair forecast. The honest version with
    forecast rainfall comes with the hindcast.
    """

    def __init__(
        self,
        level: pd.Series,
        table: pd.DataFrame,
        train_end: str,
        use_weather: bool,
        order: tuple[int, int, int] | None = None,
    ):
        self.level = level
        self.name = "SARIMAX, observed rain (upper bound)" if use_weather else "SARIMAX, calendar only"
        # Calendar terms are known for any date, so the index runs 90 days past the record.
        index = pd.date_range(table.index[0], table.index[-1] + pd.Timedelta(days=HORIZON))
        drivers = pd.DataFrame(index=index)
        if use_weather:
            for name in WEATHER_DRIVERS:
                drivers[name] = table[[f"{name}_{side}" for side in features.SIDES]].mean(axis=1)
        calendar = features.calendar_features(index)
        for name in CALENDAR_DRIVERS:
            drivers[name] = calendar[name]
        # Standardise with training statistics only.
        mean, std = drivers[:train_end].mean(), drivers[:train_end].std()
        self.drivers = ((drivers - mean) / std).dropna()
        self.change = table[features.TARGET].where(table[features.TARGET_OK]).reindex(self.drivers.index)

        train_y, train_x = self.change[:train_end], self.drivers[:train_end]
        if order is None:
            order = min(SARIMAX_ORDERS, key=lambda o: self._fit(train_y, train_x, o).aic)
        self.order = order
        self.fitted = self._fit(train_y, train_x, order)

    @staticmethod
    def _fit(y: pd.Series, x: pd.DataFrame, order: tuple[int, int, int]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SARIMAX(y, exog=x, order=order, trend="c").fit(disp=False, maxiter=200)

    def __call__(self, origin: pd.Timestamp) -> np.ndarray:
        # Row t holds the change t -> t + 1, which is known only at t + 1. So
        # the history ends the day before the origin, and the 90 steps to be
        # forecast are the rows origin ... origin + 89.
        last_known = origin - pd.Timedelta(days=1)
        future = pd.date_range(origin, periods=HORIZON)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = self.fitted.apply(self.change[:last_known], exog=self.drivers[:last_known])
            changes = state.forecast(HORIZON, exog=self.drivers.loc[future])
        return roll_forward(self.level[origin], changes.to_numpy())


def load_table() -> tuple[pd.DataFrame, pd.Series]:
    read = lambda name: pd.read_parquet(config.PROCESSED / f"{name}.parquet")
    storage = read("storage_daily")
    table = features.build(
        storage, read("weather_daily"), read("consumption_daily"), read("transfers_monthly")
    )
    observed = storage["total_pct"].where(storage["source"].isin(features.OBSERVED_SOURCES))
    return table, observed


def score_validation(step_days: int = 1) -> tuple[pd.DataFrame, dict]:
    table, observed = load_table()
    train_end, valid_end = str(config.TRAIN_END), str(config.VALID_END)
    change = table[features.TARGET].where(table[features.TARGET_OK])
    models = [
        Persistence(observed),
        Climatology(observed, change, train_end),
        Sarimax(observed, table, train_end, use_weather=False),
        Sarimax(observed, table, train_end, use_weather=True),
    ]
    first = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    starts = evaluate.origins(first, valid_end, observed, step_days)
    rows = []
    for model in models:
        errors = evaluate.path_errors(model, starts, observed, last_target=valid_end)
        summary = evaluate.summarise(errors)
        summary.insert(0, "model", model.name)
        rows.append(summary.reset_index())
    orders = {m.name: m.order for m in models if isinstance(m, Sarimax)}
    return pd.concat(rows, ignore_index=True), orders


def main() -> None:
    scores, orders = score_validation()
    print("SARIMAX orders chosen by AIC on the training years:", orders)
    print(scores.round(2).to_string(index=False))
    config.TABLES.mkdir(parents=True, exist_ok=True)
    scores.round(3).to_csv(config.TABLES / "baselines_validation.csv", index=False)


if __name__ == "__main__":
    main()
