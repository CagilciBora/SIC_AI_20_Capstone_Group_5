"""Experiments: can the storage model be improved?

    uv run python notebooks/model_improvement_experiments.py

Every variant is scored the same way on the development years 2012-2023, never
on the test period (2024 onwards). The model is retrained six times (data up to
the end of 2011, 2013, ... 2021) and each version forecasts the following two
years from an origin every 5 days:

- "observed weather": roll-out with the recorded weather (error of the model alone);
- "ESP": roll-out with the weather of every earlier year (an honest forecast).

Results go to reports/tables/model_improvement_experiments.csv.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from reservoir import config, features
from reservoir.evaluate import crps_ensemble
from reservoir.models import lgbm as base

CUTS = (2011, 2013, 2015, 2017, 2019, 2021)
STEP_DAYS = 5
H = config.HORIZON_DAYS
HORIZONS = config.WARNING_HORIZONS
TREES = 400
AR_LAGS = (1, 7, 30)


@dataclass
class Variant:
    name: str
    sides: tuple[str, ...] = features.SIDES
    long_windows: tuple[int, ...] = ()  # extra rain and rain-minus-evaporation sums, in days
    autoregressive: bool = False  # recent storage changes as state features
    half_life_years: float | None = None  # weight recent training years more
    params: dict = field(default_factory=dict)
    monotone: bool = False  # more rain can never lower the predicted change
    wetness_decays: tuple[float, ...] = ()  # antecedent precipitation index: sum of rain(t - i) * decay^i
    seeds: int = 1  # average this many models that differ only in their random seed
    trees: int = TREES
    direct: bool = False  # also fit the direct-horizon benchmark
    demand: bool = False  # water supplied in the same month one year earlier, as a driver


def side_features(rain, et0, tmean, side, long_windows, wetness_decays=()):
    from scipy.signal import lfilter

    r = features._rolling
    out = {}
    for decay in wetness_decays:
        out[f"rain_wetness_{decay}_{side}"] = lfilter([1.0], [1.0, -decay], rain, axis=-1)
    for n in features.RAIN_WINDOWS + tuple(long_windows):
        out[f"rain_{n}d_{side}"] = r(rain, n)
    out[f"wet_days_30d_{side}"] = r((rain >= 1.0).astype(float), 30)
    since = features._days_since(rain >= 10.0, 90)
    since[..., :89] = np.nan
    out[f"days_since_10mm_{side}"] = since
    for n in features.ET0_WINDOWS:
        out[f"et0_{n}d_{side}"] = r(et0, n)
    out[f"tmean_{side}"] = tmean
    out[f"tmean_7d_{side}"] = r(tmean, 7, "mean")
    for n in features.BALANCE_WINDOWS + tuple(long_windows):
        out[f"rain_minus_et0_{n}d_{side}"] = r(rain - et0, n)
    return out


def weather_features(arrays: dict, variant: Variant) -> dict:
    out = {}
    for side in variant.sides:
        out.update(side_features(arrays[f"precip_mm_{side}"], arrays[f"et0_mm_{side}"],
                                 arrays[f"tmean_c_{side}"], side, variant.long_windows, variant.wetness_decays))
    return out


def state_matrix(history: np.ndarray, variant: Variant) -> np.ndarray:
    """State features from level histories of shape (paths, 31): oldest first, today last."""
    level = history[:, -1]
    columns = [level, 100.0 - level, (level < 50).astype(float)]
    if variant.autoregressive:
        columns += [level - history[:, -1 - lag] for lag in AR_LAGS]
    return np.column_stack(columns)


class Data:
    def __init__(self, weather: pd.DataFrame, storage: pd.DataFrame):
        self.days = pd.date_range(weather.index[0], "2023-12-31")
        self.weather = weather.reindex(self.days)
        level = storage["total_pct"].reindex(self.days)
        self.level = level.to_numpy()
        ok = storage["source"].isin(features.OBSERVED_SOURCES).reindex(self.days, fill_value=False).to_numpy()
        self.target = np.append(self.level[1:] - self.level[:-1], np.nan)
        self.target_ok = ok & np.append(ok[1:], False) & ~np.isnan(self.target)
        self.calendar = features.calendar_features(self.days).to_numpy(dtype=float)
        self.position = pd.Series(np.arange(len(self.days)), index=self.days)

        self.history_level = self.level  # what the forecaster sees before the origin
        self.origin_ok = np.ones(len(self.days), dtype=bool)

    def history(self, i: np.ndarray, seen: bool = False) -> np.ndarray:
        level = self.history_level if seen else self.level
        return np.stack([level[k - 30 : k + 1] for k in i])

    def punch_gaps(self, storage: pd.DataFrame, first: str) -> None:
        """Hide levels from `first` on in the pattern of the real record after 19 Feb 2024.

        Hidden days in gaps of at most 7 days are filled by linear interpolation,
        longer gaps stay missing: exactly how the real record was built. Only
        what the forecaster sees changes; training and scoring use the true levels.
        """
        pattern = storage.loc["2024-02-20":, "source"].isin(features.OBSERVED_SOURCES).to_numpy()
        start = self.position[pd.Timestamp(first)]
        pattern = pattern[: len(self.days) - start]
        seen = pd.Series(self.level.copy(), index=self.days)
        seen.iloc[start : start + len(pattern)] = np.where(pattern, seen.iloc[start : start + len(pattern)], np.nan)
        seen = seen.interpolate(limit=7, limit_area="inside")
        gap = seen.isna().astype(int).groupby(seen.notna().cumsum()).transform("sum")  # leave long gaps empty
        self.history_level = seen.where(~((gap > 0) & seen.isna())).to_numpy()
        self.origin_ok = np.ones(len(self.days), dtype=bool)
        self.origin_ok[start : start + len(pattern)] = pattern


def evaluate(variant: Variant, data: Data) -> pd.DataFrame:
    full_calendar = data.calendar
    if variant.demand:
        data = __import__("copy").copy(data)
        data.calendar = np.column_stack([full_calendar, data.demand_last_year])
    arrays = {c: data.weather[c].to_numpy() for c in data.weather.columns}
    observed_features = np.column_stack(list(weather_features(arrays, variant).values()) + [data.calendar])
    history_days = max(90, *variant.long_windows) if variant.long_windows else 90
    if variant.wetness_decays:
        history_days = 365  # long enough for the oldest rain to have faded out of the index
    names = list(weather_features(arrays, variant))
    n_state = state_matrix(np.zeros((1, 31)), variant).shape[1]
    constraints = [0] * n_state + [1 if n.startswith("rain_") and "minus" not in n else 0 for n in names] + [0] * data.calendar.shape[1]
    first_usable = data.position[pd.Timestamp("2000-10-23")] + 31
    all_rows = np.arange(len(data.days))
    X_all = np.full((len(data.days), state_matrix(np.zeros((1, 31)), variant).shape[1] + observed_features.shape[1]), np.nan)
    X_all[first_usable:] = np.hstack([state_matrix(data.history(all_rows[first_usable:]), variant), observed_features[first_usable:]])
    usable = data.target_ok & (all_rows >= first_usable)
    years = data.days.year.to_numpy()
    rows = []
    for cut in CUTS:
        train = usable & (years <= cut)
        weight = None
        if variant.half_life_years:
            weight = 0.5 ** ((cut - years[train]) / variant.half_life_years)
        extra = {"monotone_constraints": constraints} if variant.monotone else {}
        members = [
            lgb.LGBMRegressor(**{**base.PARAMS, "n_estimators": variant.trees, **variant.params, **extra,
                                 "random_state": config.SEED + seed}).fit(X_all[train], data.target[train], sample_weight=weight)
            for seed in range(variant.seeds)
        ]

        class model:  # noqa: N801 - small stand-in with the same predict() as one model
            @staticmethod
            def predict(X):
                return np.mean([m.predict(X) for m in members], axis=0)

        starts = pd.date_range(f"{cut + 1}-01-01", f"{cut + 2}-10-01", freq=f"{STEP_DAYS}D")
        starts = starts[data.origin_ok[data.position[starts].to_numpy()]]
        i0 = data.position[starts].to_numpy()

        def roll(history, drivers):
            history = history.copy()
            paths = np.empty(drivers.shape[:2])
            for k in range(H):
                X = np.hstack([state_matrix(history, variant), drivers[:, k, :]])
                level = np.clip(history[:, -1] + model.predict(X), 0.0, 100.0)
                history = np.column_stack([history[:, 1:], level])
                paths[:, k] = level
            return paths

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs_paths = roll(data.history(i0, seen=True), np.stack([observed_features[i : i + H] for i in i0]))
            drivers, sizes = [], []
            for origin, i in zip(starts, i0):
                past_years = range(data.days[0].year + (1 if history_days > 90 else 0), origin.year)
                source = data.position[[pd.Timestamp(y, origin.month, min(origin.day, 28)) for y in past_years]].to_numpy()
                scenario = {}
                for column, values in arrays.items():
                    past = np.broadcast_to(values[i - history_days + 1 : i + 1], (len(source), history_days))
                    future = np.stack([values[p + 1 : p + H] for p in source])
                    scenario[column] = np.hstack([past, future])
                weather_part = np.stack([v[:, history_days - 1 :] for v in weather_features(scenario, variant).values()], axis=-1)
                calendar = np.broadcast_to(data.calendar[i : i + H], (len(source), H, data.calendar.shape[1]))
                drivers.append(np.concatenate([weather_part, calendar], axis=-1))
                sizes.append(len(source))
            esp = roll(np.repeat(data.history(i0, seen=True), sizes, axis=0), np.concatenate(drivers))
        esp = np.split(esp, np.cumsum(sizes)[:-1])
        for n, i in enumerate(i0):
            for h in HORIZONS:
                actual = data.level[i + h]
                members = esp[n][:, h - 1]
                probability = float((esp[n][:, :h].min(axis=1) < config.THRESHOLD_PCT).mean())
                event = float(np.nanmin(data.level[i + 1 : i + h + 1]) < config.THRESHOLD_PCT)
                rows.append((variant.name, cut, data.days[i], h, obs_paths[n, h - 1] - actual,
                             np.median(members) - actual, crps_ensemble(members, actual),
                             data.level[i], probability, event))
        if variant.direct:
            # Benchmark without roll-out: one model per horizon predicts the change over h days
            # straight from today's features. It cannot use weather scenarios.
            for h in HORIZONS:
                change = np.full(len(data.days), np.nan)
                change[:-h] = data.level[h:] - data.level[:-h]
                fit = usable & (years <= cut) & ~np.isnan(change)
                fit[data.position[pd.Timestamp(f"{cut}-12-31")] - h + 1 :] = False  # target must end inside the training years
                direct = lgb.LGBMRegressor(**{**base.PARAMS, "n_estimators": variant.trees}).fit(X_all[fit], change[fit])
                error = data.level[i0] + direct.predict(X_all[i0]) - data.level[i0 + h]
                rows += [(variant.name + " [direct, no roll-out]", cut, data.days[i], h, np.nan, e, abs(e), data.level[i], np.nan, np.nan)
                         for i, e in zip(i0, error)]
    return pd.DataFrame(rows, columns=["variant", "cut", "origin", "horizon", "observed_weather_error", "esp_error",
                                       "esp_crps", "origin_level", "probability", "event"])


def summarise(result: pd.DataFrame) -> pd.DataFrame:
    grouped = result.groupby(["variant", "horizon"], sort=False)
    table = pd.DataFrame({
        "mae_observed_weather": grouped["observed_weather_error"].apply(lambda e: e.abs().mean()),
        "bias_observed_weather": grouped["observed_weather_error"].mean(),
        "mae_esp": grouped["esp_error"].apply(lambda e: e.abs().mean()),
        "bias_esp": grouped["esp_error"].mean(),
        "crps_esp": grouped["esp_crps"].mean(),
    })
    return table.unstack("horizon").round(2)


def load(extra_points: dict[str, str] | None = None) -> Data:
    """Processed weather and storage; `extra_points` maps a side name to an ERA5 CSV from Open-Meteo."""
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    weather = weather[[c for c in weather.columns if c.startswith(("precip_mm", "et0_mm", "tmean_c"))]]
    for side, path in (extra_points or {}).items():
        raw = pd.read_csv(path, skiprows=3, index_col=0, parse_dates=True)
        weather[f"precip_mm_{side}"] = raw["precipitation_sum (mm)"]
        weather[f"et0_mm_{side}"] = raw["et0_fao_evapotranspiration (mm)"]
        weather[f"tmean_c_{side}"] = raw["temperature_2m_mean (°C)"]
    return Data(weather, pd.read_parquet(config.PROCESSED / "storage_daily.parquet"))


AR = dict(autoregressive=True)
ROUND_1 = [
    Variant("current model"),
    Variant("+ recent storage changes (1, 7, 30 days)", **AR),
    Variant("+ 180- and 365-day rain sums", long_windows=(180, 365)),
    Variant("+ both", long_windows=(180, 365), **AR),
    Variant("recent years weighted more (half-life 5 years)", half_life_years=5),
]
ROUND_2 = [
    Variant("recent changes + rain can only raise the level", monotone=True, **AR),
    Variant("recent changes + wetness index (decay 0.9, 0.97)", wetness_decays=(0.9, 0.97), **AR),
    Variant("recent changes + wetness + monotone", wetness_decays=(0.9, 0.97), monotone=True, **AR),
    Variant("recent changes, average of 5 seeds", seeds=5, **AR),
    Variant("recent changes, 150 trees", trees=150, **AR),
    Variant("recent changes, 1000 trees", trees=1000, **AR),
    Variant("recent changes, linear trees", params={"linear_tree": True, "linear_lambda": 1.0}, **AR),
]
EXTRA_POINTS = {"istranca": "era5_istranca.csv", "east": "era5_east.csv"}
ROUND_3 = [
    Variant("rain can only raise the level (no recent changes)", monotone=True),
    Variant("recent changes + monotone + Istranca and eastern points", sides=features.SIDES + tuple(EXTRA_POINTS), monotone=True, **AR),
    Variant("recent changes + Istranca and eastern weather points", sides=features.SIDES + tuple(EXTRA_POINTS), **AR),
]


ROUND_6 = [
    Variant("current model"),
    Variant("+ water supplied in the same month last year", demand=True),
]
ROUND_4 = [
    Variant("current model", direct=True),
    Variant("recent changes + rain can only raise the level", monotone=True, direct=True, **AR),
]


def main() -> None:
    """Usage: model_improvement_experiments.py [round number] [folder with the extra ERA5 files]."""
    which = sys.argv[1] if len(sys.argv) > 1 else "1"
    variants = {"1": ROUND_1, "2": ROUND_2, "3": ROUND_3, "4": ROUND_4, "5": ROUND_4, "6": ROUND_6}[which]
    extra = {side: f"{sys.argv[2]}/{name}" for side, name in EXTRA_POINTS.items()} if which == "3" else None
    data = load(extra)
    if which == "6":  # monthly supplied water 2000-2023 built from two IBB files (see the status log)
        monthly = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True).iloc[:, 0]
        last_year = (data.days - pd.DateOffset(years=1)).to_period("M").to_timestamp()
        data.demand_last_year = monthly.reindex(last_year).to_numpy()
    if which == "5":  # the two candidates again, but with the post-2024 gap pattern laid over 2020-2022
        data.punch_gaps(pd.read_parquet(config.PROCESSED / "storage_daily.parquet"), "2020-01-01")
    results = []
    for variant in variants:
        results.append(evaluate(variant, data))
        print(variant.name, "done", flush=True)
    result = pd.concat(results, ignore_index=True)
    pd.set_option("display.width", 250)
    print(summarise(result).to_string())
    result.to_parquet(config.PROCESSED / f"model_improvement_round{which}.parquet")
    summarise(result).to_csv(config.TABLES / f"model_improvement_round{which}.csv")


if __name__ == "__main__":
    main()
