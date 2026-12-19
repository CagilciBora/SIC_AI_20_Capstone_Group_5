"""Forecasts re-made for past days, using only what was known on each day.

Run `uv run python -m reservoir.hindcast` for the validation years 2022-2023.
In those years no archived weather forecast exists, so all 90 days come from
ESP scenarios (past years' weather).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config, evaluate, features, scenarios
from .models import lgbm
from .models.baselines import load_table
from .rollout import roll_model


def esp_paths(model, columns: list[str], weather: pd.DataFrame, observed: pd.Series,
              starts: pd.DatetimeIndex) -> dict[pd.Timestamp, np.ndarray]:
    """Storage paths of shape (years, 90) for every origin, driven by ESP weather.

    Assumes the observed weather is known up to the origin day. In real use
    ERA5 arrives about five days late; see the status log.
    """
    driver_columns = columns[len(features.STATE_COLUMNS) :]
    drivers, sizes = [], []
    for origin in starts:
        scenario_weather, years = scenarios.esp_weather(origin, weather)
        drivers.append(scenarios.driver_paths(origin, scenario_weather, driver_columns))
        sizes.append(len(years))
    start_levels = np.repeat(observed[starts].to_numpy(), sizes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = roll_model(model, start_levels, np.concatenate(drivers), lgbm.state_array)
    return dict(zip(starts, np.split(paths, np.cumsum(sizes)[:-1])))


ERROR_BANK_CUTS = (2011, 2013, 2015, 2017, 2019)  # train to the end of each, test the next two years
ERROR_BANK_TREES = 400
ERROR_BANK_STEP_DAYS = 5
SEASON_WINDOW_DAYS = 45
DRAWS_PER_SCENARIO = 5


def model_error_bank(table: pd.DataFrame, columns: list[str], observed: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """90-day error tracks of the model itself, measured inside the training years.

    For each cut year the model is trained on everything up to that year and
    rolled out, with the recorded weather, from origins in the following two
    years. Recorded weather removes the weather uncertainty, so what is left
    (forecast minus observed, for days 1 to 90) is the error of the model.
    Nothing after 2021 is used. Returns the origins and an array (origins, 90).
    """
    all_starts, all_errors = [], []
    position = pd.Series(np.arange(len(observed)), index=observed.index)
    truth = observed.to_numpy()
    for cut in ERROR_BANK_CUTS:
        model = lgbm.train_lgbm(table, columns, train_end=f"{cut}-12-31", n_estimators=ERROR_BANK_TREES)
        starts = evaluate.origins(f"{cut + 1}-01-01", f"{cut + 2}-10-01", observed, ERROR_BANK_STEP_DAYS)
        paths = lgbm.observed_weather_paths(model, table, columns, observed, starts)
        actual = np.stack([truth[i + 1 : i + 1 + scenarios.HORIZON] for i in position[starts]])
        complete = ~np.isnan(actual).any(axis=1)
        all_starts.append(starts[complete])
        all_errors.append((paths - actual)[complete])
    return all_starts[0].append(all_starts[1:]), np.concatenate(all_errors)


def add_model_error(
    paths: np.ndarray,
    origin: pd.Timestamp,
    bank: tuple[pd.DatetimeIndex, np.ndarray],
    rng: np.random.Generator,
    draws: int = DRAWS_PER_SCENARIO,
) -> np.ndarray:
    """Widen weather-only paths by the model's own error.

    Each scenario path is copied `draws` times, and from each copy one whole
    90-day error track is subtracted, drawn from the bank among origins within
    45 calendar days of this origin's day of the year (errors are larger in the
    wet season). Using whole tracks keeps the way errors build up over time.
    """
    bank_starts, bank_errors = bank
    distance = np.abs(bank_starts.day_of_year.to_numpy() - origin.day_of_year)
    distance = np.minimum(distance, 365 - distance)
    pool = np.flatnonzero(distance <= SEASON_WINDOW_DAYS)
    chosen = rng.choice(pool, size=len(paths) * draws)
    return np.clip(np.repeat(paths, draws, axis=0) - bank_errors[chosen], 0.0, 100.0)


def main() -> None:
    table, observed = load_table()
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    first = pd.Timestamp(config.TRAIN_END) + pd.Timedelta(days=1)
    starts = evaluate.origins(first, str(config.VALID_END), observed)
    rng = np.random.default_rng(config.SEED)

    bank = model_error_bank(table, columns, observed)
    track = pd.DataFrame(bank[1][:, [29, 59, 89]], columns=[30, 60, 90])
    print(f"model-error bank: {len(bank[0])} origins, {bank[0][0].date()} to {bank[0][-1].date()}")
    print(pd.DataFrame({"mean error": track.mean(), "mean absolute error": track.abs().mean()}).round(2).T.to_string())

    rows = []
    weather_only = esp_paths(lgbm.train_lgbm(table, columns), columns, weather, observed, starts)
    with_error = {origin: add_model_error(paths, origin, bank, rng) for origin, paths in weather_only.items()}
    trees = esp_paths(lgbm.train_extra_trees(table, columns), columns, weather, observed, starts)
    for name, paths in [("LightGBM + ESP, weather spread only", weather_only),
                        ("LightGBM + ESP + model error", with_error),
                        ("Extra Trees + ESP, weather spread only", trees)]:
        scores = evaluate.ensemble_scores(paths, observed, last_target=str(config.VALID_END))
        summary = evaluate.summarise_ensemble(scores)
        summary.insert(0, "model", name)
        rows.append(summary.reset_index())
    result = pd.concat(rows, ignore_index=True)
    print(result.round(2).to_string(index=False))
    result.round(3).to_csv(config.TABLES / "esp_validation.csv", index=False)


if __name__ == "__main__":
    main()
