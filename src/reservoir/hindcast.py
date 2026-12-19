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


def main() -> None:
    table, observed = load_table()
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    first = pd.Timestamp(config.TRAIN_END) + pd.Timedelta(days=1)
    starts = evaluate.origins(first, str(config.VALID_END), observed)
    rows = []
    for name, model in [("LightGBM + ESP", lgbm.train_lgbm(table, columns)),
                        ("Extra Trees + ESP", lgbm.train_extra_trees(table, columns))]:
        paths = esp_paths(model, columns, weather, observed, starts)
        scores = evaluate.ensemble_scores(paths, observed, last_target=str(config.VALID_END))
        summary = evaluate.summarise_ensemble(scores)
        summary.insert(0, "model", name)
        rows.append(summary.reset_index())
    result = pd.concat(rows, ignore_index=True)
    print(result.round(2).to_string(index=False))
    result.round(3).to_csv(config.TABLES / "esp_validation.csv", index=False)


if __name__ == "__main__":
    main()
