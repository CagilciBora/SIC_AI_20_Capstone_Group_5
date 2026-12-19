"""Today's 90-day forecast of total storage.

    uv run python -m reservoir.forecast

Needs today's saved weather forecasts (`reservoir.collect.forecasts`) and an
up-to-date build (`reservoir.clean.build`). Writes
`data/processed/forecast_latest.parquet`: one row per future day with the
median, the 10th and 90th percentile and the chance of having been below 30%.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, features, hindcast, scenarios
from .models import lgbm
from .models.baselines import load_table
from .rollout import roll_model

N_PATHS = 1000


def latest_forecast_folder(root: Path = config.RAW_OPEN_METEO / "forecasts") -> Path:
    folders = sorted(p for p in root.iterdir() if (p / "ensemble_european.json").exists())
    if not folders:
        raise FileNotFoundError("no saved forecasts; run reservoir.collect.forecasts first")
    return folders[-1]


def summarise_paths(paths: np.ndarray, days: pd.DatetimeIndex, threshold: float = config.THRESHOLD_PCT) -> pd.DataFrame:
    """Per future day: median, 10th and 90th percentile, chance of having gone below the threshold."""
    p10, median, p90 = np.percentile(paths, [10, 50, 90], axis=0)
    ever_below = np.maximum.accumulate(paths < threshold, axis=1).mean(axis=0)
    return pd.DataFrame(
        {"median_pct": median, "p10_pct": p10, "p90_pct": p90, "prob_below_threshold": ever_below},
        index=days.rename("date"),
    )


def run(n_paths: int = N_PATHS) -> tuple[pd.DataFrame, dict]:
    table, observed = load_table()
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    archive = pd.read_parquet(config.PROCESSED / "forecast_archive_daily.parquet")
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    rng = np.random.default_rng(config.SEED)

    origin = observed.dropna().index[-1]
    folder = latest_forecast_folder()
    issued = pd.Timestamp(folder.name)
    if not origin <= issued <= origin + pd.Timedelta(days=7):
        raise ValueError(f"forecasts issued {issued.date()} do not fit the last storage day {origin.date()}")

    # Number of trees from early stopping on 2022-2023, then refit on every observed day.
    trees = lgbm.train_lgbm(table, columns).best_iteration_
    model = lgbm.train_lgbm(table, columns, train_end=table.index[-1], n_estimators=trees)
    bank = hindcast.model_error_bank(table, columns, observed)

    known, filled = scenarios.known_weather(weather, archive, issued - pd.Timedelta(days=1))
    scenario_weather, sources = scenarios.live_weather(origin, known, weather, folder, rng, n_paths)
    drivers = scenarios.driver_paths(origin, scenario_weather, columns[len(features.STATE_COLUMNS) :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = roll_model(model, np.full(n_paths, observed[origin]), drivers, lgbm.state_array)
    paths = hindcast.widen(hindcast.add_model_error(paths, origin, bank, rng, draws=1))

    days = pd.date_range(origin + pd.Timedelta(days=1), periods=config.HORIZON_DAYS)
    summary = summarise_paths(paths, days)
    # Row d is the level on day d; the weather driving the step into it is that of day d - 1.
    info = {
        "origin": origin, "origin_pct": float(observed[origin]), "issued": issued, "trees": trees,
        "recent_days_filled_from_forecasts": filled,
        "weather_sources": sources["weather_source"].value_counts().to_dict(),
    }
    return summary, info


def main() -> None:
    summary, info = run()
    for key, value in info.items():
        print(f"{key}: {value}")
    print(summary.iloc[[0, 6, 13, 29, 59, 89]].round(2).to_string())
    summary.attrs = {}
    summary.to_parquet(config.PROCESSED / "forecast_latest.parquet")


if __name__ == "__main__":
    main()
