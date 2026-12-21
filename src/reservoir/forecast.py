"""Today's 90-day forecast of total storage, and what-if scenarios on top of it.

    uv run python -m reservoir.forecast

Needs today's saved weather forecasts (`reservoir.collect.forecasts`) and an
up-to-date build (`reservoir.clean.build`). Writes

- `data/processed/forecast_latest.parquet`: one row per future day with the
  median, the 10th and 90th percentile and the chance of having been below 30%;
- `app/data/`: everything the Streamlit app needs (the model, the weather
  scenarios, the reference demand, the recent record, the hindcast tables), so
  the app can recompute scenarios without access to the raw data.
"""

from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, features, hindcast, scenarios
from .models import lgbm
from .rollout import roll_model

N_PATHS = 500
APP_DATA = config.ROOT / "app" / "data"
H = config.HORIZON_DAYS


@dataclass
class Bundle:
    """Everything needed to (re)compute the forecast paths for one origin day."""

    origin: pd.Timestamp
    origin_pct: float
    capacity_m3: float
    columns: list[str]
    weather: dict[str, np.ndarray]  # scenario weather, each (paths, 179): 90 past days, 89 future days
    error_tracks: np.ndarray  # (paths, 90) model-error tracks, fixed so scenarios differ only by their inputs
    consumption_mm3: np.ndarray  # (90,) reference consumption, million m3 per day (same days last year)
    transfer_mm3: np.ndarray  # (90,) reference transfers, million m3 per day (same months last year)
    info: dict

    @property
    def days(self) -> pd.DatetimeIndex:
        return pd.date_range(self.origin + pd.Timedelta(days=1), periods=H)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "bundle.npz", error_tracks=self.error_tracks, consumption_mm3=self.consumption_mm3,
            transfer_mm3=self.transfer_mm3, **{f"weather__{k}": v for k, v in self.weather.items()},
        )
        meta = {"origin": str(self.origin.date()), "origin_pct": self.origin_pct, "capacity_m3": self.capacity_m3,
                "columns": self.columns, "info": self.info}
        (folder / "bundle.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Bundle":
        meta = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        arrays = np.load(folder / "bundle.npz")
        weather = {k.removeprefix("weather__"): arrays[k] for k in arrays.files if k.startswith("weather__")}
        return cls(pd.Timestamp(meta["origin"]), meta["origin_pct"], meta["capacity_m3"], meta["columns"], weather,
                   arrays["error_tracks"], arrays["consumption_mm3"], arrays["transfer_mm3"], meta["info"])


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


def compute_paths(bundle: Bundle, model, consumption_change_pct: float = 0.0, transfer_change_pct: float = 0.0,
                  rain_factor: float = 1.0) -> np.ndarray:
    """Storage paths (paths, 90) for the bundle, optionally under a what-if scenario.

    consumption_change_pct, transfer_change_pct -- change against the reference
        profile in percent; applied as a direct water-balance term (water not
        drawn, or brought in, stays in the reservoirs one to one)
    rain_factor -- multiplies the rain of all future days in every weather scenario
    """
    weather = bundle.weather
    if rain_factor != 1.0:
        weather = {k: v.copy() for k, v in weather.items()}
        for column in weather:
            if column.startswith("precip_mm"):
                weather[column][:, scenarios.HISTORY_DAYS :] *= rain_factor
    drivers = scenarios.driver_paths(bundle.origin, weather, bundle.columns[len(features.STATE_COLUMNS) :])
    offsets = scenarios.withdrawal_offset(
        bundle.consumption_mm3 * consumption_change_pct / 100.0,
        bundle.transfer_mm3 * transfer_change_pct / 100.0,
        bundle.capacity_m3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = roll_model(model, np.full(len(drivers), bundle.origin_pct), drivers, lgbm.state_array, offsets)
    return hindcast.widen(np.clip(paths - bundle.error_tracks, 0.0, 100.0))


def feature_group(name: str) -> str:
    """Plain-language group of a model feature, for the per-forecast explanation."""
    if name in features.STATE_COLUMNS:
        return "Current storage level"
    if name.startswith("rain_minus_et0"):
        return "Rain minus evaporation, last 30 to 90 days"
    if name.startswith(("rain_", "wet_days", "days_since")):
        return "Rain, recent and expected"
    if name.startswith(("et0_", "tmean")):
        return "Evaporation and temperature"
    return "Time of year"


def explain_paths(bundle: Bundle, model, days: int = 30, every: int = 5) -> pd.Series:
    """What moves the forecast over the next `days` days, in percentage points per feature group.

    At every step of the roll-out the model's predicted change is split into
    SHAP contributions (LightGBM's own `pred_contrib`); they are averaged over
    the paths and summed over the days. "Average day" is the model's mean daily
    change over the training record. The parts add up to the mean change of
    the paths before the model-error tracks and the limits at 0 and 100% are
    applied, so the total is close to, not equal to, the published median.
    """
    weather = {k: v[::every] for k, v in bundle.weather.items()}  # every fifth path is enough for a mean
    drivers = scenarios.driver_paths(bundle.origin, weather, bundle.columns[len(features.STATE_COLUMNS) :])
    level = np.full(len(drivers), bundle.origin_pct)
    total = np.zeros(len(bundle.columns) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(days):
            X = np.hstack([lgbm.state_array(level), drivers[:, k, :]])
            parts = model.predict(X, pred_contrib=True)
            total += parts.mean(axis=0)
            level = np.clip(level + parts.sum(axis=1), 0.0, 100.0)
    groups = [feature_group(c) for c in bundle.columns] + ["Average day of the record"]
    return pd.Series(total, index=groups).groupby(level=0).sum().sort_values()


def reference_demand(origin: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Consumption and transfers of the same 90 days one year earlier, million m3 per day."""
    days = pd.date_range(origin + pd.Timedelta(days=1), periods=H) - pd.DateOffset(years=1)
    consumption = pd.read_parquet(config.PROCESSED / "consumption_daily.parquet")["consumption_m3"] / 1e6
    transfers = pd.read_parquet(config.PROCESSED / "transfers_monthly.parquet")["transfer_m3"] / 1e6
    per_day = transfers / transfers.index.days_in_month
    month = days.to_period("M").to_timestamp()
    reference_c = consumption.reindex(days).to_numpy()
    reference_t = per_day.reindex(month).to_numpy()
    # Where last year has no value, fall back to the latest known value for that calendar month.
    by_month_c = consumption.groupby(consumption.index.month).apply(lambda s: s.dropna().iloc[-30:].mean())
    by_month_t = per_day.dropna().groupby(per_day.dropna().index.month).last()
    reference_c = np.where(np.isnan(reference_c), by_month_c.reindex(days.month).to_numpy(), reference_c)
    reference_t = np.where(np.isnan(reference_t), by_month_t.reindex(days.month).to_numpy(), reference_t)
    return reference_c, reference_t


def prepare(n_paths: int = N_PATHS) -> tuple[Bundle, lgb.LGBMRegressor]:
    from .models.baselines import load_table

    table, observed = load_table()
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    archive = pd.read_parquet(config.PROCESSED / "forecast_archive_daily.parquet")
    storage = pd.read_parquet(config.PROCESSED / "storage_daily.parquet")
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
    consumption, transfer = reference_demand(origin)
    info = {
        "issued": str(issued.date()), "trees": int(trees), "paths": n_paths,
        "recent_days_filled_from_forecasts": filled,
        "weather_sources": sources["weather_source"].value_counts().to_dict(),
        "origin_source": str(storage.loc[origin, "source"]),
    }
    bundle = Bundle(origin, float(observed[origin]), float(storage.loc[origin, "capacity_m3"]), columns,
                    scenario_weather, hindcast.draw_error_tracks(n_paths, origin, bank, rng), consumption, transfer, info)
    return bundle, model


def export_app_data(bundle: Bundle, model: lgb.LGBMRegressor, folder: Path = APP_DATA) -> None:
    """Write everything the app reads: small files that can be committed with the app."""
    bundle.save(folder)
    model.booster_.save_model(str(folder / "model.txt"))
    storage = pd.read_parquet(config.PROCESSED / "storage_daily.parquet")
    storage[storage.index >= "2021-06-01"].to_parquet(folder / "storage_recent.parquet")
    consumption = pd.read_parquet(config.PROCESSED / "consumption_daily.parquet")
    consumption.iloc[-60:].to_parquet(folder / "consumption_recent.parquet")
    for name in ("hindcast_daily", "hindcast_warnings"):
        source = config.PROCESSED / f"{name}.parquet"
        if source.exists():
            shutil.copy(source, folder / f"{name}.parquet")
    scores = config.ROOT / "reports" / "tables" / "hindcast_scores.csv"
    if scores.exists():
        shutil.copy(scores, folder / "hindcast_scores.csv")


def main() -> None:
    bundle, model = prepare()
    summary = summarise_paths(compute_paths(bundle, model), bundle.days)
    print(f"origin: {bundle.origin.date()} at {bundle.origin_pct:.2f}%")
    for key, value in bundle.info.items():
        print(f"{key}: {value}")
    print(summary.iloc[[0, 6, 13, 29, 59, 89]].round(2).to_string())
    summary.to_parquet(config.PROCESSED / "forecast_latest.parquet")
    export_app_data(bundle, model)
    print("app data written to", APP_DATA.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
