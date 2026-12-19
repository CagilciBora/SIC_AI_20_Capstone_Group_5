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


def model_error_bank(table: pd.DataFrame, columns: list[str], observed: pd.Series,
                     cuts: tuple[int, ...] | None = None) -> tuple[pd.DatetimeIndex, np.ndarray]:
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
    for cut in cuts or ERROR_BANK_CUTS:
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
    tracks = draw_error_tracks(len(paths) * draws, origin, bank, rng)
    return np.clip(np.repeat(paths, draws, axis=0) - tracks, 0.0, 100.0)


def draw_error_tracks(n: int, origin: pd.Timestamp, bank: tuple[pd.DatetimeIndex, np.ndarray],
                      rng: np.random.Generator) -> np.ndarray:
    """`n` error tracks from the bank, from origins within 45 calendar days of this one."""
    bank_starts, bank_errors = bank
    distance = np.abs(bank_starts.day_of_year.to_numpy() - origin.day_of_year)
    distance = np.minimum(distance, 365 - distance)
    pool = np.flatnonzero(distance <= SEASON_WINDOW_DAYS)
    return bank_errors[rng.choice(pool, size=n)]


FORECAST_LEADS = 7

# The spread of the paths (weather scenarios plus model error) is still too narrow
# at long horizons: on 2022-2023 the 80% band held 78% / 76% / 71% of outcomes at
# 30 / 60 / 90 days. Each path's distance from the ensemble median is therefore
# stretched by a factor that grows linearly to 1.15 at day 90. The value 0.15 was
# fitted on 2022-2023 only (coverage 81% / 81% / 80% there).
SPREAD_GROWTH = 0.15


def widen(paths: np.ndarray, growth: float = SPREAD_GROWTH) -> np.ndarray:
    """Stretch the paths around their median, by 1 + growth * day / 90 on each day."""
    factor = 1.0 + growth * np.arange(1, paths.shape[1] + 1) / config.HORIZON_DAYS
    median = np.median(paths, axis=0)
    return np.clip(median + (paths - median) * factor, 0.0, 100.0)


def forecast_lookup(archive: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Archived deterministic forecasts as tables: rows = target day, columns = lead in days."""
    names = {"precip_mm": "precip_mm", "et0_mm": "et0_mm", "tmean_c": "tmean_c"}
    out = {}
    for side in features.SIDES:
        part = archive[archive["side"] == side]
        for ours, theirs in names.items():
            out[f"{ours}_{side}"] = part.pivot(index="date", columns="lead_days", values=theirs)
    return out


ERA5_DELAY_DAYS = 5
MIN_PAIRS_FOR_BIAS = 120


def bias_factors(origin: pd.Timestamp, weather: pd.DataFrame, lookup: dict[str, pd.DataFrame]) -> dict[tuple[str, int], float]:
    """Scale factors that bring the archived forecasts to the level of ERA5.

    For rain and evaporation, per side and lead: total ERA5 amount divided by
    total forecast amount over all days that were already verified when the
    forecast was made (ERA5 available, i.e. at least 5 days before the origin).
    With fewer than 120 such days the factor is 1. Kept between 0.5 and 2.
    """
    known_until = origin - pd.Timedelta(days=ERA5_DELAY_DAYS)
    factors = {}
    for column, table in lookup.items():
        if column.startswith("tmean"):
            continue
        truth = weather[column]
        for lead in range(1, FORECAST_LEADS + 1):
            forecast = table[lead][:known_until].dropna()
            factor = 1.0
            if len(forecast) >= MIN_PAIRS_FOR_BIAS and forecast.sum() > 0:
                factor = float(np.clip(truth.reindex(forecast.index).sum() / forecast.sum(), 0.5, 2.0))
            factors[(column, lead)] = factor
    return factors


def insert_issued_forecast(origin: pd.Timestamp, scenario_weather: dict[str, np.ndarray],
                           lookup: dict[str, pd.DataFrame], weather: pd.DataFrame | None = None,
                           honest_delay: bool = False, correct_bias: bool = False) -> bool:
    """Replace days 1-7 of every scenario with the forecast issued on the origin day.

    The forecast for day origin + k is the one made k days earlier. Returns
    False, and changes nothing, if any of the 7 days is not in the archive.

    honest_delay -- also replace the last 5 observed days (origin-4 ... origin)
                    with the one-day-ahead forecasts for them, because ERA5 for
                    those days did not exist yet on the origin day
    correct_bias -- scale forecast rain and evaporation with `bias_factors`
    """
    factors = bias_factors(origin, weather, lookup) if correct_bias else {}
    future, recent = {}, {}
    for column, table in lookup.items():
        picked = [table[k].get(origin + pd.Timedelta(days=k), np.nan) * factors.get((column, k), 1.0)
                  for k in range(1, FORECAST_LEADS + 1)]
        latest = [table[1].get(origin - pd.Timedelta(days=d), np.nan) * factors.get((column, 1), 1.0)
                  for d in range(ERA5_DELAY_DAYS - 1, -1, -1)]
        if np.isnan(picked).any() or (honest_delay and np.isnan(latest).any()):
            return False
        future[column], recent[column] = picked, latest
    first = scenarios.HISTORY_DAYS
    for column in lookup:
        scenario_weather[column][:, first : first + FORECAST_LEADS] = future[column]
        if honest_delay:
            scenario_weather[column][:, first - ERA5_DELAY_DAYS : first] = recent[column]
    return True


def run(model, columns: list[str], weather: pd.DataFrame, observed: pd.Series, starts: pd.DatetimeIndex,
        bank, rng: np.random.Generator, lookup: dict[str, pd.DataFrame] | None = None,
        honest_delay: bool = False, correct_bias: bool = False):
    """Forecast paths for every origin: (paths incl. model error, origins that used an issued forecast)."""
    driver_columns = columns[len(features.STATE_COLUMNS) :]
    drivers, sizes, with_forecast = [], [], []
    for origin in starts:
        scenario_weather, years = scenarios.esp_weather(origin, weather)
        scenario_weather = {c: v.copy() for c, v in scenario_weather.items()}
        if lookup is not None and insert_issued_forecast(origin, scenario_weather, lookup, weather, honest_delay, correct_bias):
            with_forecast.append(origin)
        drivers.append(scenarios.driver_paths(origin, scenario_weather, driver_columns))
        sizes.append(len(years))
    start_levels = np.repeat(observed[starts].to_numpy(), sizes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = roll_model(model, start_levels, np.concatenate(drivers), lgbm.state_array)
    paths = {
        origin: widen(add_model_error(part, origin, bank, rng))
        for origin, part in zip(starts, np.split(raw, np.cumsum(sizes)[:-1]))
    }
    return paths, pd.DatetimeIndex(with_forecast)


def daily_summary(paths: dict[pd.Timestamp, np.ndarray], period: str) -> pd.DataFrame:
    """Median and 10th/90th percentile of every forecast, for plots and the Replay page."""
    frames = []
    for origin, members in paths.items():
        p10, median, p90 = np.percentile(members, [10, 50, 90], axis=0)
        frames.append(pd.DataFrame({
            "origin": origin, "date": pd.date_range(origin + pd.Timedelta(days=1), periods=members.shape[1]),
            "median_pct": median, "p10_pct": p10, "p90_pct": p90, "period": period,
        }))
    return pd.concat(frames, ignore_index=True)


ALARM_AT = 0.5
ALARM_LEVELS = (0.2, 0.3, 0.5)


def evaluate_period(name, model, columns, table, weather, observed, record, first, last, train_end,
                    bank, rng, lookup=None) -> dict:
    """All scores of one period. Baselines learn from the days up to `train_end` only."""
    from .models import baselines

    starts = evaluate.origins(first, last, observed)
    starts = starts[starts <= weather[list(features.WEATHER_INPUTS)].dropna().index[-1]]
    # Where issued forecasts are used, the last 5 days before the origin also come from
    # forecasts: ERA5 for those days did not exist yet on the forecast day.
    paths, with_forecast = run(model, columns, weather, observed, starts, bank, rng, lookup, honest_delay=True)
    change = table[features.TARGET].where(table[features.TARGET_OK])
    history = baselines.HistoricalChanges(observed, record)
    history_paths = {origin: history.paths(origin) for origin in starts}

    rows = []
    for label, ensemble in [("LightGBM roll-out", paths), (history.name, history_paths)]:
        summary = evaluate.summarise_ensemble(evaluate.ensemble_scores(ensemble, observed, last))
        summary.insert(0, "model", label)
        rows.append(summary.reset_index())
    for baseline in [baselines.Persistence(observed), baselines.Climatology(observed, change, train_end),
                     baselines.Sarimax(observed, table, train_end, use_weather=False)]:
        summary = evaluate.summarise(evaluate.path_errors(baseline, starts, observed, last))
        summary["crps"] = summary["mae"]  # for a single path CRPS equals the absolute error
        summary.insert(0, "model", baseline.name)
        rows.append(summary.reset_index())
    scores = pd.concat(rows, ignore_index=True)
    scores.insert(0, "period", name)

    warn = {"LightGBM roll-out": evaluate.warning_table(paths, record),
            history.name: evaluate.warning_table(history_paths, record)}
    return {"name": name, "starts": starts, "with_forecast": with_forecast, "paths": paths,
            "scores": scores, "warnings": warn}


def main() -> None:
    table, observed = load_table()
    storage = pd.read_parquet(config.PROCESSED / "storage_daily.parquet")
    record = storage["total_pct"]  # includes interpolated short gaps; used only to decide events
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    lookup = forecast_lookup(pd.read_parquet(config.PROCESSED / "forecast_archive_daily.parquet"))
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    rng = np.random.default_rng(config.SEED)
    train_end, valid_end = str(config.TRAIN_END), str(config.VALID_END)

    # Validation: model trained to 2021, error bank from inside 2000-2021, ESP only.
    valid_model = lgbm.train_lgbm(table, columns)
    trees = valid_model.best_iteration_
    bank = model_error_bank(table, columns, observed)
    valid = evaluate_period("validation 2022-2023", valid_model, columns, table, weather, observed,
                            record[:valid_end], "2022-01-01", valid_end, train_end, bank, rng)

    # Test: same number of trees, refitted on 2000-2023; error bank extended by the
    # 2022-2023 roll-outs of the 2021 model; issued forecasts for days 1-7 where archived.
    test_model = lgbm.train_lgbm(table, columns, train_end=valid_end, n_estimators=trees)
    test_bank = model_error_bank(table, columns, observed, cuts=ERROR_BANK_CUTS + (2021,))
    last_day = str(observed.dropna().index[-1].date())
    test = evaluate_period("test 2024-2026", test_model, columns, table, weather, observed,
                           record, "2024-01-01", last_day, valid_end, test_bank, rng, lookup)

    config.TABLES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    all_scores, all_warning, all_lead, all_reliability, daily, probabilities = [], [], [], [], [], []
    for period in (valid, test):
        print(f"\n=== {period['name']}: {len(period['starts'])} forecast days, "
              f"{len(period['with_forecast'])} with an archived issued forecast for days 1-7 ===")
        print(period["scores"].drop(columns="period").round(2).to_string(index=False))
        all_scores.append(period["scores"])
        daily.append(daily_summary(period["paths"], period["name"]))
        for model_name, warn in period["warnings"].items():
            tag = dict(period=period["name"], model=model_name)
            all_warning.append(evaluate.warning_scores(warn, ALARM_AT).assign(**tag))
            all_lead.append(evaluate.lead_times(warn, record, ALARM_AT).assign(**tag))
            all_reliability.append(evaluate.reliability(warn).assign(**tag))
            probabilities.append(warn.assign(**tag))
    warning = pd.concat(all_warning, ignore_index=True)
    lead = pd.concat(all_lead, ignore_index=True)
    print(f"\n=== warning \"below 30% within H days\", alarm when probability >= {ALARM_AT} ===")
    print(warning.round(3).to_string(index=False))
    print("\n=== lead time in days before each crossing of 30% ===")
    print(lead.to_string(index=False))

    # The harder and more useful question: storage is still at or above 30% today.
    # Shown for several alarm levels, because a lower level warns earlier but cries wolf more often.
    everything = pd.concat(probabilities, ignore_index=True)
    above = everything[everything["origin_pct"] >= config.THRESHOLD_PCT]
    trade_off = []
    for (period_name, model_name), part in above.groupby(["period", "model"], sort=False):
        full = everything[(everything["period"] == period_name) & (everything["model"] == model_name)]
        for alarm_at in ALARM_LEVELS:
            scores = evaluate.warning_scores(part, alarm_at)
            lead_part = evaluate.lead_times(full, record, alarm_at)
            lead_part = lead_part.groupby("horizon")["lead_days"].agg(lambda d: " / ".join(map(str, d)))
            scores["lead_days_per_crossing"] = scores["horizon"].map(lead_part)
            trade_off.append(scores.assign(alarm_at=alarm_at, period=period_name, model=model_name))
    trade_off = pd.concat(trade_off, ignore_index=True)
    print("\n=== only days with storage still >= 30%; lead days listed per crossing in date order ===")
    shown = ["period", "model", "alarm_at", "horizon", "n", "events", "brier", "auc", "hits", "misses",
             "false_alarms", "precision", "recall", "lead_days_per_crossing"]
    print(trade_off[shown].round(3).to_string(index=False))
    trade_off[shown].round(4).to_csv(config.TABLES / "warning_trade_off_above_threshold.csv", index=False)

    pd.concat(all_scores, ignore_index=True).round(3).to_csv(config.TABLES / "hindcast_scores.csv", index=False)
    warning.round(4).to_csv(config.TABLES / "warning_scores.csv", index=False)
    lead.to_csv(config.TABLES / "warning_lead_times.csv", index=False)
    pd.concat(all_reliability, ignore_index=True).round(4).to_csv(config.TABLES / "warning_reliability.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(config.PROCESSED / "hindcast_daily.parquet")
    pd.concat(probabilities, ignore_index=True).to_parquet(config.PROCESSED / "hindcast_warnings.parquet")


if __name__ == "__main__":
    main()
