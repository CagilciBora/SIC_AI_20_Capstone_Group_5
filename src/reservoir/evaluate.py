"""Scoring of 90-day storage paths against what was observed."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import config

Forecaster = Callable[[pd.Timestamp], np.ndarray]
"""Takes an origin day, returns the forecast levels for the next 90 days."""


def origins(first: str, last: str, observed: pd.Series, step_days: int = 1) -> pd.DatetimeIndex:
    """Forecast start days in [first, last] on which the level was observed."""
    days = pd.date_range(first, last, freq=f"{step_days}D")
    return days[observed.reindex(days).notna().to_numpy()]


def path_errors(
    forecaster: Forecaster,
    starts: pd.DatetimeIndex,
    observed: pd.Series,
    last_target: str | pd.Timestamp,
    horizons: tuple[int, ...] = config.WARNING_HORIZONS,
) -> pd.DataFrame:
    """Forecast minus observed, one row per origin and horizon.

    A pair is kept only if the target day is on or before `last_target` (so a
    validation score never reaches into the test period) and was observed.
    """
    last_target = pd.Timestamp(last_target)
    rows = []
    for start in starts:
        path = forecaster(start)
        for h in horizons:
            target = start + pd.Timedelta(days=h)
            actual = observed.get(target, np.nan)
            if target <= last_target and not np.isnan(actual):
                rows.append((start, h, path[h - 1], actual))
    table = pd.DataFrame(rows, columns=["origin", "horizon", "forecast", "observed"])
    table["error"] = table["forecast"] - table["observed"]
    return table


def summarise(errors: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and mean error (bias) per horizon, in percentage points."""
    grouped = errors.groupby("horizon")["error"]
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "mae": grouped.apply(lambda e: e.abs().mean()),
            "rmse": grouped.apply(lambda e: np.sqrt((e**2).mean())),
            "bias": grouped.mean(),
        }
    )


def crps_ensemble(members: np.ndarray, observed: float) -> float:
    """Continuous ranked probability score of an ensemble for one outcome.

    Mean distance of the members to the outcome, minus half the mean distance
    between members. Lower is better; for a single member it equals the
    absolute error, so it compares directly with MAE.
    """
    members = np.asarray(members, dtype=float)
    spread = np.abs(members[:, None] - members[None, :]).mean()
    return float(np.abs(members - observed).mean() - 0.5 * spread)


def ensemble_scores(
    paths: dict[pd.Timestamp, np.ndarray],
    observed: pd.Series,
    last_target: str | pd.Timestamp,
    horizons: tuple[int, ...] = config.WARNING_HORIZONS,
) -> pd.DataFrame:
    """One row per origin and horizon: median, 10th and 90th percentile, CRPS.

    `paths[origin]` has shape (scenarios, 90).
    """
    last_target = pd.Timestamp(last_target)
    rows = []
    for origin, members in paths.items():
        for h in horizons:
            target = origin + pd.Timedelta(days=h)
            actual = observed.get(target, np.nan)
            if target > last_target or np.isnan(actual):
                continue
            at_h = members[:, h - 1]
            p10, median, p90 = np.percentile(at_h, [10, 50, 90])
            rows.append((origin, h, actual, median, p10, p90, crps_ensemble(at_h, actual)))
    return pd.DataFrame(rows, columns=["origin", "horizon", "observed", "median", "p10", "p90", "crps"])


def summarise_ensemble(scores: pd.DataFrame) -> pd.DataFrame:
    """Per horizon: error of the median, CRPS, and coverage and width of the 80% interval."""
    error = scores["median"] - scores["observed"]
    inside = (scores["observed"] >= scores["p10"]) & (scores["observed"] <= scores["p90"])
    frame = scores.assign(error=error, inside=inside, width=scores["p90"] - scores["p10"])
    grouped = frame.groupby("horizon")
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "mae": grouped["error"].apply(lambda e: e.abs().mean()),
            "rmse": grouped["error"].apply(lambda e: np.sqrt((e**2).mean())),
            "bias": grouped["error"].mean(),
            "crps": grouped["crps"].mean(),
            "coverage_80": grouped["inside"].mean(),
            "width_80": grouped["width"].mean(),
        }
    )
