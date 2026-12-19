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
