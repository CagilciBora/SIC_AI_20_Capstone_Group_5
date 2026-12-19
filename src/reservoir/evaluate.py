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


# --- threshold warning: "total storage below 30% within H days" ---------------------


def warning_table(
    paths: dict[pd.Timestamp, np.ndarray],
    record: pd.Series,
    horizons: tuple[int, ...] = config.WARNING_HORIZONS,
    threshold: float = config.THRESHOLD_PCT,
    min_known_share: float = 0.8,
) -> pd.DataFrame:
    """Forecast probability and what happened, one row per origin and horizon.

    probability -- share of paths that go below the threshold on any of the next H days
    event       -- 1 if the record went below it on any of those days, 0 if not;
                   missing when the window runs past the end of the record, or when
                   no day was below and fewer than 80% of the days are known
    `record` may include short interpolated gaps: a straight line between two
    readings cannot dip below both of them.
    """
    rows = []
    last = record.index[-1]
    for origin, members in paths.items():
        for h in horizons:
            probability = float((members[:, :h].min(axis=1) < threshold).mean())
            window = record.loc[origin + pd.Timedelta(days=1) : origin + pd.Timedelta(days=h)]
            if (window < threshold).any():
                event = 1.0
            elif origin + pd.Timedelta(days=h) > last or window.notna().sum() < min_known_share * h:
                event = np.nan
            else:
                event = 0.0
            rows.append((origin, h, record.get(origin, np.nan), probability, event))
    return pd.DataFrame(rows, columns=["origin", "horizon", "origin_pct", "probability", "event"])


def warning_scores(table: pd.DataFrame, alarm_at: float) -> pd.DataFrame:
    """Per horizon: Brier score, ROC AUC and the confusion matrix of "probability >= alarm_at"."""
    from sklearn.metrics import roc_auc_score

    rows = []
    for h, part in table.dropna(subset=["event"]).groupby("horizon"):
        event = part["event"].to_numpy().astype(bool)
        alarm = part["probability"].to_numpy() >= alarm_at
        hits, misses = int((alarm & event).sum()), int((~alarm & event).sum())
        false_alarms, quiet = int((alarm & ~event).sum()), int((~alarm & ~event).sum())
        rows.append(
            {
                "horizon": h,
                "n": len(part),
                "events": int(event.sum()),
                "brier": float(((part["probability"] - part["event"]) ** 2).mean()),
                "brier_always_base_rate": float(event.mean() * (1 - event.mean())),
                "auc": roc_auc_score(event, part["probability"]) if 0 < event.sum() < len(event) else np.nan,
                "hits": hits,
                "misses": misses,
                "false_alarms": false_alarms,
                "correct_quiet": quiet,
                "precision": hits / (hits + false_alarms) if hits + false_alarms else np.nan,
                "recall": hits / (hits + misses) if hits + misses else np.nan,
            }
        )
    return pd.DataFrame(rows)


def reliability(table: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Forecast probability against how often the event happened, in equal-width bins."""
    part = table.dropna(subset=["event"]).copy()
    part["bin"] = np.minimum((part["probability"] * bins).astype(int), bins - 1)
    grouped = part.groupby(["horizon", "bin"])
    return pd.DataFrame(
        {"n": grouped.size(), "mean_probability": grouped["probability"].mean(), "event_rate": grouped["event"].mean()}
    ).reset_index()


def crossings(record: pd.Series, threshold: float = config.THRESHOLD_PCT, clear_days: int = 30) -> list[pd.Timestamp]:
    """First days below the threshold after at least `clear_days` known days at or above it."""
    known = record.dropna()
    out = []
    for i in range(clear_days, len(known)):
        if known.iloc[i] < threshold and (known.iloc[i - clear_days : i] >= threshold).all():
            out.append(known.index[i])
    return out


def lead_times(table: pd.DataFrame, record: pd.Series, alarm_at: float) -> pd.DataFrame:
    """How many days before each crossing the alarm came on and stayed on.

    For each crossing day and horizon H, walk back from the day before the
    crossing, at most H days: the lead time is the number of days back to the
    earliest forecast with probability >= alarm_at, with every forecast in
    between also at or above it. Days without a forecast are passed over.
    `first_alarm_days` ignores interruptions: the earliest alarm in the H days.
    """
    rows = []
    for crossing in crossings(record):
        for h, part in table.groupby("horizon"):
            probability = part.set_index("origin")["probability"]
            window = probability.loc[crossing - pd.Timedelta(days=h) : crossing - pd.Timedelta(days=1)]
            if window.empty:
                continue
            alarm = (window >= alarm_at).to_numpy()[::-1]  # newest first
            days_back = (crossing - window.index[::-1]).days.to_numpy()
            off = np.flatnonzero(~alarm)
            sustained = days_back[: off[0]] if len(off) else days_back
            rows.append(
                {
                    "crossing": crossing.date(),
                    "horizon": h,
                    "forecasts_in_window": len(window),
                    "lead_days": int(sustained.max()) if len(sustained) else 0,
                    "first_alarm_days": int(days_back[alarm].max()) if alarm.any() else 0,
                }
            )
    return pd.DataFrame(rows)
