"""Water-balance roll-out: add daily changes to a starting level, day by day."""

from __future__ import annotations

import numpy as np


def roll_forward(start_pct: float, changes: np.ndarray) -> np.ndarray:
    """Storage path from a starting level and a sequence of daily changes.

    The level is kept between 0 and 100 at every step: above 100% the excess
    spills, and a reservoir cannot hold less than nothing. Returns the levels
    after 1, 2, ... len(changes) days.
    """
    path = np.empty(len(changes))
    level = float(start_pct)
    for i, change in enumerate(changes):
        level = min(100.0, max(0.0, level + change))
        path[i] = level
    return path


def roll_model(
    model, start_pct: np.ndarray, drivers: np.ndarray, state_fn, offsets: np.ndarray | None = None
) -> np.ndarray:
    """Roll a one-day-change model forward along many paths at once.

    model     -- anything with `predict(X)` returning the change in percentage points
    start_pct -- starting level of each path, shape (paths,)
    drivers   -- storage-independent features, shape (paths, days, driver columns);
                 slice [:, k, :] belongs to the day on which step k starts
    state_fn  -- turns an array of levels into the state feature columns,
                 shape (paths, state columns)
    offsets   -- optional extra daily change in percentage points, shape
                 (paths, days) or (days,): the water-balance term of a
                 consumption or transfer scenario

    The model must have been trained on columns ordered as state columns first,
    then driver columns. Returns the levels after each step, shape (paths, days).
    """
    level = np.asarray(start_pct, dtype=float).copy()
    paths = np.empty(drivers.shape[:2])
    for k in range(drivers.shape[1]):
        X = np.hstack([state_fn(level), drivers[:, k, :]])
        extra = 0.0 if offsets is None else np.asarray(offsets)[..., k]
        level = np.clip(level + model.predict(X) + extra, 0.0, 100.0)
        paths[:, k] = level
    return paths
