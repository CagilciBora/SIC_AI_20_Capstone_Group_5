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
