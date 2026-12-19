"""Hyperparameter search for LightGBM with time-series cross-validation.

    uv run python -m reservoir.models.tuning

Only the training years (2000-2021) are used. They are cut into five
expanding-window folds: each fold trains on everything before a block of days
and is scored on that block, with a 90-day gap in between so that the 90-day
rain sums of the scored days do not overlap the training days.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .. import config
from . import lgbm
from .baselines import load_table

N_SPLITS = 5
GAP_DAYS = 90
N_CANDIDATES = 24
CV_TREES = 400  # fixed, so candidates differ only in the searched settings

SEARCH_SPACE = {
    "num_leaves": (7, 15, 31, 63),
    "min_child_samples": (20, 40, 80, 160),
    "learning_rate": (0.02, 0.03, 0.05),
    "subsample": (0.6, 0.8, 1.0),
    "colsample_bytree": (0.5, 0.8, 1.0),
    "reg_lambda": (0.0, 1.0, 10.0),
}


def cv_rmse(X: np.ndarray, y: np.ndarray, params: dict) -> list[float]:
    """Root mean squared one-day error on each fold, in percentage points."""
    scores = []
    for train, test in TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP_DAYS).split(X):
        model = lgb.LGBMRegressor(**{**params, "n_estimators": CV_TREES}).fit(X[train], y[train])
        scores.append(float(np.sqrt(np.mean((model.predict(X[test]) - y[test]) ** 2))))
    return scores


def search() -> pd.DataFrame:
    table, _ = load_table()
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    (X, y), _ = lgbm.split(table, columns)
    X, y = X.to_numpy(), y.to_numpy()
    rng = np.random.default_rng(config.SEED)
    candidates = [{"name": "default", **{k: lgbm.PARAMS[k] for k in SEARCH_SPACE}}]
    for i in range(N_CANDIDATES):
        candidates.append({"name": f"random {i + 1}", **{k: rng.choice(v).item() for k, v in SEARCH_SPACE.items()}})
    rows = []
    for candidate in candidates:
        name = candidate.pop("name")
        folds = cv_rmse(X, y, {**lgbm.PARAMS, **candidate})
        rows.append({"candidate": name, **candidate, "cv_rmse_mean": np.mean(folds),
                     "cv_rmse_std": np.std(folds), **{f"fold_{i + 1}": f for i, f in enumerate(folds)}})
    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)


def main() -> None:
    result = search()
    pd.set_option("display.width", 220)
    print(result.round(4).to_string(index=False))
    result.round(4).to_csv(config.TABLES / "lgbm_tuning_cv.csv", index=False)


if __name__ == "__main__":
    main()
