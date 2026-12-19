"""LightGBM (and Extra Trees) model of the daily storage change.

Run `uv run python -m reservoir.models.lgbm` to train on 2000-2021, stop early
on 2022-2023 and score 90-day roll-outs on 2022-2023 with observed weather.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .. import config, evaluate, features
from ..rollout import roll_model
from .baselines import load_table

HORIZON = config.HORIZON_DAYS

# Squared error on purpose: the roll-out adds up 90 daily predictions, so each
# one has to be right on average. An absolute-error objective would aim at the
# median day, which is a dry day, and the sum would miss the rare big inflows.
PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=3000,
    random_state=config.SEED,
    verbose=-1,
)
EARLY_STOPPING_ROUNDS = 200

DEMAND_COLUMNS = ("consumption_mm3", "consumption_7d_mm3", "consumption_x_tmean")
TRANSFER_COLUMNS = ("transfer_mm3_day", "melen_share")


def feature_sets(table: pd.DataFrame) -> dict[str, list[str]]:
    """Feature lists to compare. State columns always come first (see roll_model)."""
    everything = features.feature_columns(table)
    assert tuple(everything[: len(features.STATE_COLUMNS)]) == features.STATE_COLUMNS
    drop = lambda *groups: [c for c in everything if not any(c in g for g in groups)]
    return {
        "all features": everything,
        "without transfers": drop(TRANSFER_COLUMNS),
        "without demand and transfers": drop(DEMAND_COLUMNS, TRANSFER_COLUMNS),
    }


def split(table: pd.DataFrame, columns: list[str], train_end=config.TRAIN_END, valid_end=config.VALID_END):
    """Training and validation rows with an observed target and known weather."""
    usable = table[table[features.TARGET_OK] & table["rain_90d_european"].notna()]
    train_end = pd.Timestamp(train_end)
    train = usable[:train_end]
    valid = usable[train_end + pd.Timedelta(days=1) : pd.Timestamp(valid_end)]
    return (train[columns], train[features.TARGET]), (valid[columns], valid[features.TARGET])


def train_lgbm(
    table: pd.DataFrame,
    columns: list[str],
    params: dict | None = None,
    train_end=config.TRAIN_END,
    n_estimators: int | None = None,
) -> lgb.LGBMRegressor:
    """Train on the days up to `train_end`.

    By default the number of trees is chosen by early stopping on 2022-2023.
    With `n_estimators` given, exactly that many trees are built and no later
    data are looked at (used for the roll-outs inside the training years).
    """
    (X, y), (Xv, yv) = split(table, columns, train_end)
    params = dict(params or PARAMS)
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
        return lgb.LGBMRegressor(**params).fit(X.to_numpy(), y)
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X.to_numpy(), y, eval_X=Xv.to_numpy(), eval_y=yv,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def train_extra_trees(table: pd.DataFrame, columns: list[str]) -> ExtraTreesRegressor:
    """Extra Trees cannot take missing values, so use it only on complete columns."""
    (X, y), _ = split(table, columns)
    model = ExtraTreesRegressor(
        n_estimators=400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=config.SEED
    )
    return model.fit(X.to_numpy(), y)


def state_array(level: np.ndarray) -> np.ndarray:
    return np.column_stack(list(features.state_features(level).values()))


def observed_driver_paths(table: pd.DataFrame, columns: list[str], starts: pd.DatetimeIndex) -> np.ndarray:
    """Driver features of the 90 days from each origin, taken from the record."""
    driver_columns = columns[len(features.STATE_COLUMNS) :]
    values = table[driver_columns].to_numpy(dtype=float)
    first = table.index.get_indexer(starts)
    return np.stack([values[i : i + HORIZON] for i in first])


def observed_weather_paths(model, table, columns, observed, starts, offsets=None) -> np.ndarray:
    """Roll-outs from each origin with the recorded weather, shape (origins, 90)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return roll_model(
            model, observed[starts].to_numpy(), observed_driver_paths(table, columns, starts),
            state_array, offsets,
        )


def score_with_observed_weather(model, table, columns, observed, name, offsets=None) -> pd.DataFrame:
    """Roll-out error on 2022-2023 when the future weather is the observed one."""
    first = pd.Timestamp(config.TRAIN_END) + pd.Timedelta(days=1)
    starts = evaluate.origins(first, str(config.VALID_END), observed)
    paths = observed_weather_paths(model, table, columns, observed, starts, offsets)
    lookup = dict(zip(starts, paths))
    errors = evaluate.path_errors(lookup.__getitem__, starts, observed, last_target=str(config.VALID_END))
    summary = evaluate.summarise(errors)
    summary.insert(0, "model", name)
    return summary.reset_index()


def main() -> None:
    table, observed = load_table()
    rows = []
    for label, columns in feature_sets(table).items():
        model = train_lgbm(table, columns)
        (_, _), (Xv, yv) = split(table, columns)
        one_day = np.abs(model.predict(Xv.to_numpy()) - yv).mean()
        print(f"LightGBM, {label}: {len(columns)} features, {model.best_iteration_} trees, "
              f"one-day MAE on validation {one_day:.3f} points")
        rows.append(score_with_observed_weather(model, table, columns, observed, f"LightGBM, {label}"))
    columns = feature_sets(table)["without demand and transfers"]
    trees = train_extra_trees(table, columns)
    rows.append(score_with_observed_weather(trees, table, columns, observed, "Extra Trees, without demand and transfers"))
    scores = pd.concat(rows, ignore_index=True)
    print(scores.round(2).to_string(index=False))
    scores.round(3).to_csv(config.TABLES / "trees_validation_observed_weather.csv", index=False)


if __name__ == "__main__":
    main()
