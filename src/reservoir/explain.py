"""SHAP explanations of the LightGBM daily-change model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config
from .models import lgbm
from .models.baselines import load_table


def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """Contribution of every feature to every prediction, in percentage points per day."""
    values = shap.TreeExplainer(model).shap_values(X.to_numpy())
    return pd.DataFrame(values, index=X.index, columns=X.columns)


def validation_explanation() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """SHAP values and features on the validation days, and split gain per feature."""
    table, _ = load_table()
    columns = lgbm.feature_sets(table)["without demand and transfers"]
    model = lgbm.train_lgbm(table, columns)
    _, (Xv, _) = lgbm.split(table, columns)
    gain = pd.Series(model.booster_.feature_importance("gain"), index=columns)
    return shap_values(model, Xv), Xv, gain / gain.sum()


def importance_table(values: pd.DataFrame, gain: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({"mean_abs_shap": values.abs().mean(), "gain_share": gain})
    return out.sort_values("mean_abs_shap", ascending=False)


def main() -> None:
    values, _, gain = validation_explanation()
    table = importance_table(values, gain)
    print(table.head(15).round(4).to_string())
    table.round(5).to_csv(config.TABLES / "feature_importance.csv")


if __name__ == "__main__":
    main()
