"""Daily consumption and monthly transfers extended past the İBB files.

After 18 Feb 2024 İSKİ publishes daily consumption only for the last 14 days,
so most days must be estimated. Each row says how its value was obtained:

| source     | flag                     | meaning                                              |
|------------|--------------------------|------------------------------------------------------|
| ibb_file   |                          | daily value from the İBB file                        |
| iski_web   |                          | daily value from an İSKİ response (10,000 m³ steps)  |
| derived    | month_mean                   | İSKİ's mean daily supply for that month           |
| derived    | year_total_seasonal_shape    | İSKİ's total for that year, spread over the missing days with the average seasonal shape of 2011–2023 |

Estimated days are level-correct by construction (they reproduce İSKİ's
monthly mean or annual total) but carry no day-to-day information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reservoir.clean import iski
from reservoir.clean.ibb import _split_by_days


def _seasonal_shape(history: pd.Series) -> pd.Series:
    """Average consumption by calendar month, relative to the annual mean (2011–2023)."""
    complete = history.loc["2011":"2023"]
    relative = complete / complete.groupby(complete.index.year).transform("mean")
    return relative.groupby(relative.index.month).mean()


def build_consumption(ibb_daily: pd.Series, observations: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Daily consumption (m³/day) from 2011 to `last_day` with source and flag."""
    days = pd.date_range(ibb_daily.index.min(), last_day, name="date")
    out = pd.DataFrame(index=days)
    out["consumption_m3"] = ibb_daily.reindex(days).astype("float64")
    out["source"] = np.where(out["consumption_m3"].notna(), "ibb_file", None)
    out["flag"] = ""

    def pick(variable: str) -> pd.Series:
        rows = observations[(observations["series"] == "total") & (observations["variable"] == variable)]
        return rows.set_index("date")["value"].sort_index() * 1e6

    daily = pick("consumption_million_m3").reindex(days)
    take = out["consumption_m3"].isna() & daily.notna()
    out.loc[take, "consumption_m3"] = daily[take]
    out.loc[take, "source"] = "iski_web"

    # Months for which İSKİ gives the mean daily supply. A month's mean keeps
    # moving until the month is over, so a value is used only if İSKİ served
    # it after that month had ended.
    rows = observations[
        (observations["series"] == "total") & (observations["variable"] == "consumption_month_mean_million_m3")
    ]
    month_end = rows["date"] + pd.offsets.MonthEnd(0)
    rows = rows[rows["retrieved"] > month_end + pd.Timedelta(days=1)]
    month_mean = rows.set_index("date")["value"].sort_index() * 1e6
    month_of_day = days.to_period("M").to_timestamp()
    estimate = pd.Series(month_mean.reindex(month_of_day).to_numpy(), index=days)
    take = out["consumption_m3"].isna() & estimate.notna()
    out.loc[take, "consumption_m3"] = estimate[take]
    out.loc[take, "source"] = "derived"
    out.loc[take, "flag"] = "month_mean"

    # Remaining days: spread İSKİ's annual total with the usual seasonal shape,
    # scaled so the year adds up to the published total.
    shape = _seasonal_shape(ibb_daily)
    year_total = pick("consumption_year_total_million_m3")
    for year_start, total in year_total.items():
        in_year = out.index.year == year_start.year
        missing = in_year & out["consumption_m3"].isna().to_numpy()
        # Like the monthly mean, an annual total is final only after the year ends.
        if not missing.any() or year_start.year >= last_day.year:
            continue
        if in_year.sum() < 365:
            continue
        known_sum = out.loc[in_year, "consumption_m3"].sum()
        weights = shape.reindex(out.index[missing].month).to_numpy()
        scale = (total - known_sum) / weights.sum()
        out.loc[missing, "consumption_m3"] = weights * scale
        out.loc[missing, "source"] = "derived"
        out.loc[missing, "flag"] = "year_total_seasonal_shape"

    out.loc[out["consumption_m3"].isna(), "flag"] = "missing"
    return out


def extend_transfers(transfers: pd.DataFrame, observations: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Monthly transfers with the years after the İBB files added from İSKİ's annual totals.

    Complete years are spread evenly over their days and marked `derived`,
    as for 2014–2020. The current, unfinished year is not added.
    """
    rows = observations[observations["variable"] == "transfer_year_total_million_m3"]
    annual = rows.pivot_table(index="date", columns="series", values="value") * 1e6
    last_known_year = transfers.index.max().year
    parts = [transfers]
    for year_start, row in annual.sort_index().iterrows():
        year = year_start.year
        if year <= last_known_year or year >= last_day.year or row.isna().any():
            continue
        months = pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")
        part = pd.DataFrame(
            {
                "melen_m3": _split_by_days(float(row["melen"]), months),
                "yesilcay_m3": _split_by_days(float(row["yesilcay"]), months),
            }
        )
        part["transfer_m3"] = part["melen_m3"] + part["yesilcay_m3"]
        part["source"] = "derived"
        part["flag"] = "iski_annual_total_split_by_days"
        parts.append(part)
    out = pd.concat(parts).sort_index()
    out.index.name = "month"
    return out


def load_iski_observations() -> pd.DataFrame:
    """Reconciled İSKİ observations (latest capture wins)."""
    observations, _ = iski.load_observations()
    latest, _ = iski.reconcile(observations)
    return latest
