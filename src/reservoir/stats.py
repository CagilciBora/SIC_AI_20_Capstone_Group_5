"""Descriptive statistics that reproduce the findings of assignment 1.

These are the numbers listed in docs/project_brief.md section 3. The same functions feed
the verification report after each data step and the EDA tables later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reservoir import config


def storage_summary(total: pd.Series) -> dict:
    """Mean, spread and extremes of the capacity-weighted total (percent)."""
    span = pd.date_range(total.index.min(), total.index.max())
    return {
        "first_day": total.index.min().date().isoformat(),
        "last_day": total.index.max().date().isoformat(),
        "days": len(total),
        "missing_days": len(span.difference(total.index)),
        "mean": float(total.mean()),
        "sd": float(total.std()),
        "min": float(total.min()),
        "min_date": total.idxmin().date().isoformat(),
        "max": float(total.max()),
        "max_date": total.idxmax().date().isoformat(),
    }


def persistence(total: pd.Series, horizons: tuple[int, ...] = config.WARNING_HORIZONS) -> pd.DataFrame:
    """Correlation and mean absolute change between today and `h` days later."""
    rows = []
    for h in horizons:
        future = total.shift(-h)
        rows.append(
            {
                "horizon_days": h,
                "correlation": float(total.corr(future)),
                "mean_abs_change": float((future - total).abs().mean()),
            }
        )
    return pd.DataFrame(rows).set_index("horizon_days")


def below_threshold_spells(total: pd.Series, threshold: float = config.THRESHOLD_PCT) -> pd.DataFrame:
    """Every unbroken run of days with the total below `threshold`."""
    below = total < threshold
    run_id = (below != below.shift()).cumsum()
    rows = []
    for _, run in total[below].groupby(run_id[below]):
        rows.append(
            {
                "start": run.index[0].date().isoformat(),
                "end": run.index[-1].date().isoformat(),
                "days": len(run),
                "min_pct": float(run.min()),
                "min_date": run.idxmin().date().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def seasonal_cycle(total: pd.Series) -> pd.Series:
    """Mean total by day of year (1–365).

    Day 366 is left out: it exists only in leap years, so its mean comes from
    a handful of years and is not comparable with the other days.
    """
    cycle = total.groupby(total.index.day_of_year).mean()
    return cycle.loc[1:365]


def day_of_year_label(day: int) -> str:
    """Calendar date of a day-of-year number in a non-leap year, e.g. '13 Apr'."""
    return (pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=day - 1)).strftime("%d %b")


# --- Climate -----------------------------------------------------------------


def two_point_mean(weather: pd.DataFrame, variable: str) -> pd.Series:
    """Mean of the European and Anatolian grid points for one variable."""
    return (weather[f"{variable}_{config.EUROPEAN}"] + weather[f"{variable}_{config.ANATOLIAN}"]) / 2


def monthly_climate(weather: pd.DataFrame, first_year: int = 2000, last_year: int = 2025) -> pd.DataFrame:
    """Average monthly precipitation and ET0 (mm) over complete calendar years."""
    both = pd.DataFrame(
        {"precip_mm": two_point_mean(weather, "precip_mm"), "et0_mm": two_point_mean(weather, "et0_mm")}
    ).loc[str(first_year) : str(last_year)]
    monthly_sums = both.groupby([both.index.year, both.index.month]).sum()
    out = monthly_sums.groupby(level=1).mean()
    out.index.name = "month"
    return out


def water_year_anomaly(weather: pd.DataFrame, first: int = 2001, last: int = 2026) -> pd.Series:
    """Water-year (October–September) rainfall as percent departure from the mean.

    A water year is labelled by the calendar year in which it ends.
    """
    precip = two_point_mean(weather, "precip_mm")
    water_year = precip.index.year + (precip.index.month >= 10)
    totals = precip.groupby(water_year).sum().loc[first:last]
    return (totals / totals.mean() - 1) * 100


def gauge_mean(rain: pd.DataFrame, side: str) -> pd.Series:
    """Mean of the dam rain gauges on one side of the city (mm/day)."""
    return rain[[f"rain_{d}_mm" for d in config.dams_on(side)]].mean(axis=1)


def era5_vs_gauges(weather: pd.DataFrame, rain: pd.DataFrame, first_year: int = 2011, last_year: int = 2023) -> pd.DataFrame:
    """Agreement of grid-point rainfall with the dam gauges, per side.

    Correlations use the whole overlap; the bias uses complete calendar years.
    """
    rows = []
    for side in (config.EUROPEAN, config.ANATOLIAN):
        pair = pd.DataFrame({"era5": weather[f"precip_mm_{side}"], "gauge": gauge_mean(rain, side)}).dropna()
        monthly = pair.resample("MS").sum()
        yearly = pair.loc[str(first_year) : str(last_year)].resample("YS").sum().mean()
        rows.append(
            {
                "side": side,
                "daily_r": float(pair["era5"].corr(pair["gauge"])),
                "monthly_r": float(monthly["era5"].corr(monthly["gauge"])),
                "era5_mm_per_year": float(yearly["era5"]),
                "gauge_mm_per_year": float(yearly["gauge"]),
                "bias_pct": float((yearly["era5"] / yearly["gauge"] - 1) * 100),
            }
        )
    return pd.DataFrame(rows).set_index("side")


def rain_storage_link(total: pd.Series, weather: pd.DataFrame, ahead: int = 30) -> pd.DataFrame:
    """Correlation of accumulated rain with the storage change over the next `ahead` days."""
    precip = two_point_mean(weather, "precip_mm").reindex(total.index)
    change = total.shift(-ahead) - total
    refill = pd.Series(total.index.month.isin([10, 11, 12, 1, 2, 3]), index=total.index)
    rows = []
    for season, in_season in (("Oct-Mar", refill), ("Apr-Sep", ~refill)):
        for window in (30, 90):
            rain_sum = precip.rolling(window).sum()
            for state, in_state in (("all", total > -1), ("below 50%", total < 50), ("above 50%", total >= 50)):
                mask = in_season & in_state
                rows.append(
                    {
                        "season": season,
                        "rain_window_days": window,
                        "storage": state,
                        "correlation": float(rain_sum[mask].corr(change[mask])),
                    }
                )
    return pd.DataFrame(rows).set_index(["season", "rain_window_days", "storage"])


# --- Demand and transfers ------------------------------------------------------


def consumption_summary(consumption: pd.Series, weather: pd.DataFrame) -> dict:
    """Mean, linear growth and temperature link of daily consumption."""
    years_elapsed = (consumption.index - consumption.index[0]).days / 365.25
    slope = np.polyfit(years_elapsed, consumption.to_numpy(dtype="float64"), 1)[0]
    temperature = two_point_mean(weather, "tmean_c").reindex(consumption.index)
    year = consumption.index.year
    within_year = consumption - consumption.groupby(year).transform("mean")
    temp_within_year = temperature - temperature.groupby(year).transform("mean")
    return {
        "first_day": consumption.index.min().date().isoformat(),
        "last_day": consumption.index.max().date().isoformat(),
        "days": len(consumption),
        "mean_m3_per_day": float(consumption.mean()),
        "growth_m3_per_day_per_year": float(slope),
        "temperature_r": float(consumption.corr(temperature)),
        "temperature_r_within_year": float(within_year.corr(temp_within_year)),
        "repeated_values": int(consumption.duplicated().sum()),
    }


def annual_transfers(transfers: pd.DataFrame, consumption: pd.Series) -> pd.DataFrame:
    """Annual transfer volume, Melen share and transfers as percent of consumption."""
    yearly = transfers.groupby(transfers.index.year)[["melen_m3", "transfer_m3"]].sum()
    complete = consumption.groupby(consumption.index.year).agg(["sum", "count"])
    complete = complete[complete["count"] >= 365]["sum"]
    out = pd.DataFrame(
        {
            "transfer_million_m3": yearly["transfer_m3"] / 1e6,
            "melen_share_pct": yearly["melen_m3"] / yearly["transfer_m3"] * 100,
            "pct_of_consumption": yearly["transfer_m3"] / complete * 100,
        }
    ).dropna()
    out.index.name = "year"
    return out


def product_vs_gauges(products: dict[str, pd.DataFrame], rain: pd.DataFrame) -> pd.DataFrame:
    """Rainfall of each weather product against the dam gauges, before and after 2017.

    2017 is the year in which Open-Meteo's default series changes from ERA5
    to the ECMWF IFS analysis.
    """
    rows = []
    for side in (config.EUROPEAN, config.ANATOLIAN):
        gauge = gauge_mean(rain, side)
        for name, table in products.items():
            for first, last in (("2011", "2016"), ("2017", "2023")):
                pair = pd.DataFrame({"model": table[f"precip_mm_{side}"], "gauge": gauge}).dropna().loc[first:last]
                monthly = pair.resample("MS").sum()
                yearly = pair.resample("YS").sum().mean()
                rows.append(
                    {
                        "side": side,
                        "product": name,
                        "years": f"{first}-{last}",
                        "daily_r": float(pair["model"].corr(pair["gauge"])),
                        "monthly_r": float(monthly["model"].corr(monthly["gauge"])),
                        "product_mm_per_year": float(yearly["model"]),
                        "gauge_mm_per_year": float(yearly["gauge"]),
                        "bias_pct": float((yearly["model"] / yearly["gauge"] - 1) * 100),
                    }
                )
    return pd.DataFrame(rows).set_index(["side", "product", "years"])


def annual_precipitation(weather: pd.DataFrame, first_year: int = 2000, last_year: int = 2025) -> pd.Series:
    """Calendar-year precipitation (mm), mean of the two points."""
    precip = two_point_mean(weather, "precip_mm").loc[str(first_year) : str(last_year)]
    yearly = precip.resample("YS").sum()
    yearly.index = yearly.index.year
    return yearly
