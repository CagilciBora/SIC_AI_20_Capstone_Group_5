"""Figures for the report, written to reports/figures/.

    uv run python -m reservoir.plots

Needs the processed tables (`reservoir.clean.build`), the hindcast outputs
(`reservoir.hindcast`) and the latest forecast (`reservoir.forecast`).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, features, stats

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BAND_ALPHA = 0.18
THRESHOLD = config.THRESHOLD_PCT
MODEL, RIVAL = "LightGBM roll-out", "Historical-change ensemble"
SOURCE_LABEL = {"iski_web": "İSKİ website", "news": "News articles", "third_party": "Third-party site",
                "news_compiled": "Single news reading (lower trust)",
                "interpolated": "Interpolated (gap of 7 days or less)", "missing": "Missing"}

plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED / f"{name}.parquet")


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES / f"{name}.csv")


def _save(fig, name: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png")
    plt.close(fig)


def _threshold_line(ax, label: bool = True) -> None:
    ax.axhline(THRESHOLD, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    if label:
        ax.annotate(f"Warning threshold {THRESHOLD:.0f}%", xy=(0, THRESHOLD), xycoords=("axes fraction", "data"),
                    xytext=(4, -12), textcoords="offset points", ha="left", color=MUTED, fontsize=9)


# --- data and cleaning -------------------------------------------------------------


def storage_series() -> None:
    storage = _read("storage_daily")
    observed = storage["total_pct"].where(storage["source"].isin(features.OBSERVED_SOURCES))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(observed.index, observed, color=BLUE, linewidth=1.2)
    ax.axvline(pd.Timestamp("2024-02-19"), color=GRID, linewidth=1)
    ax.annotate("End of the İBB file,\n19 Feb 2024", xy=(pd.Timestamp("2024-02-19"), 12), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="top", color=MUTED, fontsize=9)
    low = observed.idxmin()
    ax.annotate(f"Lowest: {observed[low]:.1f}% on {low:%-d %b %Y}", xy=(low, observed[low]), xytext=(10, -2),
                textcoords="offset points", color=INK, fontsize=9, va="center")
    _threshold_line(ax)
    ax.set(ylim=(0, 100), ylabel="Total storage, % of capacity",
           title="Total storage of Istanbul's ten reservoirs, October 2000 to December 2026")
    _save(fig, "01_storage_series")


def coverage_after_ibb() -> None:
    storage = _read("storage_daily")["2024-02-20":]
    kind = storage["source"].where(storage["flag"] != "missing", "missing")
    order = ["iski_web", "news", "third_party", "news_compiled", "interpolated", "missing"]
    # Every row is named on the axis, so colour only separates the rows visually.
    colors = {"iski_web": BLUE, "news": ORANGE, "third_party": AQUA, "news_compiled": "#8a63d2",
              "interpolated": "#b9b9b9", "missing": INK}
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for row, name in enumerate(order):
        days = kind.index[kind == name]
        ax.scatter(days, np.full(len(days), row), marker="|", s=160, linewidths=1, color=colors[name])
    ax.set_yticks(range(len(order)), [f"{SOURCE_LABEL[n]}  ({(kind == n).sum()} days)" for n in order])
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(ylim=(len(order) - 0.5, -0.5), title="Where each daily value after the İBB file comes from")
    _save(fig, "02_coverage_after_ibb")


def weather_product_correction() -> None:
    annual = _table("weather_product_annual_precipitation").set_index("date")
    annual = annual[annual.index <= 2025]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(annual.index, annual["assignment_1_files_mm"], color=ORANGE, marker="o", markersize=4,
            label="Files used in assignment 1 (ERA5 to 2016, ECMWF IFS from 2017)")
    ax.plot(annual.index, annual["pure_era5_mm"], color=BLUE, marker="o", markersize=4, label="ERA5 throughout")
    ax.axvline(2016.5, color=GRID, linewidth=1)
    ax.annotate("Product switch,\n1 Jan 2017", xy=(2016.5, 330), xytext=(5, 0), textcoords="offset points",
                va="top", color=MUTED, fontsize=9)
    ax.legend(loc="lower left")
    ax.set(ylabel="Precipitation, mm per year", ylim=(0, None),
           title="Annual precipitation, mean of the two grid points: the upward trend was a product switch")
    _save(fig, "03_weather_product_correction")


# --- exploratory analysis -----------------------------------------------------------


def seasonal_cycle() -> None:
    level = _read("storage_daily")["total_pct"][:"2024-02-19"]
    by_day = level.groupby(np.minimum(level.index.day_of_year, 365))
    days = pd.date_range("2001-01-01", periods=365)  # a non-leap year, for month labels only
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(days, by_day.quantile(0.1), by_day.quantile(0.9), color=BLUE, alpha=BAND_ALPHA, linewidth=0,
                    label="Range of 8 in 10 years")
    mean = by_day.mean()
    ax.plot(days, mean, color=BLUE, label="Mean")
    for day, word, offset in [(mean.idxmax(), "Peak", (0, 8)), (mean.idxmin(), "Low", (0, -14))]:
        ax.annotate(f"{word}: {mean[day]:.1f}% on {days[day - 1]:%-d %b}", xy=(days[day - 1], mean[day]),
                    xytext=offset, textcoords="offset points", ha="center", fontsize=9)
    _threshold_line(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="lower left")
    ax.set(ylim=(0, 100), xlim=(days[0], days[-1]), ylabel="Total storage, %",
           title="Seasonal cycle of total storage, 2000 to 2024")
    _save(fig, "04_seasonal_cycle")


def daily_change_distribution() -> None:
    table = _feature_table()
    change = table.loc[table[features.TARGET_OK], features.TARGET][:"2024-02-19"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.hist(change.clip(-2, 6), bins=np.arange(-2, 6.01, 0.1), color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    falling, big = (change < 0).mean(), (change > 1).mean()
    ax.annotate(f"{falling:.0%} of days: storage falls\n(median {change.median():.2f} points)", xy=(-1.9, 400), fontsize=9, va="top")
    ax.annotate(f"{big:.1%} of days rise by more than 1 point;\nthey bring {change[change > 1].sum() / change[change > 0].sum():.0%} of all refill",
                xy=(2.2, 30), fontsize=9)
    ax.set(xlabel="Change in total storage from one day to the next, percentage points (largest rises shown at 6)",
           ylabel="Days (log scale)", title="Daily change of total storage: a slow steady fall and rare large jumps")
    _save(fig, "05_daily_change_distribution")


def autocorrelation() -> None:
    table = _feature_table()[:"2024-02-19"]
    level, change = table["storage_pct"], table[features.TARGET]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    lags = np.arange(1, 366)
    left.plot(lags, [level.autocorr(k) for k in lags], color=BLUE)
    for k in config.WARNING_HORIZONS:
        r = level.autocorr(k)
        left.plot(k, r, "o", color=BLUE, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        left.annotate(f"{r:.2f} at {k} days", xy=(k, r), xytext=(8, 2), textcoords="offset points", fontsize=9)
    left.axhline(0, color=MUTED, linewidth=1)
    left.set(xlabel="Days apart", ylabel="Correlation", title="Storage level")
    short = np.arange(1, 31)
    right.bar(short, [change.autocorr(k) for k in short], color=BLUE, width=0.6)
    right.set(xlabel="Days apart", title="Daily change", ylim=left.get_ylim())
    fig.suptitle("Autocorrelation: the level has a long memory, the daily change a short one", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, y=1.04)
    _save(fig, "06_autocorrelation")


def rain_and_change() -> None:
    table = _feature_table()[:"2024-02-19"]
    change = table[features.TARGET].where(table[features.TARGET_OK])
    weather = _read("weather_daily")
    rain = (weather["precip_mm_european"] + weather["precip_mm_anatolian"]) / 2
    shifts = np.arange(-3, 4)  # rain on day t + shift against the change from day t to t + 1
    correlation = [change.corr(rain.shift(-s)) for s in shifts]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    left.bar(shifts, correlation, color=BLUE, width=0.4)
    left.set_xticks(shifts, ["t−3", "t−2", "t−1", "t", "t+1", "t+2", "t+3"])
    left.set(xlabel="Day of the rain", ylabel="Correlation with the change from day t to t+1",
             title="Which day's rain moves the level")
    rain30, change30 = rain.rolling(30).sum(), table["storage_pct"].diff(30)
    sample = pd.DataFrame({"rain": rain30, "change": change30}).dropna().iloc[::10]
    right.scatter(sample["rain"], sample["change"], s=10, color=BLUE, alpha=0.35, linewidths=0)
    right.axhline(0, color=MUTED, linewidth=1)
    right.annotate(f"r = {rain30.corr(change30):.2f}", xy=(0.04, 0.9), xycoords="axes fraction", fontsize=10)
    right.set(xlabel="Rain in 30 days, mm (ERA5, two-point mean)", ylabel="Change of storage in the same 30 days, points",
              title="Rain and storage change over 30 days")
    _save(fig, "07_rain_and_storage_change")


def consumption() -> None:
    daily = _read("consumption_daily")
    measured = daily.loc[daily["source"] == "ibb_file", "consumption_m3"] / 1e6
    monthly = measured.resample("MS").mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    left.plot(monthly.index, monthly, color=BLUE, linewidth=1.5)
    yearly = measured[:"2023"].groupby(measured[:"2023"].index.year).mean()
    left.plot(pd.to_datetime(yearly.index.astype(str)) + pd.Timedelta(days=182), yearly, color=INK, linewidth=1.5,
              marker="o", markersize=4, label="Yearly mean")
    left.legend(loc="upper left")
    left.set(ylabel="Million m³ per day", title="Monthly mean, 2011 to Feb 2024")
    shape = measured[:"2023"].groupby(measured[:"2023"].index.month).mean()
    right.bar(shape.index, shape, color=BLUE, width=0.6)
    right.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    right.set(ylim=(2.0, None), title="Mean by month (axis starts at 2.0)")
    fig.suptitle("City water consumption: steady growth and a summer peak", x=0.01, ha="left", fontweight="bold",
                 fontsize=11, y=1.04)
    _save(fig, "08_consumption")


# --- features and model -------------------------------------------------------------


def feature_importance() -> None:
    table = pd.read_csv(config.TABLES / "feature_importance.csv", index_col=0).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(table.index, table["mean_abs_shap"], color=BLUE, height=0.55)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean absolute SHAP value on the validation days, percentage points per day",
           title="The 15 features that move the model's predictions most")
    _save(fig, "09_feature_importance_shap")


def shap_beeswarm() -> None:
    import shap

    from . import explain

    values, X, _ = explain.validation_explanation()
    shap.summary_plot(values.to_numpy(), X, max_display=12, show=False, plot_size=(8, 5))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP value: push on the predicted daily change, percentage points")
    fig.axes[0].set_title("How feature values push the prediction (validation days)", loc="left", fontweight="bold", fontsize=11)
    _save(fig, "10_shap_summary")


def error_by_horizon() -> None:
    scores = _table("hindcast_scores")
    scores = scores[scores["period"].str.startswith("test")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True, sharey=True)
    for ax, h in zip(axes, config.WARNING_HORIZONS):
        part = scores[scores["horizon"] == h].sort_values("mae", ascending=False)
        colors = [BLUE if m == MODEL else "#b9b9b9" for m in part["model"]]
        ax.barh(part["model"], part["mae"], color=colors, height=0.5)
        for name, value in zip(part["model"], part["mae"]):
            ax.annotate(f"{value:.1f}", xy=(value, name), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.tick_params(axis="y", colors=INK, length=0)
        ax.grid(axis="y", visible=False)
        ax.set(title=f"{h} days ahead", xlim=(0, scores["mae"].max() * 1.15))
    axes[1].set_xlabel("Mean absolute error of the forecast level, percentage points")
    fig.suptitle("Forecast error in the test period, 2024 to 2026", x=0.01, ha="left", fontweight="bold", fontsize=11, y=1.04)
    _save(fig, "11_error_by_horizon_test")


def _above_threshold_test() -> pd.DataFrame:
    warn = _read("hindcast_warnings")
    return warn[(warn["period"].str.startswith("test")) & (warn["origin_pct"] >= THRESHOLD)].dropna(subset=["event"])


def roc_curves() -> None:
    from sklearn.metrics import roc_auc_score, roc_curve

    warn = _above_threshold_test()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, h in zip(axes, config.WARNING_HORIZONS):
        for name, color in [(MODEL, BLUE), (RIVAL, ORANGE)]:
            part = warn[(warn["horizon"] == h) & (warn["model"] == name)]
            fpr, tpr, _ = roc_curve(part["event"], part["probability"])
            ax.plot(fpr, tpr, color=color, label=f"{name}, AUC {roc_auc_score(part['event'], part['probability']):.2f}")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (6, 4)))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8)
        ax.set(title=f"Below 30% within {h} days", xlabel="False alarm rate", aspect="equal")
    axes[0].set_ylabel("Share of events caught")
    fig.suptitle("ROC curves of the warning, test period, days with storage still at or above 30%", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    _save(fig, "12_warning_roc_test")


def confusion_matrices() -> None:
    trade = _table("warning_trade_off_above_threshold")
    part = trade[(trade["period"].str.startswith("test")) & (trade["model"] == MODEL) & (trade["alarm_at"] == 0.5)]
    full = _above_threshold_test()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, (_, row) in zip(axes, part.iterrows()):
        h = int(row["horizon"])
        sub = full[(full["horizon"] == h) & (full["model"] == MODEL)]
        quiet = int(((sub["probability"] < 0.5) & (sub["event"] == 0)).sum())
        cells = np.array([[row["hits"], row["misses"]], [row["false_alarms"], quiet]], dtype=int)
        ax.imshow(cells, cmap="Blues", vmin=0, vmax=cells.max() * 1.6)
        for (i, j), value in np.ndenumerate(cells):
            ax.text(j, i, f"{value}", ha="center", va="center", fontsize=14, color=INK)
        ax.set_xticks([0, 1], ["Alarm", "No alarm"])
        ax.set_yticks([0, 1], ["Went below 30%", "Stayed above"], rotation=90, va="center")
        ax.tick_params(colors=INK, length=0)
        ax.grid(False)
        ax.set_title(f"Within {h} days", fontsize=10)
        ax.set_xlabel(f"Precision {row['precision']:.0%}, recall {row['recall']:.0%}", color=INK)
    fig.suptitle("Warning outcomes in the test period: alarm at probability 0.5 or more, forecast days still at or above 30%",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, y=1.03)
    _save(fig, "13_warning_confusion_test")


def reliability_diagram() -> None:
    table = _table("warning_reliability")
    table = table[table["model"] == MODEL]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, period in zip(axes, ["validation 2022-2023", "test 2024-2026"]):
        for h, color in zip(config.WARNING_HORIZONS, (BLUE, ORANGE, AQUA)):
            part = table[(table["period"] == period) & (table["horizon"] == h)]
            ax.plot(part["mean_probability"], part["event_rate"], color=color, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"within {h} days")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (6, 4)), label="perfect calibration")
        ax.set(title=period.capitalize(), xlabel="Forecast probability of going below 30%", aspect="equal")
    axes[0].set_ylabel("How often it happened")
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Reliability of the warning probability (all forecast days, five probability bins)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, y=1.02)
    _save(fig, "14_warning_reliability")


def case_study(crossing: str, name: str, number: int, legend: str) -> None:
    """Forecast fans made 90, 60 and 30 days before a crossing, and the warning probability over time."""
    crossing = pd.Timestamp(crossing)
    storage = _read("storage_daily")
    observed = storage["total_pct"].where(storage["source"].isin(features.OBSERVED_SOURCES))
    daily, warn = _read("hindcast_daily"), _read("hindcast_warnings")
    window = slice(crossing - pd.Timedelta(days=130), crossing + pd.Timedelta(days=60))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    seen = observed[window].dropna()
    available = pd.DatetimeIndex(daily["origin"].unique())
    for days_before, color in zip((90, 60, 30), (AQUA, ORANGE, BLUE)):
        wanted = crossing - pd.Timedelta(days=days_before)
        origin = available[np.abs((available - wanted).days).argmin()]
        fan = daily[daily["origin"] == origin]
        top.fill_between(fan["date"], fan["p10_pct"], fan["p90_pct"], color=color, alpha=0.13, linewidth=0)
        top.plot(fan["date"], fan["median_pct"], color=color, label=f"Forecast of {origin:%-d %b %Y} ({(crossing - origin).days} days before)")
    top.plot(seen.index, seen, color=INK, linewidth=0, marker="o", markersize=2.5, label="Published level")
    _threshold_line(top, label=False)
    top.axvline(crossing, color=GRID, linewidth=1)
    top.annotate(f"First day below 30%:\n{crossing:%-d %b %Y}", xy=(crossing, top.get_ylim()[1]), xytext=(5, -4),
                 textcoords="offset points", va="top", fontsize=9, color=MUTED)
    top.legend(loc=legend, fontsize=8)
    top.set(ylabel="Total storage, %", title=f"{name}: median forecast and 80% band from three forecast days")
    part = warn[(warn["model"] == MODEL) & (warn["horizon"] == 90)].set_index("origin")["probability"].sort_index()[window]
    bottom.plot(part.index, part, color=BLUE, marker="o", markersize=3, linewidth=1.2)
    bottom.axhline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    bottom.annotate("Alarm level 0.5", xy=(0, 0.5), xycoords=("axes fraction", "data"), xytext=(4, 4),
                    textcoords="offset points", color=MUTED, fontsize=9)
    bottom.axvline(crossing, color=GRID, linewidth=1)
    bottom.set(ylim=(-0.03, 1.03), ylabel="Probability", title="Forecast probability of going below 30% within 90 days, by forecast day")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _save(fig, f"{number}_case_study_{crossing.year}")


def latest_forecast() -> None:
    forecast = _read("forecast_latest")
    storage = _read("storage_daily")
    observed = storage["total_pct"].where(storage["source"].isin(features.OBSERVED_SOURCES))
    recent = observed[forecast.index[0] - pd.Timedelta(days=120) :].dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(recent.index, recent, color=INK, linewidth=0, marker="o", markersize=2.5, label="Published level")
    ax.fill_between(forecast.index, forecast["p10_pct"], forecast["p90_pct"], color=BLUE, alpha=BAND_ALPHA, linewidth=0,
                    label="80% band")
    ax.plot(forecast.index, forecast["median_pct"], color=BLUE, label="Median forecast")
    end = forecast.iloc[-1]
    ax.annotate(f"{end['median_pct']:.0f}%  ({end['p10_pct']:.0f} to {end['p90_pct']:.0f})", xy=(forecast.index[-1], end["median_pct"]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    _threshold_line(ax)
    ax.legend(loc="lower left")
    ax.set(ylim=(0, 100), ylabel="Total storage, %",
           title=f"90-day forecast made from the level of {recent.index[-1]:%-d %B %Y}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _save(fig, "17_latest_forecast")


_cache: dict = {}


def _feature_table() -> pd.DataFrame:
    if "table" not in _cache:
        from .models.baselines import load_table

        _cache["table"] = load_table()[0]
    return _cache["table"]


def main() -> None:
    steps = [storage_series, coverage_after_ibb, weather_product_correction, seasonal_cycle,
             daily_change_distribution, autocorrelation, rain_and_change, consumption, feature_importance,
             shap_beeswarm, error_by_horizon, roc_curves, confusion_matrices, reliability_diagram,
             lambda: case_study("2023-01-23", "Winter 2023", 15, "upper left"), lambda: case_study("2025-09-27", "Autumn 2025", 16, "lower left"),
             latest_forecast]
    for step in steps:
        step()
    print(sorted(p.name for p in config.FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
