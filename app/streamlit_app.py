"""Istanbul Reservoir Foresight: Streamlit app.

    uv run streamlit run app/streamlit_app.py

Reads only the files in app/data/, written by `uv run python -m reservoir.forecast`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reservoir import config, features, forecast  # noqa: E402

DATA = ROOT / "app" / "data"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
THRESHOLD = config.THRESHOLD_PCT
SOURCE_NAME = {"ibb_file": "İBB open data file", "iski_web": "İSKİ website", "news": "news article",
               "third_party": "third-party site that republishes İSKİ's figure", "interpolated": "interpolated",
               "edevlet": "e-Devlet", "news_compiled": "single newspaper reading (lower trust)"}

st.set_page_config(page_title="Istanbul Reservoir Foresight", layout="wide")


@st.cache_resource
def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(DATA / "model.txt"))


@st.cache_resource
def load_bundle() -> forecast.Bundle:
    return forecast.Bundle.load(DATA)


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data
def scenario_paths(consumption_pct: float, transfer_pct: float, rain_factor: float) -> np.ndarray:
    return forecast.compute_paths(load_bundle(), load_model(), consumption_pct, transfer_pct, rain_factor)


@st.cache_data
def drivers_30_days() -> pd.Series:
    return forecast.explain_paths(load_bundle(), load_model(), 30)


@st.cache_data
def test_scores() -> pd.DataFrame | None:
    """Scores of the model on the test years, by horizon; None if the table was not exported."""
    path = DATA / "hindcast_scores.csv"
    if not path.exists():
        return None
    scores = pd.read_csv(path)
    scores = scores[scores["period"].str.startswith("test")]
    return scores.pivot(index="model", columns="horizon", values=["mae", "coverage_80", "n"])


def published(storage: pd.DataFrame) -> pd.Series:
    """Levels that were actually published (no interpolated days)."""
    return storage.loc[storage["source"].isin(features.OBSERVED_SOURCES), "total_pct"].dropna()


def fan_chart(record: pd.Series, fans: dict[str, tuple[pd.DataFrame, str]], height: int = 380) -> alt.LayerChart:
    """Published levels as dots, each forecast as a median line with its 80% band, and the 30% line."""
    layers = []
    for name, (fan, color) in fans.items():
        data = fan.reset_index().assign(forecast=name)
        tooltip = [alt.Tooltip("date:T", title="Day"), alt.Tooltip("median_pct:Q", title=f"{name}: median %", format=".1f"),
                   alt.Tooltip("p10_pct:Q", title="10th percentile %", format=".1f"),
                   alt.Tooltip("p90_pct:Q", title="90th percentile %", format=".1f")]
        layers.append(alt.Chart(data).mark_area(opacity=0.16, color=color).encode(
            x="date:T", y="p10_pct:Q", y2="p90_pct:Q", tooltip=tooltip))
        layers.append(alt.Chart(data).mark_line(strokeWidth=2).encode(
            x="date:T", y="median_pct:Q", tooltip=tooltip,
            color=alt.Color("forecast:N", scale=alt.Scale(domain=list(fans), range=[c for _, c in fans.values()]),
                            legend=alt.Legend(title=None, orient="bottom") if len(fans) > 1 else None)))
    dots = record.rename("level").rename_axis("date").reset_index()
    layers.append(alt.Chart(dots).mark_circle(size=22, color=GREY, opacity=1).encode(
        x=alt.X("date:T", title=None), y=alt.Y("level:Q", title="Total storage, % of capacity", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("date:T", title="Day"), alt.Tooltip("level:Q", title="Published level %", format=".2f")]))
    rule = pd.DataFrame({"y": [THRESHOLD], "label": [f"Warning threshold {THRESHOLD:.0f}%"]})
    layers.append(alt.Chart(rule).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=GREY).encode(y="y:Q"))
    layers.append(alt.Chart(rule).mark_text(align="left", dx=4, dy=-7, color=GREY).encode(
        x=alt.value(0), y="y:Q", text="label:N"))
    return alt.layer(*layers).properties(height=height)


def noted_metric(column, label: str, value: str, note: str) -> None:
    """A figure with a plain explanatory note under it (no up or down arrow)."""
    column.metric(label, value)
    column.caption(note)


def below_probability(paths: np.ndarray, days: int) -> float:
    return float((paths[:, :days].min(axis=1) < THRESHOLD).mean())


def page_today() -> None:
    bundle, storage = load_bundle(), load_table("storage_recent")
    record = published(storage)
    paths = scenario_paths(0.0, 0.0, 1.0)
    summary = forecast.summarise_paths(paths, bundle.days)
    week_ago = record[: bundle.origin - pd.Timedelta(days=7)]
    consumption = load_table("consumption_recent")["consumption_m3"].dropna().iloc[-7:].mean()
    volume = storage.loc[bundle.origin, "total_m3"]

    st.subheader(f"Storage on {bundle.origin:%-d %B %Y}")
    a, b, c, d = st.columns(4)
    a.metric("Total storage", f"{bundle.origin_pct:.1f}%",
             f"{bundle.origin_pct - week_ago.iloc[-1]:+.1f} points in 7 days" if len(week_ago) else None)
    noted_metric(b, "Median forecast in 90 days", f"{summary['median_pct'].iloc[-1]:.0f}%",
                 f"80% band {summary['p10_pct'].iloc[-1]:.0f} to {summary['p90_pct'].iloc[-1]:.0f}%")
    noted_metric(c, "Chance of falling below 30% within 90 days", f"{below_probability(paths, 90):.0%}",
                 f"within 30 days: {below_probability(paths, 30):.0%}")
    noted_metric(d, "Stored water in days of city consumption", f"{volume / consumption:.0f} days",
                 "if no rain fell and no water was transferred")

    st.altair_chart(fan_chart(record[bundle.origin - pd.Timedelta(days=150) :], {"Forecast": (summary, BLUE)}),
                    width="stretch")
    sources = bundle.info["weather_sources"]
    st.caption(
        f"Level source: {SOURCE_NAME.get(bundle.info['origin_source'], bundle.info['origin_source'])}. "
        f"Grey dots are published levels; the line is the median of {bundle.info['paths']} simulated paths and the band holds 8 in 10 of them. "
        f"Weather behind the paths: ECMWF ensemble for {sources.get('ensemble', 0)} days, ECMWF extended range for "
        f"{sources.get('ec46', 0)} days, then the weather of past years for {sources.get('esp', 0)} days "
        f"(forecasts issued {bundle.info['issued']})."
    )
    with st.expander("What is moving the forecast over the next 30 days?"):
        parts = drivers_30_days().rename("points").rename_axis("part").reset_index()
        st.altair_chart(
            alt.Chart(parts).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X("points:Q", title="Contribution to the change in storage over 30 days, percentage points"),
                y=alt.Y("part:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                tooltip=[alt.Tooltip("part:N", title="Part"), alt.Tooltip("points:Q", title="Points", format="+.1f")],
            ).properties(height=alt.Step(30)), width="stretch")
        st.caption(
            f"The model's predicted change, split by SHAP values and averaged over the simulated paths "
            f"(sum {parts['points'].sum():+.1f} points). Bars to the right raise storage, bars to the left lower it. "
            "The split describes what the model has learned, not a measured water balance; consumption and transfers "
            "are not inputs of the model."
        )
    scores = test_scores()
    if scores is not None and "LightGBM roll-out" in scores.index:
        with st.expander("How good are these forecasts?"):
            m = scores.loc["LightGBM roll-out"]
            best_rival = scores["mae"].drop("LightGBM roll-out").min()
            st.markdown(
                f"Checked on 2024 to 2026 with forecasts re-made for {int(m['n'][30])} past days: the median was off by about "
                f"**{m['mae'][30]:.1f} points after 30 days, {m['mae'][60]:.1f} after 60 and {m['mae'][90]:.1f} after 90** "
                f"(best simple method: {best_rival[30]:.1f}, {best_rival[60]:.1f} and {best_rival[90]:.1f}). "
                f"The 80% band contained the outcome {m['coverage_80'][30]:.0%}, {m['coverage_80'][60]:.0%} and "
                f"{m['coverage_80'][90]:.0%} of the time, so it is slightly too narrow at long range. "
                "Most of the error is rain that nobody can know that far ahead."
            )
    latest = storage.loc[bundle.origin].filter(like="_pct").drop("total_pct").dropna()
    if len(latest):
        with st.expander("Level of each reservoir"):
            table = pd.DataFrame({"Reservoir": [config.DAM_LABEL[n.removesuffix("_pct")] for n in latest.index],
                                  "Level, %": latest.to_numpy(dtype=float).round(1)}).sort_values("Level, %", ascending=False)
            st.dataframe(table, hide_index=True, width="content",
                         column_config={"Level, %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})


def page_scenario() -> None:
    bundle, storage = load_bundle(), load_table("storage_recent")
    st.subheader("What if consumption, transfers or rainfall were different?")
    left, right = st.columns([1, 2.6])
    with left:
        consumption_pct = st.slider("City consumption", -20, 10, 0, 1, format="%d%%",
                                    help="Change against the same 90 days last year.")
        transfer_pct = st.slider("Melen and Yeşilçay transfers", -50, 50, 0, 5, format="%d%%",
                                 help="Change against the same months last year.")
        rain_factor = st.slider("Rainfall", 0.5, 1.5, 1.0, 0.05, format="×%.2f",
                                help="Multiplies the rain of every future day in every weather scenario.")
        st.caption(
            f"Reference: consumption {bundle.consumption_mm3.mean():.2f} and transfers {bundle.transfer_mm3.mean():.2f} "
            "million m³ per day."
        )
    base = scenario_paths(0.0, 0.0, 1.0)
    changed = scenario_paths(float(consumption_pct), float(transfer_pct), float(rain_factor))
    base_summary = forecast.summarise_paths(base, bundle.days)
    changed_summary = forecast.summarise_paths(changed, bundle.days)
    gain_points = changed_summary["median_pct"].iloc[-1] - base_summary["median_pct"].iloc[-1]
    used_per_day = bundle.consumption_mm3.mean() * (1 + consumption_pct / 100) * 1e6
    gain_days = gain_points / 100 * bundle.capacity_m3 / used_per_day
    with right:
        a, b, c = st.columns(3)
        a.metric("Median level in 90 days", f"{changed_summary['median_pct'].iloc[-1]:.1f}%",
                 f"{gain_points:+.1f} points against the default forecast")
        noted_metric(b, "Days of consumption gained", f"{gain_days:+.0f} days",
                 "extra stored water after 90 days, in days of city use")
        noted_metric(c, "Chance of falling below 30% within 90 days", f"{below_probability(changed, 90):.0%}",
                 f"default forecast: {below_probability(base, 90):.0%}")
        record = published(storage)[bundle.origin - pd.Timedelta(days=60) :]
        st.altair_chart(fan_chart(record, {"Default forecast": (base_summary, BLUE), "Scenario": (changed_summary, ORANGE)}),
                        width="stretch")
    st.caption(
        "Consumption and transfer changes are applied as a plain water balance: each million m³ not drawn from the "
        "reservoirs, or brought in by transfer, adds 0.115 points of storage. This is an assumption, not something the "
        "model learned; the records of consumption and transfers are too short for that. "
        "The rainfall factor goes through the model, so its effect depends on season and on how wet the ground is."
    )


def page_replay() -> None:
    daily, warn, storage = load_table("hindcast_daily"), load_table("hindcast_warnings"), load_table("storage_recent")
    record = published(storage)
    origins = pd.DatetimeIndex(sorted(daily["origin"].unique()))
    st.subheader("Replay: the forecast made on a past day, next to what happened")
    picked = st.date_input("Forecast day", value=pd.Timestamp("2025-07-30").date(), min_value=origins[0].date(),
                           max_value=origins[-1].date(),
                           help="Days without a published level have no forecast; the nearest day with one is used.")
    origin = origins[np.abs((origins - pd.Timestamp(picked)).days).argmin()]
    fan = daily[daily["origin"] == origin].set_index("date")
    period = fan["period"].iloc[0]
    after = record[origin + pd.Timedelta(days=1) : origin + pd.Timedelta(days=90)]
    model_rows = warn[(warn["origin"] == origin) & (warn["model"] == "LightGBM roll-out")].set_index("horizon")

    cols = st.columns(4)
    cols[0].metric(f"Level on {origin:%-d %b %Y}", f"{record.get(origin, np.nan):.1f}%")
    for col, h in zip(cols[1:], config.WARNING_HORIZONS):
        happened = model_rows.loc[h, "event"] if h in model_rows.index else np.nan
        outcome = "too few published levels in that window to tell" if np.isnan(happened) else ("it did go below 30%" if happened == 1 else "it stayed above 30%")
        noted_metric(col, f"Forecast chance of below 30% within {h} days",
                     f"{model_rows.loc[h, 'probability']:.0%}" if h in model_rows.index else "n/a", outcome)
    shown = record[origin - pd.Timedelta(days=60) : origin + pd.Timedelta(days=90)]
    st.altair_chart(fan_chart(shown, {"Forecast": (fan, BLUE)}), width="stretch")
    if len(after):
        last_day = after.index[-1]
        error = fan.loc[last_day, "median_pct"] - after.iloc[-1]
        st.caption(
            f"Forecast of {origin:%-d %B %Y} ({period}). On {last_day:%-d %B %Y}, {(last_day - origin).days} days later, "
            f"the published level was {after.iloc[-1]:.1f}%; the median forecast for that day was {fan.loc[last_day, 'median_pct']:.1f}% "
            f"({error:+.1f} points). Grey dots after the forecast day were not known when the forecast was made."
        )
    st.caption(
        "Forecasts for 2022 and 2023 use only the weather of earlier years. From March 2024 they also use the 7-day "
        "weather forecast that was issued on the day. No observed future weather is used anywhere."
    )


st.title("Istanbul Reservoir Foresight")
st.caption("90-day outlook for the total water stored in Istanbul's ten reservoirs. Samsung Innovation Campus capstone, Group 5.")
def page_about() -> None:
    storage = load_table("storage_recent")
    after = storage[storage.index > "2024-02-19"]
    counts = after["source"].fillna("missing").value_counts()
    trusted = int(counts.reindex(list(features.OBSERVED_SOURCES)).sum())
    st.subheader("What this is, and what it is not")
    st.markdown(
        f"""
**What it does.** Every day the app takes the latest published storage level and simulates the next 90 days
{load_bundle().info['paths']} times, each with a different possible weather. A machine-learning model (LightGBM), trained on
daily records since 2000, turns each day's weather into a change in storage. The spread of the simulated paths
is the uncertainty.

**Who it is for.** Anyone who wants to see the risk ahead and not only today's percentage: residents, journalists,
students, and people who plan saving campaigns. It supports UN Sustainable Development Goals 6 (clean water) and
13 (climate action).

**Limits you should know.**
- It is a student project, **not an official İSKİ or İBB forecast**, and no basis for operational decisions.
- Rain beyond about two weeks cannot be forecast. After that the paths use the weather of past years, so the band
  is wide for a reason.
- The warning was tested on only four falls below 30% (2023, 2024, 2025). In those years it gave roughly three to
  five weeks of notice at the 90-day horizon, about as much as a simple method based on past years.
- The model does not see consumption or transfers, which İSKİ changes during a drought. In summer 2025 storage
  fell faster than every median forecast.
- Scenario sliders for consumption and transfers use a plain water balance, an assumption that the data could not confirm.
- The open İBB series ends on 19 February 2024. Of the {len(after):,} days since then, {trusted} are published values
  from İSKİ, news articles or a site that republishes İSKİ's figure, {int(counts.get('news_compiled', 0))} are single
  newspaper readings of lower trust (shown nowhere as published levels and not used to train or score the model),
  and {int(counts.get('interpolated', 0))} are interpolated.

**Data.** Reservoir levels, consumption and transfers: İBB Open Data Portal and İSKİ. Weather: ERA5 and ECMWF
forecasts through Open-Meteo. No personal data are used.

**Code and report.** github.com/edasaruhan/SIC_AI_20_Capstone_Group_5
"""
    )


today, scenario, replay, about = st.tabs(["Today", "Scenario", "Replay", "About and limits"])
with today:
    page_today()
with scenario:
    page_scenario()
with replay:
    page_replay()
with about:
    page_about()
