"""Build the historical processed tables and verify them against assignment 1.

Run with:  uv run python -m reservoir.clean.build

Reads only from data/raw/, writes parquet files to data/processed/ and a
verification table to reports/tables/historical_verification.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from reservoir import config, features, stats
from reservoir.clean import backfill, demand, ibb, weather


@dataclass(frozen=True)
class Historical:
    """The cleaned historical tables."""

    storage: pd.DataFrame
    official: pd.DataFrame
    rain_consumption: pd.DataFrame
    transfers: pd.DataFrame
    weather: pd.DataFrame  # the files used in assignment 1 (default mix)
    weather_era5: pd.DataFrame  # pure ERA5, used for modelling


def load_historical() -> Historical:
    """Parse every raw historical file."""
    return Historical(
        storage=ibb.load_occupancy(),
        official=ibb.load_official_total(),
        rain_consumption=ibb.load_rain_consumption(),
        transfers=ibb.load_transfers(),
        weather=weather.load_weather(product="original"),
        weather_era5=weather.load_weather(product="era5"),
    )


def verification_table(h: Historical) -> pd.DataFrame:
    """Each published number from assignment 1 next to the value computed here.

    `published` is the figure as printed in the report (docs/project_brief.md section 3);
    a row matches when the computed value rounds to it.
    """
    total = h.storage["total_pct"]
    rows: list[tuple[str, object, object]] = []

    def add(name: str, published: object, computed: object, digits: int | None = None) -> None:
        shown = round(float(computed), digits) if digits is not None else computed
        rows.append((name, published, shown))

    capacity = ibb.load_capacity()
    add("Capacity in file, total m³", 868_683_000, int(capacity.sum()))

    s = stats.storage_summary(total)
    add("Storage: first day", "2000-10-23", s["first_day"])
    add("Storage: last day", "2024-02-19", s["last_day"])
    add("Storage: days", 8520, s["days"])
    add("Storage: missing days", 0, s["missing_days"])
    add("Rows stored as 0–100 (2023)", 130, int((h.storage["flag"] == "unit_fixed_pct").sum()))
    corrupt = h.storage.index[h.storage["flag"] == "corrupt_row_replaced"]
    add("Corrupted rows replaced", "2007-12-25", ", ".join(d.date().isoformat() for d in corrupt))
    add("Alibey zero days", 210, int((h.storage["Alibey_pct"] == 0).sum()))
    add("Pabuçdere zero days", 1, int((h.storage["Pabucdere_pct"] == 0).sum()))
    add("Total: mean %", 64.8, s["mean"], 1)
    add("Total: SD", 22.6, s["sd"], 1)
    add("Total: minimum %", 9.2, s["min"], 1)
    add("Total: date of minimum", "2007-11-05", s["min_date"])
    add("Total: maximum %", 99.8, s["max"], 1)
    add("Total: date of maximum", "2003-04-15", s["max_date"])

    p = stats.persistence(total)
    for h_days, r, change in ((30, 0.92, 6.9), (60, 0.75, 12.7), (90, 0.54, 17.8)):
        add(f"Persistence {h_days} d: correlation", r, p.loc[h_days, "correlation"], 2)
        add(f"Persistence {h_days} d: mean abs change", change, p.loc[h_days, "mean_abs_change"], 1)

    cycle = stats.seasonal_cycle(total)
    add("Seasonal peak: date", "13 Apr", stats.day_of_year_label(int(cycle.idxmax())))
    add("Seasonal peak: %", 82.6, cycle.max(), 1)
    add("Seasonal low: date", "23 Oct", stats.day_of_year_label(int(cycle.idxmin())))
    add("Seasonal low: %", 46.9, cycle.min(), 1)

    spells = stats.below_threshold_spells(total)
    spell_text = "; ".join(f"{a} to {b}" for a, b in zip(spells["start"], spells["end"]))
    published_spells = (
        "2007-07-26 to 2008-02-17; 2008-07-15 to 2008-12-23; 2014-02-22 to 2014-03-10; "
        "2014-05-03 to 2014-05-10; 2014-05-16 to 2014-10-29; 2020-11-02 to 2021-01-17; "
        "2023-01-23 to 2023-02-05; 2023-08-29 to 2023-11-29"
    )
    add("Below-30% spells", published_spells, spell_text)

    x = ibb.crosscheck_official(h.storage, h.official)
    add("Official series: rows", 5941, x["rows"])
    add("Official series: unique days", 5939, x["unique_days"])
    add("Official vs computed: correlation > 0.999", True, x["correlation"] > 0.999)
    add("Official vs computed: mean abs diff, points", 0.01, x["mean_abs_diff"], 2)
    add("Official vs computed: days differing > 0.5", 2, x["days_over_half_point"])

    climate = stats.monthly_climate(h.weather)
    wet = sorted(climate.index[climate["precip_mm"] > climate["et0_mm"]])
    add("Months with precipitation > ET0", "[1, 2, 3, 10, 11, 12]", str(wet))
    anomaly = stats.water_year_anomaly(h.weather)
    add("Driest water year, % of mean", -46, anomaly.min(), 0)
    add("Driest water year ends in", 2007, int(anomaly.idxmin()))
    add("Wettest water year, % of mean", 35, anomaly.max(), 0)
    add("Wettest water year ends in", 2026, int(anomaly.idxmax()))
    sides_r = h.weather[f"precip_mm_{config.EUROPEAN}"].corr(h.weather[f"precip_mm_{config.ANATOLIAN}"])
    add("Daily rain correlation between the two points", 0.78, sides_r, 2)

    g = stats.era5_vs_gauges(h.weather, h.rain_consumption)
    add("ERA5 vs gauges, European: daily r", 0.67, g.loc[config.EUROPEAN, "daily_r"], 2)
    add("ERA5 vs gauges, Anatolian: daily r", 0.66, g.loc[config.ANATOLIAN, "daily_r"], 2)
    add("ERA5 vs gauges, European: monthly r", 0.86, g.loc[config.EUROPEAN, "monthly_r"], 2)
    add("ERA5 vs gauges, Anatolian: monthly r", 0.83, g.loc[config.ANATOLIAN, "monthly_r"], 2)
    add("ERA5 bias, European, %", -5, g.loc[config.EUROPEAN, "bias_pct"], 0)
    add("ERA5 bias, Anatolian, %", 7, g.loc[config.ANATOLIAN, "bias_pct"], 0)

    link = stats.rain_storage_link(total, h.weather)["correlation"]
    add("Rain link Oct–Mar, 30-day sum", 0.27, link["Oct-Mar", 30, "all"], 2)
    add("Rain link Oct–Mar, 90-day sum", 0.23, link["Oct-Mar", 90, "all"], 2)
    add("Rain link Apr–Sep, 30-day sum", 0.31, link["Apr-Sep", 30, "all"], 2)
    add("Rain link Apr–Sep, 90-day sum", 0.25, link["Apr-Sep", 90, "all"], 2)
    add("Rain link Oct–Mar, storage < 50%, 30-day sum", 0.40, link["Oct-Mar", 30, "below 50%"], 2)
    add("Rain link Oct–Mar, storage < 50%, 90-day sum", 0.50, link["Oct-Mar", 90, "below 50%"], 2)

    c = stats.consumption_summary(h.rain_consumption["consumption_m3"], h.weather)
    add("Consumption: first day", "2011-01-01", c["first_day"])
    add("Consumption: last day", "2024-02-18", c["last_day"])
    add("Consumption: days", 4797, c["days"])
    add("Consumption: mean m³/day", 2_737_182, c["mean_m3_per_day"], 0)
    add("Consumption: growth, thousand m³/day per year", 64, c["growth_m3_per_day_per_year"] / 1000, 0)
    add("Consumption vs temperature: r", 0.47, c["temperature_r"], 2)
    add("Consumption vs temperature within year: r", 0.82, c["temperature_r_within_year"], 2)

    t = stats.annual_transfers(h.transfers, h.rain_consumption["consumption_m3"])
    add("Transfers: smallest year, million m³", 186, t["transfer_million_m3"].min(), 0)
    add("Transfers: largest year, million m³", 749, t["transfer_million_m3"].max(), 0)
    add("Transfers: lowest % of consumption", 19, t["pct_of_consumption"].min(), 0)
    add("Transfers: highest % of consumption", 67, t["pct_of_consumption"].max(), 0)

    table = pd.DataFrame(rows, columns=["quantity", "published", "computed"])
    table["match"] = [_same(a, b) for a, b in zip(table["published"], table["computed"])]
    return table


def _same(published: object, computed: object) -> bool:
    if isinstance(published, (int, float)) and not isinstance(published, bool):
        return abs(float(published) - float(computed)) < 1e-9
    return str(published) == str(computed)


def write_outputs(h: Historical, table: pd.DataFrame) -> list[str]:
    """Write the processed tables and the verification report."""
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in (
        ("storage_daily", h.storage),
        ("rain_consumption_daily", h.rain_consumption),
        ("transfers_monthly", h.transfers),
        ("weather_daily", h.weather_era5),
        ("weather_assignment1_daily", h.weather),
    ):
        path = config.PROCESSED / f"{name}.parquet"
        frame.to_parquet(path)
        written.append(f"{path.relative_to(config.ROOT)}: {len(frame)} rows, "
                       f"{frame.index.min().date()} to {frame.index.max().date()}")

    lines = [
        "# Historical data: published vs. computed",
        "",
        "Generated by `uv run python -m reservoir.clean.build`. `published` is the value in",
        "assignment 1 (docs/project_brief.md section 3); `computed` comes from the raw files.",
        "",
        "| Quantity | Published | Computed | Match |",
        "|---|---|---|---|",
    ]
    for row in table.itertuples():
        lines.append(f"| {row.quantity} | {row.published} | {row.computed} | {'yes' if row.match else 'NO'} |")
    path = config.TABLES / "historical_verification.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(str(path.relative_to(config.ROOT)))
    return written


def _markdown(frame: pd.DataFrame, index: bool = True) -> list[str]:
    """A DataFrame as markdown table lines (no extra dependency needed)."""
    shown = frame.reset_index() if index else frame
    lines = ["| " + " | ".join(str(c) for c in shown.columns) + " |", "|" + "---|" * len(shown.columns)]
    for row in shown.itertuples(index=False):
        cells = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def extend_storage(h: Historical, last_day: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Storage from 2000 to `last_day` (default: yesterday) and its coverage report."""
    last_day = last_day or (pd.Timestamp.today().normalize() - pd.Timedelta(days=1))
    sources = backfill.gather()
    storage = backfill.build_storage(h.storage, sources, last_day)
    since = h.storage.index.max() + pd.Timedelta(days=1)
    recent = storage[storage.index >= since]
    observed = recent["source"].isin(features.OBSERVED_SOURCES)
    single = recent["source"] == "news_compiled"

    report = [
        "# Storage after the İBB series ends: coverage report",
        "",
        "Generated by `uv run python -m reservoir.clean.build`.",
        "",
        f"Period: {since.date()} to {last_day.date()} ({len(recent)} days).",
        f"Observed: {int(observed.sum())} days. Single news readings (lower trust, not used for training or scoring): "
        f"{int(single.sum())} days. Interpolated (gaps of at most {backfill.MAX_FILL_DAYS} days): "
        f"{int((recent['source'] == 'interpolated').sum())} days. Missing: {int(recent['total_pct'].isna().sum())} days.",
        "",
        "## Days per source and year",
        "",
        *_markdown(backfill.coverage(storage, since)),
        "",
        "## Agreement of the lower-priority sources with İSKİ and İBB values on shared days",
        "",
        *_markdown(backfill.agreement(sources, h.storage["total_pct"])),
        "",
        "## Remaining gaps (no value for the city total)",
        "",
        *_markdown(backfill.gaps(storage[storage.index >= since]), index=False),
        "",
        f"## Day-to-day changes above {backfill.REVIEW_JUMP_POINTS} points (to review)",
        "",
        *_markdown(backfill.jumps_to_review(storage, since).round(2)),
        "",
        "## News articles rejected by the parser",
        "",
        *_markdown(sources["_news_rejected"], index=False),
        "",
        "## Single news readings that were not used",
        "",
        *_markdown(sources["_compiled_rejected"], index=False),
        "",
        f"İSKİ captures that disagree with each other: {len(sources['_iski_conflicts'])}. "
        f"İSKİ files that could not be read: {len(sources['_iski_unreadable'])}.",
    ]
    return storage, report


def main() -> None:
    h = load_historical()
    table = verification_table(h)
    for line in write_outputs(h, table):
        print("wrote", line)
    storage, report = extend_storage(h)
    storage.to_parquet(config.PROCESSED / "storage_daily.parquet")
    (config.TABLES / "storage_coverage.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    last_day = storage.index.max()
    iski_observations = demand.load_iski_observations()
    consumption = demand.build_consumption(h.rain_consumption["consumption_m3"], iski_observations, last_day)
    consumption.to_parquet(config.PROCESSED / "consumption_daily.parquet")
    transfers = demand.extend_transfers(h.transfers, iski_observations, last_day)
    transfers.to_parquet(config.PROCESSED / "transfers_monthly.parquet")
    recent = consumption[consumption.index > h.rain_consumption.index.max()]
    how = (recent["source"].fillna("none") + " " + recent["flag"]).str.strip().value_counts().to_dict()
    print(f"wrote data/processed/consumption_daily.parquet: {len(consumption)} rows to {last_day.date()}; after the İBB file: {how}")
    print(f"wrote data/processed/transfers_monthly.parquet again, extended to {transfers.index.max().date()}")
    print(f"wrote data/processed/storage_daily.parquet again, extended: {len(storage)} rows to {storage.index.max().date()}")
    print("wrote reports/tables/storage_coverage.md")
    print("\n".join(report[4:7]))
    print()
    print("storage source counts:", h.storage["source"].value_counts().to_dict())
    print("storage flag counts:  ", h.storage["flag"].replace("", "none").value_counts().to_dict())
    print("transfer source counts:", h.transfers["source"].value_counts().to_dict())
    print()
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 45):
        print(table.to_string(index=False))
    print()
    print(f"{int(table['match'].sum())} of {len(table)} published numbers reproduced")


if __name__ == "__main__":
    main()
