"""Rebuild daily storage after the İBB series ends (19 Feb 2024).

Three kinds of evidence are combined for the city total, in this order of
trust:

1. `iski_web`: İSKİ's own responses, captured live or kept by the Wayback
   Machine (two decimals);
2. `news`: BirGün's daily article quoting İSKİ;
3. `third_party`: dolulukorani.com's daily list (one decimal);
4. `news_compiled`: single readings from other newspapers, taken from a
   teammate's hand-compiled file and from archived Fotomaç articles. Checked
   against İSKİ these are exact on about three days in four and carry the
   previous day's value on most of the others, so they fill gaps but do not
   count as observed days for training or scoring (`features.OBSERVED_SOURCES`).

A lower source is used for a day only when no higher one has it. Days with
no evidence are filled by straight-line interpolation only inside short gaps
(`MAX_FILL_DAYS`), marked `interpolated`; longer gaps stay empty and are
listed in the coverage report. Nothing is filled silently.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from reservoir import config
from reservoir.clean import iski, news
from reservoir.collect.dolulukorani import RAW_DIR as DOLULUKORANI_DIR

MAX_FILL_DAYS = 7
PRIORITY = ("iski_web", "news", "third_party", "news_compiled")
COMPILED_FILE = config.RAW / "compiled" / "istanbul_daily_2024-02_to_2026-12_complete_v3.csv"
COMPILED_AGREE_POINTS = 0.02  # the file and Fotomaç count as agreeing within this
COMPILED_RANGE_MARGIN = 0.5  # a reading may leave the range of its trusted neighbours by this much
# A change of the city total larger than this between two consecutive days is
# listed for review. The largest genuine one-day rise on record is 10.45.
REVIEW_JUMP_POINTS = 3.0


def load_third_party(raw_dir: Path = DOLULUKORANI_DIR) -> pd.DataFrame:
    """dolulukorani.com's daily city total from the newest saved response.

    Only the `data` list is used. The response also has a `dsi_official` list,
    which differs from İSKİ's own figures by up to 1.5 points on the days both
    exist, so it is not used.
    """
    files = sorted(raw_dir.glob("*__history.json"))
    if not files:
        return pd.DataFrame(columns=iski.COLUMNS)
    path = files[-1]
    payload = json.loads(path.read_text(encoding="utf-8"))
    retrieved = pd.to_datetime(path.name.split("__")[0], format="%Y%m%dT%H%M%SZ")
    rows = [
        (pd.Timestamp(r["date"]), "total", "pct", float(r["fill_rate"]), "dolulukorani", retrieved, "third_party")
        for r in payload["data"]
        if r.get("fill_rate") is not None
    ]
    return pd.DataFrame(rows, columns=iski.COLUMNS)


def gather() -> dict[str, pd.DataFrame]:
    """One reconciled observation table per source label."""
    iski_all, unreadable = iski.load_observations()
    iski_latest, conflicts = iski.reconcile(iski_all)
    news_all, rejected = news.load_observations()
    # Where two outlets report the same day, BirGün is kept: it matches İSKİ to
    # 0.03 points on every shared day, while Habertürk is off by up to 0.17
    # (it sometimes prints an earlier reading). `_series` keeps the last row.
    news_all = news_all.sort_values("endpoint", ascending=False, kind="stable")
    third_party = load_third_party()
    trusted = pd.concat([_series(table, "total") for table in (iski_latest, news_all, third_party)])
    trusted = trusted[~trusted.index.duplicated(keep="first")].sort_index()
    compiled, compiled_rejected = load_compiled(trusted)
    return {
        "iski_web": iski_latest,
        "news": news_all,
        "third_party": third_party,
        "news_compiled": compiled,
        "_compiled_rejected": compiled_rejected,
        "_iski_conflicts": conflicts,
        "_iski_unreadable": pd.DataFrame({"file": unreadable}),
        "_news_rejected": rejected,
    }


def _series(table: pd.DataFrame, series: str, variable: str = "pct") -> pd.Series:
    rows = table[(table["series"] == series) & (table["variable"] == variable)]
    return rows.drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()


def agreement(sources: dict[str, pd.DataFrame], historical_total: pd.Series) -> pd.DataFrame:
    """How well the sources agree on the city total where they overlap."""
    reference = pd.concat([historical_total, _series(sources["iski_web"], "total")])
    reference = reference[~reference.index.duplicated(keep="first")].sort_index()
    rows = []
    for name in ("news", "third_party", "news_compiled"):
        pair = pd.concat([reference.rename("ref"), _series(sources[name], "total").rename("x")], axis=1).dropna()
        diff = (pair["x"] - pair["ref"]).abs()
        rows.append(
            {
                "source": name,
                "compared_with": "İBB file and İSKİ responses",
                "days": len(pair),
                "mean_abs_diff": float(diff.mean()) if len(pair) else np.nan,
                "max_abs_diff": float(diff.max()) if len(pair) else np.nan,
                "share_within_0.06": float((diff <= 0.06).mean()) if len(pair) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("source")


def load_compiled(trusted_total: pd.Series, path: Path = COMPILED_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lower-trust daily totals, and the readings that were rejected with the reason.

    Two inputs are combined: the teammate's file (rows it marks as
    interpolated, rows that only repeat dolulukorani.com, and rows whose total
    is really the Ömerli value are dropped) and the archived Fotomaç articles.
    A day is used when
    - both inputs have it and agree, or only one has it, and
    - the value does not leave the range spanned by the nearest trusted
      readings before and after it by more than `COMPILED_RANGE_MARGIN`.
    Days on which the two inputs disagree are not used at all.
    """
    file_total = pd.Series(dtype="float64")
    rejected: list[tuple] = []
    if path.exists():
        table = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        table = table[(table["is_interpolated"] == 0) & (table["source"] != "dolulukorani_api")]
        wrong_column = table["total_fill_rate"] == table["omerli"]
        rejected += [(d.date(), "file", v, "total equals the Ömerli value") for d, v in table.loc[wrong_column, "total_fill_rate"].items()]
        file_total = table.loc[~wrong_column, "total_fill_rate"].astype("float64")
    fotomac = news.load_fotomac()

    both = pd.concat([file_total.rename("file"), fotomac.rename("fotomac")], axis=1, sort=True)
    known = trusted_total.reindex(both.index.union(trusted_total.index)).sort_index()
    before, after = known.ffill().reindex(both.index), known.bfill().reindex(both.index)
    low = pd.concat([before, after], axis=1).min(axis=1) - COMPILED_RANGE_MARGIN
    high = pd.concat([before, after], axis=1).max(axis=1) + COMPILED_RANGE_MARGIN

    rows = []
    for day, pair in both.iterrows():
        values = pair.dropna()
        if len(values) == 2 and abs(values["file"] - values["fotomac"]) > COMPILED_AGREE_POINTS:
            rejected.append((day.date(), "file and fotomac", f"{values['file']} / {values['fotomac']}", "the two disagree"))
            continue
        value = float(values["fotomac"] if "fotomac" in values else values["file"])
        if not low[day] <= value <= high[day]:  # also false when a neighbour is missing
            rejected.append((day.date(), "+".join(values.index), value, "outside the range of the trusted readings around it"))
            continue
        rows.append((day, "total", "pct", value, "+".join(values.index), pd.NaT, "news_compiled"))
    return (
        pd.DataFrame(rows, columns=iski.COLUMNS),
        pd.DataFrame(rejected, columns=["date", "input", "value", "reason"]),
    )


def build_storage(historical: pd.DataFrame, sources: dict[str, pd.DataFrame], last_day: pd.Timestamp) -> pd.DataFrame:
    """Historical storage extended day by day to `last_day`."""
    start = historical.index.max() + pd.Timedelta(days=1)
    days = pd.date_range(start, last_day, name="date")
    dam_columns = [f"{d}_pct" for d in config.DAMS]
    new = pd.DataFrame(index=days, columns=historical.columns, dtype="object")
    new[dam_columns + ["total_pct", "total_m3", "capacity_m3"]] = np.nan
    new["source"] = None
    new["flag"] = ""

    for name in PRIORITY:
        total = _series(sources[name], "total").reindex(days)
        take = new["total_pct"].isna() & total.notna()
        new.loc[take, "total_pct"] = total[take]
        new.loc[take, "source"] = name
        if name == "news_compiled":
            new.loc[take, "flag"] = "single_news_reading"
        for dam in config.DAMS:
            values = _series(sources[name], dam).reindex(days)
            use = new[f"{dam}_pct"].isna() & values.notna()
            new.loc[use, f"{dam}_pct"] = values[use]

    numeric = dam_columns + ["total_pct", "total_m3", "capacity_m3"]
    new[numeric] = new[numeric].astype("float64")

    # Fill short gaps between two observed days; leave long gaps empty.
    observed = new["total_pct"].notna()
    joined = pd.concat([historical["total_pct"], new["total_pct"]])
    filled = joined.interpolate(method="time", limit_area="inside")
    gap_id = observed.cumsum()
    gap_length = (~observed).groupby(gap_id).transform("sum")
    fill = ~observed & (gap_length <= MAX_FILL_DAYS) & filled.reindex(days).notna()
    new.loc[fill, "total_pct"] = filled.reindex(days)[fill]
    new.loc[fill, "source"] = "interpolated"
    new.loc[fill, "flag"] = "gap_filled_linear"
    new.loc[new["total_pct"].isna(), "flag"] = "missing"

    new["capacity_m3"] = [float(config.capacity_on(d.date()).total_m3) for d in days]
    new["total_m3"] = new["total_pct"] / 100.0 * new["capacity_m3"]
    return pd.concat([historical, new])


def gaps(storage: pd.DataFrame) -> pd.DataFrame:
    """Every run of days without a value for the city total."""
    missing = storage["total_pct"].isna()
    run_id = (missing != missing.shift()).cumsum()
    rows = [
        {"start": run.index[0].date().isoformat(), "end": run.index[-1].date().isoformat(), "days": len(run)}
        for _, run in storage[missing].groupby(run_id[missing])
    ]
    return pd.DataFrame(rows, columns=["start", "end", "days"])


def jumps_to_review(storage: pd.DataFrame, since: pd.Timestamp) -> pd.DataFrame:
    """Day-to-day changes of the total large enough to deserve a look."""
    recent = storage.loc[storage.index >= since, ["total_pct", "source"]].copy()
    recent["change"] = recent["total_pct"].diff()
    recent["previous_source"] = recent["source"].shift()
    return recent[recent["change"].abs() > REVIEW_JUMP_POINTS]


def coverage(storage: pd.DataFrame, since: pd.Timestamp) -> pd.DataFrame:
    """Days per source and year from `since` on."""
    recent = storage[storage.index >= since]
    label = recent["source"].fillna("missing")
    table = pd.crosstab(recent.index.year, label)
    table.index.name = "year"
    table["total_days"] = table.sum(axis=1)
    return table
