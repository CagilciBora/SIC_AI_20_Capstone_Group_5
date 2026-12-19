"""Parsers for the İBB Open Data Portal files in data/raw/ibb/.

Each loader reads one raw file, fixes known unit and naming problems, and
returns a tidy DataFrame indexed by date. Nothing here writes to data/raw/.
Every fix is recorded in a `flag` column and every row carries a `source`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from reservoir import config

OCCUPANCY_FILE = "istanbul-dams-daily-occupancy-rates.xlsx"
CAPACITY_FILE = "istanbul-dams-maximum-deposition-volumes-m3.xlsx"
OFFICIAL_TOTAL_FILE = "dam_occupancy.csv"
RAIN_CONSUMPTION_FILE = "istanbul-barajlarnda-ya-ve-gunluk-tuketim-verileri.xlsx"
TRANSFERS_ANNUAL_FILE = "melen-ve-yeilcay-regulatorlerinden-alnan-su-miktarlar.csv"
MELEN_MONTHLY_FILE = "melen-regulatorlerinden-alnan-su-miktarlarlar.xlsx"
YESILCAY_MONTHLY_FILE = "yeilcay-regulatorlerinden-alnan-su-miktarlarlar.xlsx"

# A one-day jump of the city total larger than this, which is fully reversed
# the next day, is treated as a corrupted row. The largest genuine one-day
# rise in the record is about 10.5 points, and genuine rises are not reversed.
SPIKE_POINTS = 15.0

_FOLD = str.maketrans("ıİöÖçÇüÜşŞğĞ", "iIoOcCuUsSgG")

# Spellings found in the raw files that folding alone does not resolve.
_ALIASES = {
    "b.cekmece": "Buyukcekmece",
    "papucdere": "Pabucdere",
    "istirancalar": "Istrancalar",
}
_BY_FOLDED = {d.lower(): d for d in config.DAMS}


def canonical_dam(name: str) -> str:
    """Map any spelling of a dam name in the raw files to its canonical name."""
    folded = str(name).strip().translate(_FOLD).lower()
    if folded in _ALIASES:
        return _ALIASES[folded]
    if folded in _BY_FOLDED:
        return _BY_FOLDED[folded]
    raise KeyError(f"Unknown dam name: {name!r}")


def _parse_mixed_date(value: object) -> pd.Timestamp:
    """Excel dates arrive as datetimes; the 2023 text rows are day-first."""
    if isinstance(value, str):
        return pd.to_datetime(value, dayfirst=True)
    return pd.Timestamp(value)


def load_capacity(raw_dir: Path = config.RAW_IBB) -> pd.Series:
    """Capacity per dam in m³ from the İBB file, indexed by canonical name."""
    df = pd.read_excel(raw_dir / CAPACITY_FILE)
    df.columns = ["dam", "capacity_m3"]
    df = df[df["dam"].str.strip().str.lower() != "toplam"]
    capacity = pd.Series(
        df["capacity_m3"].astype("int64").to_numpy(),
        index=[canonical_dam(d) for d in df["dam"]],
        name="capacity_m3",
    )
    return capacity.loc[list(config.DAMS)]


def load_occupancy(raw_dir: Path = config.RAW_IBB) -> pd.DataFrame:
    """Daily occupancy per dam in percent (0–100), with total, source and flag.

    Fixes applied, each recorded in `flag`:
    - `unit_fixed_pct`: rows stored as 0–100 instead of 0–1 fractions
      (1 Apr – 8 Aug 2023) are brought to the common unit;
    - `corrupt_row_replaced`: a one-day spike that is fully reversed the next
      day (25 Dec 2007) is replaced by linear interpolation between its
      neighbours, and its `source` becomes `interpolated`.
    """
    raw = pd.read_excel(raw_dir / OCCUPANCY_FILE)
    dates = raw.iloc[:, 0].map(_parse_mixed_date)
    values = raw.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    values.columns = [canonical_dam(c) for c in values.columns]
    values = values[list(config.DAMS)]
    values.index = pd.DatetimeIndex(dates, name="date")

    # Unit fix: a row whose largest value exceeds 1.5 cannot be a fraction.
    is_percent = values.max(axis=1) > 1.5
    pct = values.where(is_percent, values * 100.0)

    pct = pct.sort_index()
    is_percent = is_percent.sort_index()
    if pct.index.has_duplicates:
        raise ValueError("Duplicate dates in the occupancy file")

    flag = pd.Series("", index=pct.index, name="flag")
    flag[is_percent] = "unit_fixed_pct"
    source = pd.Series("ibb_file", index=pct.index, name="source")

    # Corrupt rows: the total jumps and returns the next day.
    weights = _capacity_weights(pct.index)
    total = (pct * weights).sum(axis=1)
    jump_in = total.diff()
    jump_out = total.diff(-1)
    corrupt = (jump_in.abs() > SPIKE_POINTS) & (jump_out.abs() > SPIKE_POINTS)
    corrupt &= np.sign(jump_in) == np.sign(jump_out)
    if corrupt.any():
        pct[corrupt] = np.nan
        pct = pct.interpolate(method="time")
        flag[corrupt] = "corrupt_row_replaced"
        source[corrupt] = "interpolated"

    out = pct.add_suffix("_pct")
    capacity_total = _capacity_total(pct.index)
    out["total_pct"] = (pct * weights).sum(axis=1)
    out["total_m3"] = out["total_pct"] / 100.0 * capacity_total
    out["capacity_m3"] = capacity_total
    out["source"] = source
    out["flag"] = flag
    return out


def _capacity_weights(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Share of total capacity per dam for every date (rows sum to 1)."""
    rows = []
    for day in index:
        period = config.capacity_on(day.date())
        rows.append({d: period.m3[d] / period.total_m3 for d in config.DAMS})
    return pd.DataFrame(rows, index=index)


def _capacity_total(index: pd.DatetimeIndex) -> pd.Series:
    """Total capacity in m³ that applies on every date."""
    return pd.Series(
        [config.capacity_on(d.date()).total_m3 for d in index], index=index, dtype="float64"
    )


def load_official_total(raw_dir: Path = config.RAW_IBB) -> pd.DataFrame:
    """Official city total as published, duplicates included.

    Columns: `official_pct`, `official_million_m3`. Used only for
    cross-checking the computed total, so nothing is dropped here.
    """
    df = pd.read_csv(raw_dir / OFFICIAL_TOTAL_FILE, parse_dates=["DATE"])
    df.columns = ["date", "official_pct", "official_million_m3"]
    return df.set_index("date").sort_index(kind="stable")


def crosscheck_official(storage: pd.DataFrame, official: pd.DataFrame) -> dict:
    """Compare the computed total with the official series.

    Where the official series has two different values for one date, the one
    closer to the computed total is kept and the choice is reported.
    """
    joined = official.join(storage["total_pct"], how="inner")
    joined["abs_diff"] = (joined["official_pct"] - joined["total_pct"]).abs()

    duplicated = joined.index.duplicated(keep=False)
    duplicates = joined[duplicated]
    best = joined.sort_values("abs_diff").groupby(level=0).head(1).sort_index()

    span = pd.date_range(official.index.min(), official.index.max())
    return {
        "rows": len(official),
        "unique_days": int(official.index.nunique()),
        "missing_days": [d.date().isoformat() for d in span.difference(official.index)],
        "duplicated_dates": [
            {
                "date": d.date().isoformat(),
                "official_pct": float(r.official_pct),
                "computed_pct": round(float(r.total_pct), 2),
            }
            for d, r in duplicates.iterrows()
        ],
        "days_compared": len(best),
        "correlation": float(best["official_pct"].corr(best["total_pct"])),
        "mean_abs_diff": float(best["abs_diff"].mean()),
        "days_over_half_point": int((best["abs_diff"] > 0.5).sum()),
        "largest_diffs": {
            d.date().isoformat(): round(float(v), 2)
            for d, v in best["abs_diff"].nlargest(3).items()
        },
    }


def load_rain_consumption(raw_dir: Path = config.RAW_IBB) -> pd.DataFrame:
    """Daily rain measured at each dam (mm) and city consumption (m³/day).

    Columns: `rain_<Dam>_mm` for the ten dams, `consumption_m3`, `source`.
    """
    raw = pd.read_excel(raw_dir / RAIN_CONSUMPTION_FILE)
    raw = raw.dropna(axis=1, how="all")  # the file has one empty spacer column
    dates = pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0]), name="date")

    rain = raw.iloc[:, 1:-1].apply(pd.to_numeric, errors="raise")
    rain.columns = [canonical_dam(c) for c in rain.columns]
    rain = rain[list(config.DAMS)]
    rain.columns = [f"rain_{d}_mm" for d in rain.columns]

    out = rain.set_axis(dates)
    out["consumption_m3"] = pd.to_numeric(raw.iloc[:, -1], errors="raise").to_numpy()
    out["source"] = "ibb_file"
    out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("Duplicate dates in the rain and consumption file")
    return out


_MONTHS_TR = {
    "ocak": 1, "subat": 2, "mart": 3, "nisan": 4, "mayis": 5, "haziran": 6,
    "temmuz": 7, "agustos": 8, "eylul": 9, "ekim": 10, "kasim": 11, "aralik": 12,
}  # fmt: skip


def _load_monthly_transfer(path: Path) -> pd.Series:
    """One regulator's monthly file (months in rows, years in columns), in m³."""
    raw = pd.read_excel(path)
    raw = raw.rename(columns={raw.columns[0]: "month"})
    raw["month"] = raw["month"].str.strip().str.translate(_FOLD).str.lower()
    totals = raw[raw["month"] == "toplam"].iloc[0, 1:]
    months = raw[raw["month"] != "toplam"]

    values = {}
    for year in raw.columns[1:]:
        for name, value in zip(months["month"], months[year]):
            if pd.notna(value):
                values[pd.Timestamp(int(year), _MONTHS_TR[name], 1)] = float(value)
        if abs(months[year].sum() - totals[year]) > 1:
            raise ValueError(f"{path.name}: months of {year} do not add up to the Toplam row")
    return pd.Series(values).sort_index()


def _split_by_days(total: float, months: pd.DatetimeIndex) -> pd.Series:
    """Spread a period total over its months in proportion to days per month."""
    days = pd.Series(months.days_in_month, index=months, dtype="float64")
    return total * days / days.sum()


def load_transfers(raw_dir: Path = config.RAW_IBB) -> pd.DataFrame:
    """Monthly Melen and Yeşilçay transfers in m³, Jan 2014 – Dec 2023.

    Jul 2021 onwards are the published monthly values (`ibb_file`). Before
    that only annual totals (2014–2020) and one half-year total (Jan–Jun 2021)
    exist; they are spread evenly over the days of the period and marked
    `derived`. The even split keeps the annual totals exact and assumes
    nothing about seasonality that the data do not show.
    """
    annual = pd.read_csv(raw_dir / TRANSFERS_ANNUAL_FILE, encoding="utf-8-sig")
    annual.columns = ["period", "regulator", "m3"]
    annual["regulator"] = annual["regulator"].str.translate(_FOLD).str.lower()

    monthly = {
        "melen": _load_monthly_transfer(raw_dir / MELEN_MONTHLY_FILE),
        "yesilcay": _load_monthly_transfer(raw_dir / YESILCAY_MONTHLY_FILE),
    }

    frames = []
    for regulator, published in monthly.items():
        parts = []
        flags = []
        for _, row in annual[annual["regulator"] == regulator].iterrows():
            period = str(row["period"])
            year = int(period[:4])
            if "(" in period:  # "2021(Ocak-Haziran)"
                months = pd.date_range(f"{year}-01-01", f"{year}-06-01", freq="MS")
                flag = "halfyear_total_split_by_days"
            else:
                months = pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")
                flag = "annual_total_split_by_days"
            parts.append(_split_by_days(float(row["m3"]), months))
            flags.append(pd.Series(flag, index=months))
        derived = pd.concat(parts)
        if derived.index.intersection(published.index).size:
            raise ValueError("Annual and monthly transfer files overlap")
        frames.append(
            pd.DataFrame(
                {
                    f"{regulator}_m3": pd.concat([derived, published]),
                    "flag": pd.concat([pd.concat(flags), pd.Series("", index=published.index)]),
                }
            )
        )

    melen, yesilcay = frames
    if not melen["flag"].equals(yesilcay["flag"]):
        raise ValueError("Melen and Yeşilçay files cover different periods")
    out = pd.DataFrame(
        {
            "melen_m3": melen["melen_m3"],
            "yesilcay_m3": yesilcay["yesilcay_m3"],
        }
    ).sort_index()
    out["transfer_m3"] = out["melen_m3"] + out["yesilcay_m3"]
    out["source"] = np.where(melen["flag"].sort_index() == "", "ibb_file", "derived")
    out["flag"] = melen["flag"].sort_index()
    out.index.name = "month"
    return out
