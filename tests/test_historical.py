"""The historical pipeline must reproduce the numbers published in assignment 1."""

import pandas as pd
import pytest

from reservoir import config, stats
from reservoir.clean import build, ibb, weather

needs_raw = pytest.mark.skipif(
    not (config.RAW_IBB / ibb.OCCUPANCY_FILE).exists(),
    reason="İBB XLSX files are not in git; drop them into data/raw/ibb/",
)


@pytest.fixture(scope="module")
def historical() -> build.Historical:
    return build.load_historical()


def test_dam_names_from_every_raw_spelling():
    assert ibb.canonical_dam("Büyükçekmece") == "Buyukcekmece"
    assert ibb.canonical_dam("B.çekmece") == "Buyukcekmece"
    assert ibb.canonical_dam("Papuçdere") == "Pabucdere"
    assert ibb.canonical_dam("ıstırancalar") == "Istrancalar"
    assert ibb.canonical_dam("Darlik") == "Darlik"
    with pytest.raises(KeyError):
        ibb.canonical_dam("Toplam")


def test_seasonal_cycle_ignores_leap_day():
    days = pd.date_range("2003-01-01", "2004-12-31")
    cycle = stats.seasonal_cycle(pd.Series(1.0, index=days))
    assert list(cycle.index) == list(range(1, 366))


def test_below_threshold_spells_are_unbroken_runs():
    days = pd.date_range("2020-01-01", periods=6)
    total = pd.Series([40, 29, 28, 35, 20, 31], index=days, dtype="float64")
    spells = stats.below_threshold_spells(total)
    assert list(spells["days"]) == [2, 1]
    assert list(spells["start"]) == ["2020-01-02", "2020-01-05"]


@needs_raw
def test_capacity_file_matches_config():
    assert ibb.load_capacity().to_dict() == config.CAPACITY_PERIODS[0].m3


@needs_raw
def test_storage_table_is_complete_and_flagged(historical):
    storage = historical.storage
    assert storage.index.is_monotonic_increasing and not storage.index.has_duplicates
    assert set(storage["source"]) <= set(config.SOURCES)
    assert not storage.isna().any().any()
    per_dam = storage[[f"{d}_pct" for d in config.DAMS]]
    assert per_dam.min().min() >= 0 and per_dam.max().max() <= 100.0001
    replaced = storage[storage["flag"] == "corrupt_row_replaced"]
    assert list(replaced["source"]) == ["interpolated"]


@needs_raw
def test_transfers_keep_published_totals(historical):
    transfers = historical.transfers
    assert set(transfers["source"]) == {"ibb_file", "derived"}
    year_2014 = transfers.loc["2014", "melen_m3"].sum()
    assert year_2014 == pytest.approx(375_018_558)
    assert (transfers.loc["2021-07":, "source"] == "ibb_file").all()
    assert (transfers.loc[:"2021-06", "source"] == "derived").all()


@needs_raw
def test_weather_has_both_sides_without_gaps(historical):
    w = historical.weather
    for point in config.WEATHER_POINTS:
        for variable in weather.VARIABLES:
            assert not w[f"{variable}_{point.side}"].isna().any()
    assert len(pd.date_range(w.index.min(), w.index.max()).difference(w.index)) == 0


@needs_raw
def test_every_published_number_is_reproduced(historical):
    table = build.verification_table(historical)
    failed = table[~table["match"]]
    assert failed.empty, failed.to_string()
