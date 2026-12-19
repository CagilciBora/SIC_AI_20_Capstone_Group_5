import numpy as np
import pandas as pd
import pytest

from reservoir import config, features

needs_data = pytest.mark.skipif(
    not (config.PROCESSED / "storage_daily.parquet").exists(),
    reason="processed tables not built",
)


def _inputs():
    read = lambda name: pd.read_parquet(config.PROCESSED / f"{name}.parquet")
    return (
        read("storage_daily"),
        read("weather_daily"),
        read("consumption_daily"),
        read("transfers_monthly"),
    )


def test_days_since_counts_from_last_event():
    event = np.array([False, True, False, False, True, False])
    assert features._days_since(event, cap=3).tolist() == [3, 0, 1, 2, 0, 1]


def test_rolling_matches_pandas_and_handles_many_paths():
    values = np.random.default_rng(1).uniform(0, 20, (3, 40))
    ours = features._rolling(values, 7)
    theirs = pd.DataFrame(values.T).rolling(7).sum().to_numpy().T
    np.testing.assert_allclose(ours, theirs, equal_nan=True)


def test_bayram_days_match_known_holidays():
    days = features.bayram_days(2023, 2024)
    assert pd.Timestamp("2023-04-21") in days  # Ramazan Bayramı 2023
    assert pd.Timestamp("2024-06-16") in days  # Kurban Bayramı 2024
    assert pd.Timestamp("2023-10-29") not in days  # Republic Day is not a Bayram


@needs_data
def test_target_is_next_day_change():
    storage, weather, consumption, transfers = _inputs()
    table = features.build(storage, weather, consumption, transfers)
    day, nxt = pd.Timestamp("2015-03-10"), pd.Timestamp("2015-03-11")
    expected = storage.loc[nxt, "total_pct"] - storage.loc[day, "total_pct"]
    assert table.loc[day, features.TARGET] == pytest.approx(expected)
    # The replaced corrupt row of 25 Dec 2007 must not count as an observation.
    assert not table.loc[pd.Timestamp("2007-12-24"), features.TARGET_OK]
    assert not table.loc[pd.Timestamp("2007-12-25"), features.TARGET_OK]


@needs_data
@pytest.mark.parametrize("day", ["2012-07-15", "2023-01-31", "2026-06-10"])
def test_no_feature_uses_the_future(day):
    """Scrambling everything after day t must leave the features of day t unchanged."""
    storage, weather, consumption, transfers = _inputs()
    day = pd.Timestamp(day)
    full = features.build(storage, weather, consumption, transfers)

    rng = np.random.default_rng(0)
    changed = []
    for frame in (storage, weather, consumption):
        frame = frame.copy()
        later = frame.index > day
        for column in frame.select_dtypes("number").columns:
            frame.loc[later, column] = rng.uniform(0, 1000, later.sum())
        changed.append(frame)
    scrambled = features.build(*changed, transfers)

    columns = [c for c in features.feature_columns(full) if c not in features.SCENARIO_INPUTS]
    pd.testing.assert_series_equal(full.loc[day, columns], scrambled.loc[day, columns])
    # And the check itself is alive: the next day's features do change.
    assert not full.loc[day + pd.Timedelta(days=1), columns].equals(
        scrambled.loc[day + pd.Timedelta(days=1), columns]
    )
