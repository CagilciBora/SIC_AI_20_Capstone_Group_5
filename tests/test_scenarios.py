import numpy as np
import pandas as pd
import pytest

from reservoir import config, features, scenarios

needs_data = pytest.mark.skipif(
    not (config.PROCESSED / "weather_daily.parquet").exists(), reason="processed tables not built"
)


@needs_data
def test_esp_uses_only_the_past_and_matches_the_record():
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    origin = pd.Timestamp("2022-08-01")
    arrays, years = scenarios.esp_weather(origin, weather)
    assert years[0] == 2000 and years[-1] == 2021
    rain = arrays["precip_mm_european"]
    assert rain.shape == (len(years), 179)
    # Scenario "2021": day origin + 1 carries the rain of 2 August 2021.
    assert rain[-1, 90] == weather.loc["2021-08-02", "precip_mm_european"]
    assert rain[-1, 89] == weather.loc["2022-08-01", "precip_mm_european"]

    # If the future had repeated 2021 exactly, the scenario features would be
    # the ones computed from such a record. Check against the pandas route.
    columns = ["rain_30d_european", "rain_minus_et0_90d_anatolian", "doy_sin"]
    paths = scenarios.driver_paths(origin, arrays, columns)
    assert paths.shape == (len(years), 90, 3)
    stitched = pd.concat([weather.loc[:origin], weather.loc["2021-08-02":"2021-10-29"]])
    stitched.index = pd.date_range(end=origin + pd.Timedelta(days=89), periods=len(stitched))
    expected = features.weather_features(stitched)["rain_30d_european"].loc[origin:]
    np.testing.assert_allclose(paths[-1, :, 0], expected.to_numpy())
    # Step 0 starts on the origin day and sees only observed weather.
    assert np.allclose(paths[:, 0, 0], paths[0, 0, 0])


def test_withdrawal_offset_is_the_water_balance():
    # 1 million m³ less consumed per day, capacity 868.683 million m³.
    assert scenarios.withdrawal_offset(-1.0, 0.0, 868_683_000) == pytest.approx(0.11512, abs=1e-5)
    # More transfer and more consumption of the same size cancel.
    assert scenarios.withdrawal_offset(0.5, 0.5, 868_683_000) == 0.0


def test_model_error_is_drawn_from_the_same_season():
    from reservoir import hindcast

    starts = pd.DatetimeIndex(["2015-01-10", "2015-07-10"])
    errors = np.stack([np.full(90, 2.0), np.full(90, -50.0)])
    paths = np.full((3, 90), 60.0)
    widened = hindcast.add_model_error(
        paths, pd.Timestamp("2022-01-20"), (starts, errors), np.random.default_rng(0), draws=4
    )
    assert widened.shape == (12, 90)
    assert np.all(widened == 58.0)  # only the January track is eligible


def test_live_weather_takes_each_day_from_the_right_source():
    folder = config.RAW_OPEN_METEO / "forecasts" / "2026-12-19"
    if not (folder / "ensemble_european.json").exists() or not (config.PROCESSED / "forecast_archive_daily.parquet").exists():
        pytest.skip("saved forecasts of 2026-12-19 not present")
    weather = pd.read_parquet(config.PROCESSED / "weather_daily.parquet")
    archive = pd.read_parquet(config.PROCESSED / "forecast_archive_daily.parquet")
    origin = pd.Timestamp("2026-12-18")
    known, filled = scenarios.known_weather(weather, archive, origin)
    assert filled > 0 and known.index[-1] == origin
    arrays, sources = scenarios.live_weather(origin, known, weather, folder, np.random.default_rng(0), 20)
    assert arrays["precip_mm_european"].shape == (20, 179)
    kinds = sources["weather_source"].tolist()
    assert kinds[0] == "ensemble" and kinds[-1] == "esp" and "ec46" in kinds
    # The first future day must be one of the 51 ensemble values for 19 December.
    _, members = scenarios.read_members(folder, "ensemble")
    assert set(arrays["precip_mm_european"][:, 90]) <= set(members["precip_mm_european"][:, 0])


def test_widen_keeps_the_median_and_stretches_late_days_more():
    from reservoir import hindcast

    paths = np.tile(np.array([[40.0], [50.0], [60.0]]), (1, 90))
    wide = hindcast.widen(paths, growth=0.2)
    assert np.allclose(np.median(wide, axis=0), 50.0)
    assert np.isclose(wide[2, -1], 62.0) and wide[2, 0] < wide[2, -1]
