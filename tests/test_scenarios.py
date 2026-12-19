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
