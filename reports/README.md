# Evidence for assignment 2

Everything here is produced by code. To rebuild it all, in this order:

```
uv run python -m reservoir.clean.build      # processed tables, verification and coverage reports
uv run python -m reservoir.clean.forecast_archive   # archived forecasts as issued
uv run python -m reservoir.models.baselines # baselines on 2022-2023
uv run python -m reservoir.models.lgbm      # tree models with observed weather
uv run python -m reservoir.models.tuning    # cross-validated hyperparameter search
uv run python -m reservoir.explain          # SHAP importance
uv run python -m reservoir.hindcast         # validation and test hindcast, warning scores (about 4 minutes)
uv run python -m reservoir.forecast         # today's forecast (needs today's saved weather forecasts)
uv run python -m reservoir.plots            # all figures
uv run python scripts/build_assignment2_report.py   # docs/assignment2_report_draft.docx
```

## Data preparation and feature engineering

| Report section | Evidence |
|---|---|
| 2. Data collection | `tables/storage_coverage.md`, `figures/02_coverage_after_ibb.png`, `data/README.md` |
| 3. Data cleaning | `tables/historical_verification.md` (60 of 60 published numbers reproduced), `figures/03_weather_product_correction.png` with `tables/weather_product_annual_precipitation.csv` and `tables/weather_product_vs_gauges.csv` (correction of assignment 1: the rainfall trend came from a product switch in the weather files) |
| 4. EDA | `figures/01_storage_series.png`, `04_seasonal_cycle.png`, `05_daily_change_distribution.png`, `06_autocorrelation.png`, `07_rain_and_storage_change.png`, `08_consumption.png` |
| 5. Feature engineering | `src/reservoir/features.py`, `tables/feature_importance.csv`, `figures/09_feature_importance_shap.png`, `figures/10_shap_summary.png` |
| 6. Data transformation | Cyclical day of year in `features.calendar_features`; no scaling for the trees; standardisation with training statistics in `models/baselines.Sarimax` |

## Model exploration

| Report section | Evidence |
|---|---|
| 1. Model selection | `tables/baselines_validation.csv`, `tables/trees_validation_observed_weather.csv`, `tables/esp_validation.csv` |
| 2. Model training | `models/lgbm.PARAMS`, early stopping on 2022-2023, `tables/lgbm_tuning_cv.csv` (24 random candidates, 5 expanding-window folds with a 90-day gap) |
| 3. Model evaluation | `tables/hindcast_scores.csv`, `figures/11_error_by_horizon_test.png`; warning: `tables/warning_scores.csv`, `tables/warning_trade_off_above_threshold.csv`, `tables/warning_lead_times.csv`, `tables/warning_reliability.csv`, `figures/12_warning_roc_test.png`, `13_warning_confusion_test.png`, `14_warning_reliability.png`; case studies `15_case_study_2023.png`, `16_case_study_2025.png`; `17_latest_forecast.png` |
| 4. Code implementation | `features.build`, `rollout.roll_model`, `scenarios.esp_weather`, `hindcast.run`, `evaluate.warning_table` |

Findings and their limits are recorded with dates in section 9 of `docs/project_brief.md`.
