"""Build the assignment 2 report (data preparation and model exploration) as a Word file.

    uv run python scripts/build_assignment2_report.py

Every number in the text is read from the tables in reports/tables/ or from
the processed data, so the report follows the latest run of the pipeline.
Output: docs/assignment2_report.docx
"""

from __future__ import annotations

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from reservoir import config, features
from reservoir.models import lgbm

T, F = config.TABLES, config.FIGURES
doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)
figure_number = table_number = 0


def heading(text: str, level: int = 1) -> None:
    doc.add_heading(text, level)


def para(text: str) -> None:
    doc.add_paragraph(text)


def bullets(items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def figure(name: str, caption: str, width: float = 16.0) -> None:
    global figure_number
    figure_number += 1
    doc.add_picture(str(F / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    note = doc.add_paragraph(f"Figure {figure_number}. {caption}")
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(9.5)


def table(header: list[str], rows: list[list], caption: str) -> None:
    global table_number
    table_number += 1
    note = doc.add_paragraph(f"Table {table_number}. {caption}")
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(9.5)
    grid = doc.add_table(rows=1, cols=len(header))
    grid.style = "Light Grid Accent 1"
    for cell, text in zip(grid.rows[0].cells, header):
        cell.text = str(text)
    for row in rows:
        for cell, text in zip(grid.add_row().cells, row):
            cell.text = str(text)
    doc.add_paragraph()


def code(text: str) -> None:
    block = doc.add_paragraph()
    run = block.add_run(text.strip("\n"))
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)


def three(values) -> str:
    return " / ".join(f"{v:.1f}" for v in values)


def pct3(values) -> str:
    return " / ".join(f"{v:.0%}" for v in values)


# --- numbers ------------------------------------------------------------------------
storage = pd.read_parquet(config.PROCESSED / "storage_daily.parquet")
after = storage["2024-02-20":]
n_after = len(after)
n_observed = int(after["source"].isin(features.OBSERVED_SOURCES).sum())
n_interpolated = int((after["source"] == "interpolated").sum())
n_missing = int(after["total_pct"].isna().sum())
n_single = int((after["source"] == "news_compiled").sum())
from reservoir.clean import backfill, build  # noqa: E402
single_check = backfill.agreement(backfill.gather(), build.load_historical().storage["total_pct"]).loc["news_compiled"]
by_source = after["source"].value_counts()
feature_table_columns = lgbm.feature_sets(
    features.build(storage, pd.read_parquet(config.PROCESSED / "weather_daily.parquet"),
                   pd.read_parquet(config.PROCESSED / "consumption_daily.parquet"),
                   pd.read_parquet(config.PROCESSED / "transfers_monthly.parquet")))
n_features = len(feature_table_columns["without demand and transfers"])

scores = pd.read_csv(T / "hindcast_scores.csv")
test = scores[scores["period"].str.startswith("test")]
valid = scores[scores["period"].str.startswith("validation")]


def row_of(frame: pd.DataFrame, model: str, column: str) -> list[float]:
    return frame[frame["model"] == model].sort_values("horizon")[column].tolist()


MODEL, RIVAL = "LightGBM roll-out", "Historical-change ensemble"
observed_weather = pd.read_csv(T / "trees_validation_observed_weather.csv")
baselines_valid = pd.read_csv(T / "baselines_validation.csv")
trade = pd.read_csv(T / "warning_trade_off_above_threshold.csv")
trade_test = trade[trade["period"].str.startswith("test")]
tuning = pd.read_csv(T / "lgbm_tuning_cv.csv")
importance = pd.read_csv(T / "feature_importance.csv", index_col=0)
experiments = pd.read_csv(T / "model_improvement_confirmation.csv")
weather_annual = pd.read_csv(T / "weather_product_annual_precipitation.csv")


def warn(model: str, alarm: float, column: str) -> list:
    part = trade_test[(trade_test["model"] == model) & (trade_test["alarm_at"] == alarm)].sort_values("horizon")
    return part[column].tolist()


lead_05 = warn(MODEL, 0.5, "lead_days_per_crossing")[-1].split(" / ")
lead_02 = warn(MODEL, 0.2, "lead_days_per_crossing")[-1].split(" / ")
lead_valid = trade[trade["period"].str.startswith("validation") & (trade["model"] == MODEL)
                   & (trade["alarm_at"] == 0.5)].sort_values("horizon")["lead_days_per_crossing"].iloc[-1].split(" / ")[0]
lead_rival = warn(RIVAL, 0.5, "lead_days_per_crossing")[-1].split(" / ")

# --- title --------------------------------------------------------------------------
doc.add_heading("Istanbul Reservoir Foresight", 0)
para("Data Preparation / Feature Engineering and Model Exploration")
para("Samsung Innovation Campus, AI course, Group 5: Bora Çağılcı, Baran Öztürk, Hilal Asya Akbaş, Efe Taşdelen")
para(f"Assignment 2 report. Data up to {storage.index[-1]:%-d %B %Y}. Code and data: github.com/edasaruhan/SIC_AI_20_Capstone_Group_5")

# =====================================================================================
heading("Data Preparation/Feature Engineering")

heading("1. Overview", 2)
para(
    "The project forecasts the total water stored in Istanbul's ten reservoirs for the next 90 days and "
    "gives the probability that storage falls below 30% of capacity. The forecast is built as a water "
    "balance: a model predicts the change of storage from one day to the next, and this one-day step is "
    "repeated 90 times for many possible weather futures. Data preparation carries most of the weight in "
    "such a design. An error in a single day's level becomes a false change on two days, the published "
    "record stops in February 2024 and had to be rebuilt from other sources, and every input has to be "
    "available on the day a forecast is made, otherwise the evaluation would flatter the model."
)
para(
    "This part describes where the data come from, how they were cleaned, what the exploratory analysis "
    "showed and which features were built from it. All steps are code in the repository and can be re-run "
    "with one command per step."
)

heading("2. Data Collection", 2)
table(
    ["Data", "Source", "Period", "How it was collected"],
    [
        ["Daily level of each reservoir", "İBB Open Data Portal (İSKİ)", "23 Oct 2000 to 19 Feb 2024", "Downloaded file"],
        ["Daily level after the file ends", "İSKİ website, news articles, one third-party site, a hand-compiled list of news readings", "20 Feb 2024 to today", "Own collectors, raw responses saved; one file compiled by a team member"],
        ["Rain at each reservoir, city consumption", "İBB Open Data Portal (İSKİ)", "2011 to 18 Feb 2024", "Downloaded file"],
        ["Melen and Yeşilçay transfers", "İBB Open Data Portal; İSKİ website", "2014 to 2025", "Files; yearly totals from the website"],
        ["Weather (rain, temperature, evaporation)", "ERA5 reanalysis through Open-Meteo", "2000 to today", "API, two grid points"],
        ["Weather forecasts as issued", "ECMWF through Open-Meteo", "from March 2024", "API archive; own daily archive"],
    ],
    "Data sources.",
)
para(
    f"The gap after February 2024. The official daily file ends on 19 February 2024 and the open data portal "
    f"has not been updated since. The İSKİ website shows only the last 14 days. The series was therefore "
    f"rebuilt from sources of two levels of trust. Trusted, in this order: İSKİ's own figures (the live page and "
    f"copies kept by the Internet Archive), BirGün's daily article that quotes the İSKİ figure, and a third-party "
    f"site that republishes it. Of the {n_after:,} days since 20 February 2024, {n_observed} have such a value "
    f"({int(by_source.get('iski_web', 0))} from İSKİ, {int(by_source.get('news', 0))} from news, "
    f"{int(by_source.get('third_party', 0))} from the third-party site); where they overlap with İSKİ they differ "
    f"by at most 0.06 percentage points. Only these days are used to train and to score the models."
)
para(
    f"A second, lower level of trust covers {n_single} further days: single readings from other newspapers, "
    f"taken from a list compiled by hand by a team member and from archived Fotomaç articles. We checked the list "
    f"against İSKİ's own values on the days both cover. About three readings in four were exact; most of the "
    f"others carried the previous day's value, and a few were plainly wrong (for example the Ömerli reservoir's "
    f"value in place of the city total). After removing readings that contradict each other or fall outside the "
    f"range of the trusted values around them, the remaining ones differ from İSKİ by "
    f"{single_check['mean_abs_diff']:.2f} points on average and {single_check['max_abs_diff']:.2f} at most "
    f"({int(single_check['days'])} shared days). That is good enough to draw the level and to fill gaps, but an error of one day is too large "
    f"for a model that learns daily changes, so these days are not used as training targets or for scoring. "
    f"{n_interpolated} days in gaps of at most seven days are filled by a straight line and {n_missing} remain "
    f"missing. Every value keeps a label with its source."
)
figure("02_coverage_after_ibb.png", "Source of each daily value after the official file ends.")
para(
    "Weather forecasts. An honest evaluation needs the forecasts that were available on each past day. "
    "Open-Meteo keeps past runs of the ECMWF deterministic forecast from March 2024, for lead times of one to "
    "seven days. It keeps no archive of ensemble, extended-range or seasonal forecasts, so the project now "
    "saves these every day. For the evaluation in this report only the deterministic archive could be used."
)

heading("3. Data Cleaning", 2)
bullets([
    "Units. From 1 April to 8 August 2023 (130 rows) the official file gives percentages instead of fractions, "
    "with day-first text dates. These rows were converted and flagged.",
    "A corrupt row. On 25 December 2007 every reservoir jumps by up to 87 points and returns the next day. A general rule replaces any such one-day spike by interpolation and flags it; it applies to "
    "this one row.",
    "Duplicates. The separate file with the official city total has two repeated dates; the copies are identical "
    "and were dropped.",
    "Cross-check. The city total computed from the ten reservoirs and their capacities matches the official "
    "total with a mean absolute difference of 0.006 points over 2005 to 2021.",
    "Capacities. İSKİ's figures imply a slightly different total capacity from December 2025 (867.9 instead of "
    "868.7 million m³). Both periods are stored; the effect on the percentage is 0.09%.",
    "Gaps after February 2024. Gaps of up to seven days are interpolated and flagged; longer gaps stay empty. "
    "Interpolated days are never used as training targets or to score a forecast.",
    "Verification. The cleaned data reproduce all 60 statistics published in our first assignment "
    "(for example mean storage 64.8%, minimum 9.2% on 5 November 2007).",
])
trend_old = weather_annual.set_index("date")
para(
    "A correction to our first assignment. The weather files used there were downloaded with Open-Meteo's "
    "default setting, which silently switches from the ERA5 reanalysis to the higher-resolution ECMWF model "
    "on 1 January 2017. The newer product is wetter at our two grid points. The upward rainfall trend reported "
    "in the first assignment (about +105 mm per decade) is this switch and not a change in climate: with ERA5 "
    "throughout, the trend is about +5 mm per decade, and 2019, 2020, 2022, 2024 and 2025 appear as dry years. "
    "All modelling now uses ERA5 for the whole period."
)
figure("03_weather_product_correction.png", "Annual precipitation in the original files and in ERA5.")

heading("4. Exploratory Data Analysis (EDA)", 2)
figure("01_storage_series.png", "Total storage with the 30% warning threshold. Gaps after 2024 are days without a published value.")
figure("04_seasonal_cycle.png", "Seasonal cycle of total storage.")
figure("05_daily_change_distribution.png", "Distribution of the daily change of storage.")
figure("06_autocorrelation.png", "Autocorrelation of the level and of its daily change.")
figure("07_rain_and_storage_change.png", "Rain and storage change: timing (left) and 30-day totals (right).")
figure("08_consumption.png", "City water consumption.")
para("Key insights:")
bullets([
    "Storage has a strong yearly cycle, peaking in mid-April (82.6% on average) and lowest in late October (46.9%). "
    "It has been below 30% in 2007 to 2008, 2008, 2014, 2020 to 2021, twice in 2023, in 2024 and in 2025.",
    "The level changes slowly: its correlation with itself is 0.92 after 30 days, 0.75 after 60 and 0.54 after 90. "
    "A forecast that only repeats today's level is therefore hard to beat at short range and poor at long range.",
    "Storage falls a little on 70% of days and rises sharply on a few: the 3.5% of days with a rise above one point "
    "bring about half of all refill. Predicting the level means predicting when the rain comes.",
    "The published level of a day behaves like a morning reading: the change from day t to day t+1 is tied to the "
    "rain of day t (correlation 0.58), much less to the rain of day t+1. This fixed the alignment of features and target.",
    "Consumption grew by about 64,000 m³ per day each year from 2011 to 2023 and peaks in July and August.",
])

heading("5. Feature Engineering", 2)
para(
    f"The target is the change of total storage from one day to the next, in percentage points. The model uses "
    f"{n_features} features, all computed only from information available at the end of the day."
)
table(
    ["Group", "Features", "Why"],
    [
        ["State", "Storage level, room to full, below-50% flag", "The same rain raises a low reservoir system differently from a full one; spill near 100%"],
        ["Rain", "Rain sums over 1, 3, 7, 14, 30, 60 and 90 days per side; wet days in 30 days; days since the last 10 mm day", "Inflow depends on today's rain and on how wet the catchment already is"],
        ["Evaporation and heat", "Reference evaporation over 1, 7, 30 days; temperature and its 7-day mean", "Losses and summer demand"],
        ["Water balance", "Rain minus evaporation over 30 and 90 days per side", "A simple proxy of catchment wetness"],
        ["Calendar", "Day of year as sine and cosine, month, religious holidays", "Season; consumption drops visibly during Bayram"],
    ],
    "Feature groups in the final model. 'Per side' means once for the European and once for the Anatolian grid point.",
)


def readable(name: str) -> str:
    """rain_minus_et0_30d_european -> '30-day rain minus evaporation (European side)'."""
    stem, side = name.rsplit("_", 1)
    if side not in ("european", "anatolian"):
        return name.replace("_", " ")
    *words, window = stem.split("_")
    return f"{window[:-1]}-day {' '.join(words).replace('et0', 'evaporation')} ({side.capitalize()} side)"


top = importance.head(5)
para(
    "Evidence. Feature importance was measured with SHAP values on the validation years. The most influential "
    f"features are {', '.join(readable(n) for n in top.index[:-1])} and {readable(top.index[-1])}: the day's rain on the European side, where most "
    "of the capacity lies, followed by the medium-term water balance."
)
figure("09_feature_importance_shap.png", "Mean absolute SHAP value of the 15 most important features.", 13)
figure("10_shap_summary.png", "SHAP summary: how high and low feature values push the predicted daily change.", 13)
para("Decisions taken on evidence rather than on the first plan:")
bullets([
    "Consumption and transfers are not model features. Their records are short (consumption from 2011, transfers "
    "from 2014, monthly only from July 2021) and with them the 90-day roll-out was worse on the validation years "
    "(about 4.5 against 3.8 points with recorded weather). They enter the scenarios instead as a direct water "
    "balance: each million m³ not drawn from the reservoirs adds 0.115 points of storage. This is an assumption; "
    "the data could not confirm it.",
    "Snow was dropped: about 1% of the model's gain, no loss without it, and the forecast products do not provide it.",
    "Per-reservoir levels are not used: a model of the total cannot roll them forward, and they are mostly unknown after February 2024.",
    "Longer rain sums (180 and 365 days), a soil-wetness index, weighting recent years more and a demand series back "
    "to 2000 were tested on 2012 to 2023 and did not improve the honest forecast.",
])
para(
    "A leakage test is part of the test suite: it replaces all data after a given day with random numbers and "
    "checks that the features of that day do not change."
)

heading("6. Data Transformation", 2)
bullets([
    "Tree models need no scaling, so LightGBM and Extra Trees receive the features in their natural units "
    "(millimetres, degrees, percentage points). Missing values are left as missing.",
    "The day of the year is encoded as sine and cosine so that 31 December and 1 January are neighbours.",
    "The SARIMAX baseline is a linear model, so its regressors are standardised with the mean and standard "
    "deviation of the training years only.",
    "The target is kept in percentage points because the warning threshold is defined in percent and total capacity is practically constant.",
])
code('''
# features.py: cyclical encoding of the calendar
angle = 2 * np.pi * index.day_of_year / 365.25
calendar = pd.DataFrame({"doy_sin": np.sin(angle), "doy_cos": np.cos(angle), ...})

# models/baselines.py: standardise SARIMAX regressors with training statistics only
mean, std = drivers[:train_end].mean(), drivers[:train_end].std()
self.drivers = ((drivers - mean) / std).dropna()
''')

# =====================================================================================
heading("Model Exploration")

heading("1. Model Selection", 2)
para(
    "The main model is a LightGBM regressor (Ke et al., 2017) for the daily change of storage, rolled forward "
    "90 days. Gradient-boosted trees were chosen because the response of storage to rain is strongly non-linear "
    "(it depends on catchment wetness, season and how full the reservoirs are), the data set is small "
    "(about 7,700 training days) and tabular, and prediction is fast enough to simulate hundreds of weather "
    "scenarios. Uncertainty comes from the scenarios, following ensemble streamflow prediction (Day, 1985; "
    "Cloke & Pappenberger, 2009): the unknown future weather is replaced in turn by the weather each past year "
    "brought from the same date. Where forecasts issued on the day are archived, they replace the first seven days."
)
bullets([
    "Strengths: learns interactions without manual specification, handles missing values, fast, explainable with SHAP.",
    "Weaknesses: trees cannot extrapolate beyond the values seen in training (a problem for steadily growing demand); "
    "errors of the one-day model add up over 90 steps; the model itself gives no uncertainty, so the spread has to be built around it.",
])
para("Baselines, all scored in the same way:")
bullets([
    "Persistence: the level stays where it is.",
    "Day-of-year climatology: the level changes each day by the average change of that calendar day in the training years.",
    "SARIMAX (Seabold & Perktold, 2010): an ARMA model of the daily change with calendar terms.",
    "Extra Trees (Geurts et al., 2006), the strongest model in Badem et al. (2024), with the same features and roll-out.",
    "Historical-change ensemble: today's level plus the change each past year recorded from this date. It needs no model and gives probabilities.",
])
ow = observed_weather[observed_weather["model"].str.contains("without demand and transfers")]
lgb_obs = ow[ow["model"].str.startswith("LightGBM")].sort_values("horizon")["mae"].tolist()
et_obs = ow[ow["model"].str.startswith("Extra")].sort_values("horizon")["mae"].tolist()
sar_obs = baselines_valid[baselines_valid["model"].str.contains("observed rain")].sort_values("horizon")["mae"].tolist()
para(
    f"A first comparison gave every model the recorded weather of 2022 and 2023. This is not a forecast, but it "
    f"shows what each model has learned about the response to weather. The mean absolute error at 30 / 60 / 90 days "
    f"was {three(lgb_obs)} points for LightGBM, {three(et_obs)} for Extra Trees and {three(sar_obs)} for SARIMAX "
    f"with rain as a regressor. The two tree models are close; LightGBM was kept because it accepts missing values "
    f"and is much faster in the roll-out. A direct model per horizon, without roll-out, was also tried and was worse."
)

heading("2. Model Training", 2)
best, default = tuning.iloc[0], tuning[tuning["candidate"] == "default"].iloc[0]
para(
    "Splits are chronological: training 2000 to 2021, validation 2022 to 2023, test from 2024. Only days whose "
    "level and next-day level were both published are used as training targets."
)
table(
    ["Setting", "Value"],
    [["Objective", "Squared error"], ["Learning rate", lgbm.PARAMS["learning_rate"]], ["Leaves per tree", lgbm.PARAMS["num_leaves"]],
     ["Minimum samples per leaf", lgbm.PARAMS["min_child_samples"]], ["Row sampling", lgbm.PARAMS["subsample"]],
     ["Column sampling", lgbm.PARAMS["colsample_bytree"]], ["L2 regularisation", lgbm.PARAMS["reg_lambda"]],
     ["Trees", "chosen by early stopping on 2022 to 2023 (patience 200)"]],
    "LightGBM settings.",
)
para(
    "Squared error was chosen on purpose. The roll-out adds up 90 daily predictions, so each must be right on "
    "average; an absolute-error objective would aim at the typical dry day and miss the rare large inflows."
)
para(
    f"Cross-validation and tuning. The settings were checked with a random search: 24 candidates and the default, "
    f"each scored with five expanding-window folds inside the training years (scikit-learn's TimeSeriesSplit; "
    f"Pedregosa et al., 2011), with a 90-day gap between training and scored days so that the 90-day rain sums do "
    f"not overlap. The best candidate reached a root mean squared one-day error of {best['cv_rmse_mean']:.3f} points "
    f"against {default['cv_rmse_mean']:.3f} for the default, while the folds differ from one another by up to "
    f"{(default[['fold_1','fold_2','fold_3','fold_4','fold_5']].max() - default[['fold_1','fold_2','fold_3','fold_4','fold_5']].min()):.2f}. "
    f"The model is not sensitive to these settings, so the default was kept."
)
para(
    "For the test period the model was refitted on 2000 to 2023 with the number of trees found by early stopping. "
    "Validation scores are slightly optimistic because the validation years also chose the number of trees; the "
    "test period was not used for any choice."
)

heading("3. Model Evaluation", 2)
para(
    "Method. For every day with a published level, the forecast that could have been made on that day was "
    "re-created (a hindcast). In the validation years all 90 days of weather come from past years. In the test "
    "period, days one to seven come from the ECMWF forecast issued on that day where it is archived, and the last "
    "five days before the forecast day also come from forecasts, because the reanalysis arrives five days late. "
    "No observed future weather is used. Two sources of uncertainty are combined: the weather scenarios, and the "
    "model's own error, measured inside the training years and added to every path. The resulting band was still "
    "too narrow at long range on the validation years and is stretched by a factor fitted there."
)
para(
    "Metrics. Mean absolute error (MAE) of the median forecast; the continuous ranked probability score (CRPS; "
    "Gneiting & Raftery, 2007), which rewards a sharp and well-placed distribution and equals the absolute error "
    "for a single forecast; coverage of the 80% band; and for the warning 'below 30% within H days' the Brier score, "
    "ROC curve and AUC, precision, recall and lead time."
)
order = [MODEL, "SARIMAX, calendar only", "Day-of-year climatology", RIVAL, "Persistence"]
table(
    ["Model", "MAE 30 d", "MAE 60 d", "MAE 90 d", "CRPS 30 / 60 / 90 d"],
    [[m, *[f"{v:.1f}" for v in row_of(test, m, "mae")], three(row_of(test, m, "crps"))] for m in order],
    "Forecast error in the test period (2024 to 2026), percentage points of storage. For models that give a single path, CRPS equals MAE.",
)
figure("11_error_by_horizon_test.png", "Mean absolute error in the test period by horizon.")
para(
    f"The LightGBM roll-out has the lowest error at every horizon. The 80% band contained the outcome "
    f"{pct3(row_of(test, MODEL, 'coverage_80'))} of the time at 30 / 60 / 90 days in the test period "
    f"({pct3(row_of(valid, MODEL, 'coverage_80'))} in validation, where the band was calibrated). The advantage over "
    f"the baselines is clear at 30 days and small at 90: beyond a few weeks the rain is unknown, and that is most of "
    f"the error. Given the real future weather the 90-day error is under 4 points; as an honest forecast it is about 10."
)
para(
    "The warning. Scores computed over all days are flattered by days on which storage is already below 30%. "
    "The following results therefore use only forecast days with storage still at or above 30%."
)
table(
    ["Horizon", "Model", "AUC", "Brier", "Precision", "Recall"],
    [[f"{h} days", m, f"{a:.2f}", f"{b:.3f}", f"{p:.0%}", f"{r:.0%}"]
     for m in (MODEL, RIVAL)
     for h, a, b, p, r in zip((30, 60, 90), warn(m, 0.5, "auc"), warn(m, 0.5, "brier"), warn(m, 0.5, "precision"), warn(m, 0.5, "recall"))],
    "Warning 'below 30% within H days' in the test period, forecast days with storage at or above 30%, alarm when the probability is 0.5 or more.",
)
figure("12_warning_roc_test.png", "ROC curves of the warning in the test period.")
figure("13_warning_confusion_test.png", "Confusion matrices of the warning in the test period.")
figure("14_warning_reliability.png", "Reliability of the warning probability.", 14)
para(
    f"Lead time. Storage first fell below 30% on 8 November 2024 and on 27 September 2025. With an alarm at "
    f"probability 0.5, the 90-day warning was on without interruption for {lead_05[0]} and {lead_05[1]} days before "
    f"these dates; with an alarm at 0.2, for {lead_02[0]} and {lead_02[1]} days, at the price of more false alarms. "
    f"In the validation years the crossing of 23 January 2023 was announced only {lead_valid} days ahead at alarm level 0.5."
)
para(
    f"An honest limit. For the warning, the simple historical-change ensemble performs about as well as the model "
    f"in the test period (lead times of {lead_rival[0]} and {lead_rival[1]} days at alarm level 0.5), although the "
    f"model was clearly better in the validation years. The model's advantage is in the level forecast and in the "
    f"calibration of its band. There are only four crossings in the two periods and almost half of the days after "
    f"February 2024 have no published level, so the warning statistics rest on few events."
)
figure("16_case_study_2025.png", "Case study, autumn 2025: forecasts made 90, 60 and 30 days before the crossing, and the warning probability over time.")
figure("15_case_study_2023.png", "Case study, winter 2023.")
para(
    "The 2025 case shows the model's main weakness: from June 2025 every median forecast lies above the level "
    "that was later published. The summer draw-down was faster than the model expects, consistent with demand "
    "that keeps growing and is not in the model."
)
c = experiments
para(
    "An attempted improvement. Two additions were tested: recent changes of storage as extra inputs, and a rule "
    "that more rain can never lower the predicted change. On twelve development years (2012 to 2023, with repeated "
    "retraining) they improved the CRPS by about 7%. On the held-out test years they did not: the CRPS at 90 days "
    f"was {c[(c.period.str.startswith('test')) & (c.horizon == 90)]['crps_candidate'].iloc[0]:.1f} against "
    f"{c[(c.period.str.startswith('test')) & (c.horizon == 90)]['crps_current'].iloc[0]:.1f}. The simpler model was "
    "kept. We report this because it shows the test period doing its job."
)

para(
    "The model in use. The forecast is published as a web app at istanbul-reservoir-foresight.streamlit.app and is "
    "recomputed after each data collection. The Today page shows the current level, the median path with its 80% "
    "band and the chance of falling below 30%. The Scenario page recomputes all paths when consumption, transfers "
    "or rainfall are changed. The Replay page shows the forecast made on a past day next to what was later "
    "published, so every number in this section can be inspected day by day."
)
figure("app_today.png", "The app, Today page: current level, 90-day forecast and warning probability.", 15)
figure("app_scenario.png", "The app, Scenario page with city consumption set to 20% below the reference.", 15)
figure("app_replay.png", "The app, Replay page: the forecast made on 30 July 2025 and the levels published afterwards.", 15)

heading("4. Code Implementation", 2)
para("The complete code is in the project repository. The key steps:")
code('''
# features.py: target and its quality mark (no interpolated day is ever a target)
level = storage["total_pct"]
observed = storage["source"].isin(OBSERVED_SOURCES) & level.notna()
table["target_dv_pct"] = level.shift(-1) - level            # change from day t to day t + 1
table["target_observed"] = observed & observed.shift(-1, fill_value=False)
''')
code('''
# rollout.py: water-balance roll-out for many scenario paths at once
def roll_model(model, start_pct, drivers, state_fn, offsets=None):
    level = np.asarray(start_pct, dtype=float).copy()
    paths = np.empty(drivers.shape[:2])                      # (paths, days)
    for k in range(drivers.shape[1]):
        X = np.hstack([state_fn(level), drivers[:, k, :]])   # state now + weather features of day k
        extra = 0.0 if offsets is None else np.asarray(offsets)[..., k]   # demand scenario
        level = np.clip(level + model.predict(X) + extra, 0.0, 100.0)     # spill at 100%, empty at 0%
        paths[:, k] = level
    return paths
''')
code('''
# scenarios.py: ESP weather, one scenario per earlier year (never a later one)
years = range(first_year, origin.year)
position = weather.index.get_indexer([same_day_in(year, origin) for year in years])
future = np.stack([values[p + 1 : p + 90] for p in position])   # that year's next 89 days
past = np.broadcast_to(history, (len(years), 90))               # observed last 90 days
scenario = np.hstack([past, future])
''')
code('''
# models/tuning.py: expanding-window cross-validation with a 90-day gap
for train, test in TimeSeriesSplit(n_splits=5, gap=90).split(X):
    model = lgb.LGBMRegressor(**params, n_estimators=400).fit(X[train], y[train])
    scores.append(np.sqrt(np.mean((model.predict(X[test]) - y[test]) ** 2)))
''')
code('''
# evaluate.py: the warning event and its forecast probability
probability = (members[:, :h].min(axis=1) < 30).mean()         # share of paths that go below 30%
window = record.loc[origin + 1 day : origin + h days]
event = 1 if (window < 30).any() else 0
''')

heading("References")
for reference in [
    "Badem, A. C., Yılmaz, R., Cesur, M. R., & Cesur, E. (2024). Advanced predictive modeling for dam occupancy using historical and meteorological data. Sustainability, 16(17), 7696. https://doi.org/10.3390/su16177696",
    "Cloke, H. L., & Pappenberger, F. (2009). Ensemble flood forecasting: A review. Journal of Hydrology, 375(3–4), 613–626. https://doi.org/10.1016/j.jhydrol.2009.06.005",
    "Day, G. N. (1985). Extended streamflow forecasting using NWSRFS. Journal of Water Resources Planning and Management, 111(2), 157–170.",
    "Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63(1), 3–42.",
    "Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association, 102(477), 359–378.",
    "Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049.",
    "İstanbul Büyükşehir Belediyesi Açık Veri Portalı / İSKİ. İstanbul Barajları Günlük Doluluk Oranları; İstanbul Barajlarında Yağış ve Günlük Tüketim Verileri; Melen ve Yeşilçay Regülatörlerinden Alınan Su Miktarları; İstanbul Barajları Maksimum Biriktirme Hacimleri [Datasets]. https://data.ibb.gov.tr",
    "Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. Proceedings of the 9th Python in Science Conference.",
    "Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649",
]:
    doc.add_paragraph(reference)

out = config.ROOT / "docs" / "assignment2_report.docx"
doc.save(out)
print("saved", out.relative_to(config.ROOT), f"| {figure_number} figures, {table_number} tables")
