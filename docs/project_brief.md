# Project brief — Istanbul Reservoir Foresight

This is the team's permanent project brief: design, data sources, conventions and a dated status log. When something here turns out to be wrong or outdated, we correct this file and note the change in the status log.

---

## 1. What we are building

**Istanbul Reservoir Foresight** is a 90-day **probabilistic early-warning forecast** of the total storage of Istanbul's 10 drinking-water reservoirs.

- **Output, every day:**
  - the median forecast path of total storage (% of capacity) for days 1–90;
  - an 80% prediction interval;
  - the **probability that total storage falls below 30%** within the next 30/60/90 days;
  - scenario answers such as "if consumption drops 10%, how many days do we gain before the threshold?".
- **Context:** Samsung Innovation Campus (SIC) AI course capstone, SDG 6 (6.4, 6.5) and SDG 13 (13.1). Team: Bora Çağılcı (lead), Baran Öztürk, Hilal Asya Akbaş, Efe Taşdelen.
- **Why it matters:** total capacity is about 868.7 million m³, but the city used a record 1.17 billion m³ in 2025, so full reservoirs last only about 9 months. Melen and Yeşilçay transfers close the gap. Storage swings hard: it fell below 30% in 2007–08, 2014, 2020–21 and 2023, and again in late 2025. Today the public only sees a backward-looking daily percentage.

## 2. Model design (agreed by the team; changes need the team lead's approval)

1. **Water-balance roll-out.** We model the **daily change** in total stored volume, ΔV(t) = V(t+1) − V(t), and roll it forward 90 steps: V(t+1) = V(t) + ΔV̂(t). V is clipped to [0, capacity]; at 100% the excess spills.
2. **Learner:** LightGBM regressor for ΔV, using lagged and accumulated features (section 5). Inflow from rain is the hard, unmeasured term and is what the model learns. Consumption and transfers are **not** learned features (changed 2026-12-19 with Bora's approval: the records are too short, consumption from 2011 and transfers from 2014, and as features they made the roll-out worse). They enter as a direct water-balance term, see item 4.
3. **Rainfall scenarios** turn one model into a distribution:
   - days 0–16: ECMWF ensemble members;
   - days 16–46: ECMWF extended range (EC46);
   - days 46–90: ESP, i.e. the observed weather of each historical year (2000–last year) from the same calendar date;
   - optionally reweight ESP years with SEAS5.

   Each scenario gives one storage path. From the paths we compute the median, the 10th and 90th percentiles, and P(below 30%).
4. **Consumption and transfer scenarios:** the default forecast assumes the reference profile (last year's same period, or a seasonal climatology) and leaves the model's ΔV unchanged. A scenario that changes consumption or transfers (± %) is applied as a direct water-balance term on each day: every million m³ not drawn from the reservoirs, or brought in by transfer, adds 1 / capacity = 0.115 percentage points of storage.
5. **Baselines that must be beaten:** persistence (no change), day-of-year climatology of the change, SARIMAX (with exogenous rainfall), and optionally Extra Trees (strongest model in Badem et al. 2024).
6. **Honest evaluation:**
   - chronological splits only: train 2000–2021, validate 2022–2023, test 2024–present;
   - in the test period, the model is driven with the weather forecasts **as issued on each day** (archived forecasts), never with observed future rainfall;
   - if archived ensemble forecasts are not available for some period, we say so clearly and use the closest honest substitute (e.g. archived deterministic forecast plus ESP), labelled as such.
7. **Metrics:**
   - MAE and RMSE of the median at 30/60/90 days;
   - CRPS;
   - coverage and width of the 80% interval;
   - threshold warning: a binary event "storage < 30% within H days" → confusion matrix, precision/recall, ROC/AUC, reliability (calibration) diagram, Brier score, and **lead time in days** (the headline number).

   The question to answer: **how many days earlier could we have warned in 2023 and in 2025?**
8. **Explainability:** SHAP on the LightGBM model, summary and per-forecast attributions.
9. **App:** Streamlit, hosted on Streamlit Community Cloud (changed 2026-12-21 with Bora's approval: Hugging Face made Docker Spaces a paid feature), with three pages:
   - Today: current level, 90-day fan chart, threshold probability, "days of water left";
   - Scenario: consumption −20%…+10%, Melen transfer and rainfall multiplier sliders → days gained;
   - Replay: pick a past date and show the forecast made then next to what actually happened.

   Daily update via a collector (see 4.3).

## 3. What already exists (prior work, in `docs/`)

| File | What it is |
|---|---|
| `docs/proposal.docx` | Idea proposal (English) |
| `docs/project_report.pdf` | Full Turkish project report ("Baraj Bekçisi"). The design above follows it, with later corrections |
| `docs/sic_capstone_guide.pdf` | (Local only, not in git: course material.) SIC course capstone guide: steps, the expected 5-minute demo flow (Problem → Data → Model → Live demo → Impact and limits) |
| `docs/literature_data_technology_FINAL.docx` | **Submitted** assignment 1: Literature Review, Data Research (with EDA results) and Technology Review. Its numbers are already-published facts that the code must reproduce |
| `docs/assignment2_data_prep_model_exploration.docx` | Assignment 2 template (see section 7) |

Findings already established in assignment 1 (the code should reproduce them):
- **Daily occupancy data:** 23 Oct 2000 – 19 Feb 2024, 8,520 days, 10 dams.
  - Capacity-weighted total: mean 64.8%, SD 22.6; minimum 9.2% (5 Nov 2007); maximum 99.8% (15 Apr 2003).
  - Correlation of today's total with the total 30/60/90 days later: 0.92 / 0.75 / 0.54. Mean absolute change over those horizons: 6.9 / 12.7 / 17.8 points.
  - Seasonal cycle peaks around 13 April (82.6%) and is lowest around 23 October (46.9%).
  - Below-30% spells: 26 Jul 2007 – 17 Feb 2008; 15 Jul – 23 Dec 2008; 2014 (to 29 Oct); 2 Nov 2020 – 17 Jan 2021; and 23 Jan – 5 Feb 2023 plus 29 Aug – 29 Nov 2023.
- **Climate (ERA5):** precipitation exceeds ET0 only from October to March. Water-year rainfall ranges from −46% to +35% of the mean. Rainfall at the two grid points correlates at r = 0.78 daily. ERA5 vs. dam rain gauges: daily r ≈ 0.67, monthly r ≈ 0.85; −5% bias on the European side, +7% on the Anatolian side.
- **Rainfall link:** 30- and 90-day accumulated rain correlates only weakly with the next 30 days' storage change (r ≈ 0.23–0.31); the link is stronger when storage is below 50%.
- **Consumption, 2011–2024:** mean 2.74 million m³/day, growing about 64,000 m³/day per year. Correlation with temperature is r ≈ 0.82 within a year (detrended). Transfers covered the equivalent of 19–67% of annual consumption.

## 4. Data: sources, how to get them, known problems

**Important access constraint:** İBB and İSKİ websites (and possibly e-Devlet) block or time out for non-Turkish IPs. Every collector must therefore:
(a) work from a Turkish IP (a teammate's machine or a Turkish VPN);
(b) save the **raw response** (HTML/JSON/XLSX) under `data/raw/` with a timestamp before parsing;
(c) support a "manual drop" mode, where a person places downloaded files in `data/raw/...` and the parser picks them up.

Values are never fabricated or interpolated silently. Every row in processed data carries a `source` column (`ibb_file`, `iski_web`, `edevlet`, `news`, `third_party`, `news_compiled`, `derived`, `interpolated`; `news_compiled` is a single newspaper reading of lower trust, see section 9, 21 Dec 2026; `third_party` is a site that republishes official figures, such as dolulukorani.com).

### 4.1 Historical (have it, or teammates can download it once from data.ibb.gov.tr)

| # | Dataset (İBB Open Data Portal) | Content | Known issues |
|---|---|---|---|
| 1 | İstanbul Barajları Günlük Doluluk Oranları | Daily occupancy per dam, 23 Oct 2000 – 19 Feb 2024 (XLSX) | Values are 0–1 fractions, **except 1 Apr – 8 Aug 2023 (130 rows), which are 0–100 with day-first text dates**. **25 Dec 2007 is corrupted** (every dam jumps up to 87 points for one day) → interpolated and flagged. Alibey has true zeros (210 days, 2000–2008) and Pabuçdere one (31 Dec 2013); these are plausible and are kept |
| 2 | İstanbul Barajları Maksimum Biriktirme Hacimleri | Capacity per dam (XLSX) | Sums to 868,683,000 m³. **Caution:** the 2026 e-Devlet listing shows different capacities for some dams (e.g. Ömerli 244.54, Terkos 195.97, Büyükçekmece 129.89, Darlık 102.46 million m³). Capacities may have been re-surveyed. Capacity is stored **per period**, and percentages computed against different capacities are never mixed without converting through m³ |
| 3 | İstanbul Geneli Baraj Doluluk Oranları | Official city total, 1 Jan 2005 – 7 Apr 2021, % and million m³ (CSV) | Two duplicated dates; on 19 Apr 2020, 70.03% is correct (80.79% is wrong). Used only for cross-checking the computed total (r > 0.999, MAE 0.01 points) |
| 4 | İstanbul Barajlarında Yağış ve Günlük Tüketim Verileri | Daily rain per dam (mm) and city consumption (m³/day), 1 Jan 2011 – 18 Feb 2024 (XLSX) | — |
| 5 | Melen ve Yeşilçay Regülatörlerinden Alınan Su Miktarları | Annual totals 2014–2020 plus Jan–Jun 2021 (CSV); monthly Jul 2021 – Dec 2023 in two XLSX files | Mixed granularity; a monthly series is built and annual-to-monthly disaggregation is flagged `derived` |

- **Independent mirror of file 1** (useful for checking, or if a file is missing): GitHub `fatihki/SSReliabilityClaytonMWD`, `data/AllDams.rda` (read with `pyreadr`). It gave identical statistics.
- **Dam names** (ASCII column names may appear: Omerli, Darlik, Elmali, Terkos, Alibey, Buyukcekmece, Sazlidere, Kazandere, Pabucdere, Istrancalar):
  - Anatolian side: Ömerli, Darlık, Elmalı;
  - European side: Terkos, Alibey, Büyükçekmece, Sazlıdere, Kazandere, Pabuçdere, Istrancalar.
- **Capacities from file 2** (million m³): Ömerli 235.371, Darlık 107.500, Elmalı 9.600, Terkos 162.241, Alibey 34.143, Büyükçekmece 148.943, Sazlıdere 88.730, Kazandere 17.424, Pabuçdere 58.500, Istrancalar 6.231.

### 4.2 The gap: 20 Feb 2024 → today (collected by the team)

İBB has **not** provided data after Feb 2024 (a request was sent and has not been answered), so we built a backfill pipeline. The plan was to try the sources in this order and to **verify that each one actually works before relying on it**; what was found is in section 9:

1. **e-Devlet: "İstanbul Su ve Kanalizasyon İdaresi – Baraj Doluluk Oranları"** (`https://www.turkiye.gov.tr/istanbul-su-ve-kanalizasyon-idaresi-baraj-doluluk-oranlari`). It returns, for a chosen date, the general occupancy and a per-dam table (capacity, %). To check first: whether it can be queried for past dates without login, and how. If it can, it is the best backfill source. Collectors stay polite: about 1 request every 2–3 seconds, everything cached.
2. **İSKİ website** (`iski.istanbul`, dam-occupancy page): current per-dam occupancy, daily consumption, and "same date in previous years" tables. To check: whether past dates are queryable. At minimum it serves the daily forward collector.
3. **News archives** (Milliyet, Hürriyet, NTV, Türkiye Gazetesi, AA). They publish İSKİ's daily table, often with per-dam values, "14-day change" and "same date in previous years". Used only to fill remaining gaps, flagged `news`, parsed conservatively and cross-checked against neighbouring days (daily change rarely exceeds ±1 point except after big storms; the record is about +10 points).
4. **Daily consumption** after Feb 2024 appears in İSKİ's bulletin and news text ("günlük su tüketimi 3 milyon 192 bin metreküp"). It is collected alongside occupancy whenever it is available.
5. **Transfers** after 2023: monthly figures from İSKİ statistics or annual reports if published; otherwise transfers are treated as a scenario input, and the report says so.

Deliverable: `data/processed/storage_daily.parquet`, covering 2000-10-23 → yesterday with no silent gaps. It has a per-dam %, a capacity-weighted total in % and m³, and `source`/`flag` columns. A coverage report shows how many days come from each source and the remaining gaps.

### 4.3 Weather (Open-Meteo, free, no key, no IP restriction)

- **Historical** (ERA5 / ERA5-Land): Historical Weather API, daily. Variables: precipitation_sum, rain_sum, snowfall_sum, temperature_2m_mean/max/min, et0_fao_evapotranspiration. Two points:
  - European side: request 41.35, 28.55 → grid 41.30N 28.54E;
  - Anatolian side: request 41.07, 29.37 → grid 41.09N 29.31E.

  CSVs for 2000-01-01 → 2026-11-20 are already in `data/raw/open_meteo/` (`om_europe.csv`, `om_anatolia.csv`; the first 3 lines are metadata, so they are read with `skiprows=3`). A fetcher extends them.
  - Points nearer each dam's catchment may be added later.
  - ERA5 is bias-corrected against the dam gauges (file 4) **per side**.
- **Forecasts:**
  - Ensemble API (ECMWF IFS ensemble, about 15 days);
  - Seasonal / EC46 and SEAS5 products;
  - Historical Forecast API and Previous Runs API (archived forecasts).

  **The actual archive start dates, and which members are archived, had to be checked before designing the hindcast.** The findings are in section 9 (19 Dec 2026).

## 5. Feature engineering (starting set; refine with evidence)

| Group | Features |
|---|---|
| State | Total storage % and m³, per-side storage, distance to capacity (spill potential), storage below 50% indicator |
| Rain | Accumulated rain 1/3/7/14/30/60/90 days per side, wet-day counts, days since last ≥ 10 mm day, snow |
| Evaporation and heat | ET0 1/7/30-day sums, temperature mean and 7-day mean |
| Water balance proxy | Accumulated (P − ET0) over 30/90 days per side |
| Demand | Consumption (lag 1, 7-day mean), with temperature interaction |
| Transfers | Monthly transfer, Melen share |
| Calendar | Day-of-year sine/cosine, month, holiday flags (Bayram) |

- **Target:** ΔV in m³/day, or in percentage points. We started with points; the choice is documented in section 9.
- **Leakage rule:** every feature at day t uses only information known at the end of day t. A unit test checks this.
- **Scaling:** LightGBM does not need scaling; SARIMAX and any linear baseline do. Transformations live in a scikit-learn `Pipeline` or in explicit functions with tests.

## 6. Engineering conventions

- **Environment:** Python 3.11+, managed with `uv` (or venv + `requirements.txt`). Developed on Ubuntu 24.04.
- **Libraries:** pandas, numpy, pyarrow, requests, beautifulsoup4/lxml, playwright (only if a site needs JavaScript), lightgbm, scikit-learn, statsmodels, shap, properscoring (CRPS), matplotlib, streamlit, pytest, pyreadr, openpyxl.
- **Repository layout:**
  ```
  README.md
  pyproject.toml
  docs/
  data/raw/{ibb,iski,edevlet,news,open_meteo}/
  data/interim/
  data/processed/
  src/reservoir/
    config.py      # dams, capacities by period, coordinates, paths
    collect/       # one module per source; raw saved first
    clean/         # parsing, unit fixes, flags
    features.py
    models/        # baselines.py, lgbm.py
    scenarios.py   # ensemble, EC46, ESP
    rollout.py     # water-balance roll-out
    evaluate.py    # metrics, hindcast, warning stats
    explain.py     # SHAP
    plots.py
  app/streamlit_app.py
  notebooks/       # EDA and report figures only; logic lives in src/
  reports/figures/
  reports/tables/
  tests/
  ```
- **Style:** type hints, short docstrings, no hidden global state, seeds fixed, config in one place. Work proceeds in small, reviewable steps: plan, implement one module, run it, check the output, commit.
- **Git:** small commits with clear messages; never commit large raw data dumps or secrets. `data/raw/` is in `.gitignore` except the files needed to rebuild, and `data/README.md` describes how to rebuild everything.
- **Verification:** each data step prints row counts, date ranges, missing-day counts and a few sanity statistics, which are compared with section 3. Mismatches are raised with the team and noted in section 9.
- **Honesty rules:**
  - we never invent data, URLs, API parameters or results;
  - when it is unclear whether an endpoint or archive exists, we test it and record what was found;
  - a failed test or step is reported plainly.

## 7. Assignment 2 (after the pipeline and a first model)

`docs/assignment2_data_prep_model_exploration.docx` asks for a report with these sections. The code must produce evidence for each section (figures in `reports/figures/`, tables in `reports/tables/`, short code snippets):

| Section | What the report needs |
|---|---|
| **Data Preparation / Feature Engineering** | |
| 1. Overview | Role of data preparation in the project |
| 2. Data Collection | Every source in section 4, how it was collected, the post-2024 backfill and coverage report |
| 3. Data Cleaning | Unit fixes, the 2023 percent rows, the 25 Dec 2007 row, duplicates, gaps, outlier rules, flags |
| 4. EDA | Figures: total storage series with 30% line, seasonal cycle, daily-change distribution, autocorrelation, rain vs. storage change, consumption seasonality and trend; key insights |
| 5. Feature Engineering | Each feature group with its rationale (section 5) and feature-importance evidence |
| 6. Data Transformation | Scaling and encoding (cyclical dates, none for trees, standardisation for SARIMAX), with code snippets |
| **Model Exploration** | |
| 1. Model Selection | LightGBM vs. baselines, strengths and weaknesses |
| 2. Model Training | Hyperparameters, time-series cross-validation (expanding window, e.g. `TimeSeriesSplit` with a gap), early stopping on the 2022–2023 validation period, tuning method |
| 3. Model Evaluation | MAE/RMSE per horizon vs. baselines, CRPS, interval coverage, **confusion matrix and ROC for the "below 30% within H days" warning**, reliability diagram, 2023/2025 case studies, SHAP plots |
| 4. Code Implementation | Commented snippets of the key steps |

The report is drafted as a `.docx` with python-docx or docx-js, in academic English, citing the same sources as assignment 1.

## 8. Working agreement

- Decisions are explained briefly, with the trade-off, in plain language.
- Changes to section 2, deleting data and large refactors are agreed with the team lead (Bora) first.
- At the end of a work session, section 9 (status log) is updated with what was done, what is blocked and the next step.

## 9. Status log

- 2026-12: Project brief created. Assignment 1 submitted. Historical İBB files and Open-Meteo CSVs available. Next: repo scaffold → historical data pipeline → post-2024 backfill investigation → baselines → LightGBM roll-out → hindcast → assignment 2.
- 2026-12-19: **M1 done (scaffold and environment).** Git repository created on top of the team's GitHub history (`edasaruhan/SIC_AI_20_Capstone_Group_5`, branch `main`); `pyproject.toml` with `uv` (core dependencies only: numpy, pandas, pyarrow, openpyxl, requests, pytest; the modelling and app libraries are added in the milestone that first needs them); layout from section 6; `src/reservoir/config.py`; 4 smoke tests pass. Only CSV files under `data/raw/` are tracked, so the İBB XLSX files must be dropped in once per machine.
  - **Blocked:** the GitHub account `CagilciBora` has read-only access to the team repository, so nothing is pushed yet.
  - **Findings from the first read of the raw files (to handle in M2):** a plain day-of-year mean puts the seasonal low on day 366 (44.6%, five leap years only), not on 23 October (46.9%), so the method used in assignment 1 must be identified; the capacity file spells `Papuçdere`; the rain file uses `Darlik`, `B.çekmece`, `ıstırancalar`, a different dam order and one empty column; 21 daily consumption values exactly repeat an earlier value; the official total has two missing days (2020-06-05, 2020-07-31) and two duplicated dates; the two Open-Meteo CSVs have different column orders and end on 2026-11-20.
  - **Open design question (for the team to decide):** consumption exists only for 2011 – Feb 2024 and monthly transfers only from Jul 2021, so the model sees little of either in the 2000–2021 training period. Check in M5–M6 whether the learned response to consumption and transfer scenarios is credible.
  - (Superseded by the M2 entry below.)
- 2026-12-19: **M2 done (historical pipeline).** `uv run python -m reservoir.clean.build` parses the five İBB datasets and the two Open-Meteo CSVs, writes four parquet files to `data/processed/` and `reports/tables/historical_verification.md`. **All 60 published numbers checked from section 3 and assignment 1 are reproduced**; the tests assert this.
  - **Seasonal cycle resolved:** assignment 1 used the mean by day of year over days 1–365. Day 366 (five leap years only) is excluded; with that, the peak is 13 Apr (82.6%) and the low 23 Oct (46.9%).
  - **Within-year temperature correlation (0.82)** is reproduced when each year's mean is removed from both consumption and temperature.
  - **Transfers before Jul 2021** exist only as annual totals (and one half-year total); they are spread evenly over the days of the period and marked `derived`. An even split was chosen over a seasonal profile because only 2.5 years of real monthly values exist, and they come from after the period being filled.
  - **Corrupt-row rule:** a one-day jump of the total above 15 points that is fully reversed the next day. It finds only 25 Dec 2007.
  - **Access note:** Bora is in Türkiye, so the İBB, İSKİ and e-Devlet sites should be reachable from his machine; test this first in M3.
  - **Next:** M3, investigate e-Devlet, İSKİ and news sources for 20 Feb 2024 onwards and build the backfill collector.
- 2026-12-19: **M3 started (source investigation, no collector yet).** Tested from Bora's machine with plain HTTP requests:
  - **İBB Open Data (`data.ibb.gov.tr`)**: reachable, including the CKAN API (`/api/3/action/package_search`). The daily occupancy and the rain/consumption resources were last updated on 2024-03-01, so there is still nothing after Feb 2024. A dataset not yet used exists: `istanbul-a-verilen-temiz-su-miktarlari` (clean water supplied), not yet inspected.
  - **e-Devlet dam-occupancy service**: reachable without login, but the form (`POST ...?hizmet=Ekrani&submit`) requires a CAPTCHA and a per-session token, and the first page shows no date field. It cannot be automated for a bulk backfill; at best it is a manual source.
  - **İSKİ (`iski.istanbul/baraj-doluluk/`)**: reachable. The page is a JavaScript app that reads from `https://iskiapi.iski.istanbul/api/iski/baraj/...`. Endpoint names found in the page's scripts include `genelOran/v2`, `sonOnDortGunDoluluk/v2` (last 14 days), `gunlukOzet/v2`, `sonBirYildakiAySonlariDoluluk/v2`, `sonGunDolulukOraniYillaraGore/v2`, `icmeSuyuAritma/sonOndortGundeVerilenSu/v2`, `melenveYesilcayRegulatorlerindenAlinanSu/v2`, `listesi/v2`, and per-dam `sonOnDortGundekiSu/v2?barajAdi=`, `sonOnYildakiDolulukOrani/v2?barajAdi=`. **Called without credentials, every one returns HTTP 403.** The site's own scripts send an authorisation value; whether to use it, or to read the rendered page with a browser (Playwright), is to be decided by the team lead. What these endpoints contain is therefore still unknown.
  - **News archives**: not investigated yet.
- 2026-12-19 (later): **M3 in progress: İSKİ collectors working.** Decision by Bora: read İSKİ with Playwright on the public page, not by calling the API with the value from the site's scripts.
  - `uv run python -m reservoir.collect.iski` opens `iski.istanbul/baraj-doluluk/`, selects each dam, and saves all 54 JSON responses unchanged to `data/raw/iski/<UTC timestamp>/` (tracked in git, because they cannot be downloaded again later).
  - **What the live page contains:** total and per-dam occupancy for the **last 14 days only**; per-dam volume and capacity for 14 days; daily water supplied for 14 days (million m³, two decimals); month-end occupancy for the last 13 months (total and per dam); the same calendar date in each of the last 10 years (total % and volume, per-dam %); annual Melen/Yeşilçay totals 2021–2026; annual water supplied 2014–2026; monthly mean supply for the last 13 months. **No full history after Feb 2024.** The forward collector must therefore run at least every 14 days to leave no gap.
  - **Cross-check with our historical series:** İSKİ's values for 19 December of 2016–2023 match our computed total and the Alibey series to two decimals in all eight years.
  - **Capacities changed between Dec 2024 and Dec 2025.** İSKİ's volume divided by its percentage gives 868.6–868.7 million m³ up to 19 Dec 2024 and 867.8–867.9 from 19 Dec 2025. Current per-dam capacities (million m³): Ömerli 244.54, Terkos 195.974, Büyükçekmece 129.892, Darlık 102.463, Sazlıdere 88.73, Pabuçdere 35.222, Alibey 34.143, Kazandere 21.096, Elmalı 9.6, Istrancalar 6.231; sum 867.891. The total barely moved but single dams changed a lot (Pabuçdere 58.5 → 35.2, Terkos 162.2 → 196.0), so per-dam percentages before and after are not comparable. The exact switch date is still to be found; add it to `config.CAPACITY_PERIODS` once known.
  - **Transfers:** İSKİ's annual totals are 351.9 (2022, equal to the İBB files), 754.59 (2023, İBB files give 748.7), 522.27 (2024), 567.63 (2025) and 602.16 (2026 to 19 Dec) million m³. Its 2021 figure (15.79) is clearly not a full year and is not used.
  - **Wayback Machine:** the Internet Archive holds copies of the same İSKİ responses on roughly 19 days between Jan 2024 and Dec 2025 (`uv run python -m reservoir.collect.wayback`, resumable, saves to `data/raw/iski/wayback/`). Each copy carries a 14-day daily window and 13 month-ends. The archive answers slowly (10–60 s per file, some HTTP 503), so the download takes hours; coverage will be reported when it finishes.
  - `reservoir.clean.iski` parses live and archived responses into one observation table and reports disagreements between captures.
  - **Still open:** daily values between the archived windows (news archives, not yet investigated); daily consumption after Feb 2024 outside those windows; merging everything into `storage_daily.parquet` with the coverage report.
- 2026-12-19 (evening): **M4 archive check done: what Open-Meteo actually keeps** (tested with real requests for the European point; `ecmwf_ifs025` unless stated).

  | Product | What it returns | Earliest date that returned data | Usable for the hindcast? |
  |---|---|---|---|
  | Historical Weather API (ERA5) | Observed-like daily weather | 2000 (files in `data/raw/open_meteo/`) | Training and ESP only |
  | Historical Forecast API | One stitched series made of the first hours of each run; no lead times | `ecmwf_ifs025`: Feb 2024 (10 Feb has data, 15 Jan and 1 Mar do not); default "best match": 2021 | No: it is close to an analysis, not a forecast issued in advance |
  | Previous Runs API | The forecast made 1 to 7 days earlier for each hour (`precipitation_previous_day1`…`day7`) | 5 Feb 2024 has day 1, 1 Feb 2024 has nothing; June 2023 has nothing | **Yes: deterministic forecast as issued, leads 1–7 days, from Feb 2024** |
  | Single Runs API | One complete deterministic run, about 14 days | Run of 1 Jul 2026 exists, 1 Mar 2026 and older do not (about six months are kept) | Only for recent months |
  | Ensemble API (51 members, about 15 days) | Current run only | Requests for past dates are refused (allowed range starts about three months back, and only the last 4 days hold values) | **No archive of ensemble members** |
  | Seasonal API: EC46 (51 members, 45 days) and SEAS5 (51 members, about 197 days) | Current forecast only | Past dates return empty values | **No archive** |

  - **Consequence for section 2.6:** the ensemble, EC46 and SEAS5 forecasts as issued in 2024–2025 cannot be obtained from Open-Meteo, and the project report's statement that single ECMWF runs are archived since March 2024 does not hold. The closest honest substitute, as section 2.6 already allows, is: **archived deterministic ECMWF forecast for days 1–7 (Previous Runs API) plus ESP for days 8–90**, labelled as such. Nothing honest is available for 2023, so a 2023 hindcast can only use ESP from day 1.
  - **To decide (touches section 2.3):** in the hindcast, days 1–7 have one forecast and no spread. Options are to accept that, or to add spread from the deterministic forecast's past errors.
  - **Going forward:** the ensemble, EC46 and SEAS5 forecasts can be saved every day from now on, so that the Replay page and later evaluations have true archived ensembles. Collector to be written in M4.
- 2026-12-19 (evening): **Weather files are not pure ERA5. This corrects part of assignment 1.**
  - `om_europe.csv` and `om_anatolia.csv` were downloaded without naming a model, so Open-Meteo returned its default mix: **ERA5 until 2016 and the ECMWF IFS 9 km analysis from 2017**. Evidence: requested with `models=era5` the yearly rainfall is identical to the files for 2005, 2015 and 2016, but differs from 2017 on (2018: 1026 mm in the files against 839 mm in ERA5; 2022: 841 against 612, Anatolian point); `models=ecmwf_ifs` has no data before 2017 and equals the files afterwards. The grid coordinates in the files (41.30/28.54 and 41.09/29.31) are the IFS grid; pure ERA5 answers with 41.25/28.5 and 41.0/29.25.
  - **Effect on published statements** (`reports/tables/weather_product_annual_precipitation.csv`, `weather_product_vs_gauges.csv`):
    - the "upward precipitation trend" (about +88 to +123 mm per decade) is an artefact of the switch: the two-point mean gives +105 mm per decade in the files and **+5 mm per decade in pure ERA5**;
    - Insight 3 ("recent water years were mostly wetter than average, yet storage was low") does not hold in a consistent product: pure ERA5 gives 591 mm in 2019, 536 in 2020, 629 in 2022, 644 in 2024 and 588 in 2025, against a 2000–2016 mean near 670;
    - the ERA5 bias against the dam gauges ("−5% European, +7% Anatolian") averages two different products. Pure ERA5 is consistently dry: European −18% (2011–2016) and −15% (2017–2023); Anatolian −8% and −9%. The files give −18% then +6% (European) and −8% then +18% (Anatolian).
  - **Decision taken (reversible):** modelling uses **pure ERA5** for the whole period (`weather.load_weather(product="era5")`, written to `data/processed/weather_daily.parquet`), because one product with a stable bias can be corrected per side, while a series that changes product in the middle of the training period cannot. The original files stay untouched, are still used to reproduce the assignment 1 numbers (60 of 60 still match), and are written to `weather_assignment1_daily.parquet`. This follows section 4.3, which names ERA5.
  - **Limits to remember:** ERA5 is published about five days late (latest day 13 Dec 2026 on 19 Dec), so the days just before a forecast start must come from the IFS analysis or forecast and need the same bias treatment; forecasts are IFS-based and wetter than ERA5, so forecast rainfall must be bias-corrected to the ERA5 scale (or both to the gauges) before entering the model.
  - `uv run python -m reservoir.collect.open_meteo` downloads pure ERA5 and extends the original files; new days are saved as separate raw files, the originals are never rewritten.
- 2026-12-19 (night): **M3 first complete pass: `storage_daily.parquet` now runs 2000-10-23 → 2026-12-18.** Rebuild with `uv run python -m reservoir.clean.build`; coverage in `reports/tables/storage_coverage.md`.
  - **Coverage of the 1,033 days after 19 Feb 2024:** 553 observed (İSKİ responses 129, news 270, third party 154), 389 interpolated (gaps of at most 7 days, `source = interpolated`, `flag = gap_filled_linear`), 91 missing in 10 gaps of 8–11 days (`flag = missing`, value empty).
  - **Sources and how they were verified:**
    - `iski_web`: live Playwright captures plus Wayback Machine copies of the same responses (two decimals). No two captures disagree.
    - `news`: BirGün's daily article (309 found through its "baraj" tag pages, which stop at page 100, and the Wayback index; 305 parsed, 4 rejected for stating several totals). It equals İSKİ to 0.03 points on all 41 shared days. Habertürk (44 articles known to the Wayback index only, because its robots.txt disallows tag and search pages; 24 parsed) is used only where BirGün has nothing: it is off by up to 0.17 on shared days.
    - `third_party`: dolulukorani.com daily list, 16 Apr 2026 onwards, one decimal, within 0.06 of İSKİ on 18 shared days. Its `dsi_official` list is rejected (up to 1.5 points off).
    - e-Devlet is not used (CAPTCHA).
  - **Independent check:** the lowest observed value in 2025 is 17.12% on 7 Dec 2025, exactly the figure quoted in the project report.
  - **Jumps listed for review:** +3.37 on 27 Dec 2024 (four wet days in ERA5 before it), +3.37 on 18 Feb 2025, +7.10 on 15 Oct 2026 (storm reported in the assignment 1 sources).
  - **Not done yet in M3:**
    - per-dam values after Feb 2024 exist only on İSKİ days (two decimals) and BirGün days (whole percentages); no per-dam interpolation;
    - the date on which İSKİ's capacities changed (between 19 Dec 2024 and 19 Dec 2025) is not yet pinned down, so `total_m3` after the change still uses 868.683 million m³ (0.1% too high);
    - daily consumption after 18 Feb 2024: only İSKİ's 14-day windows; nothing merged yet;
    - the Wayback download is unfinished (the archive answers slowly and often with HTTP 503); re-running `uv run python -m reservoir.collect.wayback` resumes it and can only add observed days;
    - unused options for the remaining gaps: BirGün's "same date in previous years" table (whole percentages) and its chart images of the last 14 days (no printed values; would need pixel measurement, about ±0.3 points).
  - **For the model:** train and score on observed days; treat `interpolated` days as filled, not measured. More than a third of the post-2024 days are interpolated, so daily changes in the test period are smoother than reality.
- 2026-12-19 (night): **Decisions by Bora.**
  1. Assignment 2 states the assignment 1 correction openly (the rainfall trend and Insight 3 were artefacts of the product switch in the weather files), in the data cleaning section.
  2. The hindcast accepts **no forecast spread in days 1–7** for now (one archived deterministic forecast, then ESP for days 8–90); revisit after the first hindcast.
  3. Save the forecasts issued each day from now on.
  4. A `third_party` source label exists for sites that republish official figures.
- 2026-12-19 (night): **M4 done.**
  - `uv run python -m reservoir.collect.forecasts` saves today's ECMWF ensemble (51 members, 16 days), EC46 (51 members, 46 days), SEAS5 (51 members, first 92 days) and the deterministic run for both points to `data/raw/open_meteo/forecasts/<issue date>/` (tracked in git, about 0.3 MB per day). **It must run every day**; a missed day cannot be recovered. First archive day: 2026-12-19.
  - `uv run python -m reservoir.collect.previous_runs` downloads the archived deterministic ECMWF forecasts at 1–7 days lead (`ecmwf_ifs025`, 0.25° grid 41.25/28.5 and 41.0/29.25, the same grid as ERA5). `reservoir.clean.forecast_archive` turns them into `data/processed/forecast_archive_daily.parquet` (date, side, lead_days, precip_mm, tmean_c, et0_mm). **Complete days start on 7 Mar 2024** (lead 1) to 14 Mar 2024 (lead 7); about 1,010 days per lead.
  - **Forecast skill against ERA5** (`reports/tables/forecast_archive_vs_era5.csv`): daily rainfall correlation falls from 0.86/0.81 (European/Anatolian) at 1 day to 0.69/0.68 at 4 days and 0.25/0.33 at 7 days; total rainfall is within about ±12% of ERA5 at every lead; temperature correlation stays above 0.97; ET0 differs by −6% (European) and +3 to +10% (Anatolian). So beyond about five days the deterministic rainfall forecast carries little information, which supports switching to ESP after day 7.
  - Per-side bias correction of ERA5 against the gauges is left to M5, where the features are built (scale factors from 2011–2023: pure ERA5 is 15–18% dry on the European side and 8–9% dry on the Anatolian side).
- 2026-12-19 (night): **M3 open items closed as far as the data allow.**
  - **Capacities:** a second period was added to `config.CAPACITY_PERIODS`, starting 2025-12-10, the first day on which İSKİ's volume and percentage imply the new total (867.891 million m³). İSKİ's figures still imply the old total on 19 Dec 2024, so the change happened in between; the exact day is unknown and the effect on the total is 0.09%.
  - **Consumption:** `data/processed/consumption_daily.parquet` runs 2011-01-01 → yesterday. After 18 Feb 2024 only 83 days are daily İSKİ values (they agree with the İBB file within rounding on 43 shared days). The rest is estimated and flagged `derived`: `month_mean` (İSKİ's mean daily supply of that month, used only when served after the month ended; available from Dec 2025) and `year_total_seasonal_shape` (İSKİ's annual total, 1161.02 million m³ for 2024 and 1173.26 for 2025, spread over the missing days with the 2011–2023 monthly shape; the yearly sums reproduce İSKİ's totals). Estimated days have the right level but no day-to-day information. The saved news articles do not state consumption.
  - **Transfers:** `transfers_monthly.parquet` is extended with İSKİ's annual totals for 2024 (522.27 million m³) and 2025 (567.63), spread evenly over the days and marked `derived`. 2026 is unfinished and not added (602.16 to 19 Dec).
  - Next: M5, features and baselines.
- 2026-12-19 (night): **M5 done: features and baselines.**
  - `src/reservoir/features.py`: 46 features per day (state, rain, evaporation and heat, water-balance proxy, demand, transfers, calendar with Bayram days from the `holidays` package). **Target: change of total storage from day t to day t + 1, in percentage points** (chosen over m³ because the warning threshold is in percent and total capacity changed by only 0.09%).
  - **Alignment, checked on the data:** the change t → t + 1 is tied to the rain of day t (r = 0.58), far less to the rain of day t + 1 (0.15 with gauges), so the published level behaves like a morning reading. Features of day t therefore use weather up to and including day t and nothing later. `tests/test_features.py` scrambles all data after a day and checks that its features do not change.
  - Not in the feature set: per-side storage (cannot be rolled forward by a model of the total, and is mostly unknown after Feb 2024). Monthly transfers are a scenario input (the month's total is not known on the day); the hindcast must feed them from last year's profile.
  - `target_observed` marks rows where both readings were published values: 7,738 in training, 730 in validation, 422 in the test period. Train and score on those only.
  - `models/baselines.py`, `rollout.py`, `evaluate.py`. **Validation 2022–2023, daily origins, MAE in percentage points at 30/60/90 days** (`reports/tables/baselines_validation.csv`): persistence 7.4 / 12.3 / 16.1; day-of-year climatology 4.9 / 8.0 / 10.8; SARIMAX with calendar terms only 4.5 / 7.6 / 10.4; SARIMAX given the *observed* future rain 3.1 / 5.0 / 6.7. The last one is an upper bound, not a fair forecast: it shows how much perfect rain knowledge is worth.
  - ERA5 arrives about 5 days late, so the newest days have no weather features; live forecasts will have to fill that gap from archived short-range forecasts (M6).
  - Next: M6, LightGBM on the daily change, roll-out and scenarios. Extra Trees comes with it because it shares the roll-out.
- 2026-12-19 (late night): **M6 part 1: LightGBM, roll-out and ESP scenarios work; two findings need a decision.**
  - `models/lgbm.py` (LightGBM with early stopping on 2022–2023, Extra Trees), `rollout.roll_model` (many paths at once), `scenarios.py` (ESP: weather of every earlier year from the same calendar date), `hindcast.py`, CRPS and interval scores in `evaluate.py`.
  - **Given the observed weather** (not a forecast; shows what the model has learned), validation MAE at 30/60/90 days is about 2.0 / 2.8 / 3.8 points for LightGBM and 2.1 / 2.8 / 3.5 for Extra Trees, against 3.1 / 5.0 / 6.7 for SARIMAX with the same knowledge (`reports/tables/trees_validation_observed_weather.csv`). The numbers move by about 0.1 between runs of slightly different feature rounding because the early-stopping point shifts; the validation loss is flat between roughly 300 and 1,000 trees.
  - **Honest version with ESP scenarios** (`reports/tables/esp_validation.csv`): LightGBM median MAE 4.0 / 7.0 / 9.9, CRPS 2.9 / 4.9 / 6.9. That beats climatology (4.9 / 8.0 / 10.8) and calendar-only SARIMAX (4.5 / 7.6 / 10.4), but not by much: beyond a few weeks the rain is unknown, and that is most of the error. Archived or live forecasts can only help in the first one to two weeks.
  - **Finding 1, intervals too narrow:** the 80% interval contains the outcome only 60% / 53% / 49% of the time. ESP spread covers weather uncertainty only; model error is missing. Planned fix: add model-error noise per horizon, estimated from out-of-sample roll-outs inside the training years, then re-check coverage.
  - **Finding 2, demand and transfer features do not help (open question, section 2 items 2 and 4):** with all of them the 90-day MAE is worse (about 4.5 against 3.8 without them); with consumption but without transfers it is about the same as without both (3.6, inside the run-to-run noise). Reason: consumption is unknown before 2011 and transfers before 2014 (monthly only from Jul 2021), so the trees cannot learn a clean response. Yet they matter physically: consumption minus transfers ranged from 1.0 to 2.1 million m³/day between years (2023 against 2022), which is 10 to 21 percentage points of storage per 90 days. Proposal: keep them out of the learned model and apply consumption and transfer scenarios as a direct water-balance term (1 million m³ less drawn = 0.115 points more stored), relative to a reference profile. Not implemented; awaiting a decision.
  - Validation years were also used for early stopping, so validation scores are slightly optimistic; the test period stays untouched.
- 2026-12-19 (continued): **M6 done.** Bora approved the design change; section 2 items 2 and 4 are updated.
  - **Consumption and transfers** are no longer model features. `scenarios.withdrawal_offset` turns a scenario change into a daily storage change (1 million m³/day = 0.115 points) and `rollout.roll_model` adds it at each step. **Caution found by experiment:** applying the *actual* 2022–2023 deviations of consumption minus transfers from their 2014–2021 monthly mean made the observed-weather roll-out worse (90-day MAE 5.3 against 3.8). A likely reason is that İSKİ raises transfers exactly when inflow is poor, so transfers are a response to drought and partly already implied by the weather. The term is therefore used only for what-if differences against the default forecast, never to correct the default forecast. The one-to-one effect is a water-balance assumption that this data set cannot confirm.
  - **Interval fix:** `hindcast.model_error_bank` measures the model's own 90-day error tracks inside the training years (models trained to 2011, 2013, … 2019, rolled out with recorded weather over the next two years; 640 origins). `add_model_error` subtracts one same-season track from each scenario path. Coverage of the 80% interval on 2022–2023 rose from 57% / 54% / 47% to 78% / 76% / 71% at 30/60/90 days; CRPS is unchanged (2.9 / 5.0 / 7.0). Still slightly narrow at 90 days.
  - **Snow feature dropped:** about 1% of gain, no loss without it, and the archived forecast products have no snowfall. The model has 39 features.
  - **Live forecast:** `uv run python -m reservoir.forecast` → `data/processed/forecast_latest.parquet`. 1,000 paths; weather per path = ECMWF ensemble member (15 days), then EC46 member (to day 45), then one past year (ESP); the 5 newest days missing from ERA5 are filled with archived one-day-ahead forecasts; model refitted on all observed days. First run, from 76.5% on 18 Dec 2026: median 85% after 30 days, 95% after 90, no path below 30%.
  - **Not verified, stated openly:** ensemble and EC46 rainfall are used without bias correction against ERA5 (no archive exists to measure it; the daily collector builds one from now on). SEAS5 reweighting of ESP years (optional in section 2) is not implemented.
  - Next: M7, hindcast of the test period (archived deterministic forecast for days 1–7, ESP after) and the warning evaluation.
- 2026-12-19 (continued): **M7 done: hindcast and warning evaluation** (`uv run python -m reservoir.hindcast`, about 4 minutes).
  - Data first: the Wayback download ended (141 İSKİ responses saved, 336 capture requests failed with HTTP 503; it can be re-run and only fetches what is missing). Rebuild still reproduces 60 of 60 published numbers; coverage after Feb 2024 is unchanged (553 observed days).
  - **Set-up.** Validation 2022–2023: model trained to 2021, ESP weather for all 90 days (no forecast archive exists for those years). Test 2024–2026: same number of trees refitted on 2000–2023, 598 forecast days (only days with a published level), of which 523 use the archived deterministic forecast issued that day for days 1–7 and ESP after. Model error added to every path. Assumption: observed weather is known up to the forecast day, although ERA5 really arrives about 5 days late.
  - **Storage level, test period, MAE at 30/60/90 days:** LightGBM roll-out 3.6 / 7.5 / 9.9 (CRPS 2.7 / 5.6 / 7.5; 80% interval covers 75% / 70% / 68%); calendar-only SARIMAX 4.7 / 8.1 / 10.5; climatology 5.1 / 9.0 / 11.0; historical-change ensemble 5.2 / 9.4 / 11.3 (CRPS 3.9 / 7.2 / 8.4); persistence 9.2 / 17.1 / 21.7. The model beats every baseline at every horizon, by about 20% at 30 days and 6% at 90. All forecasts were too low in the test period (bias −0.9 to −3.3), the opposite of validation.
  - **Warning "below 30% within H days" (`reports/tables/warning_*.csv`).** Over all days, AUC is 0.94–0.99, but that is flattered by days already below 30%. On days still at or above 30% (test): AUC 0.95 / 0.92 / 0.88, and with an alarm at probability ≥ 0.5 recall is only 46% / 47% / 41% with precision 100% / 66% / 54%. **The simple historical-change ensemble (level plus what each past year did from this date) warns about as well as the model in the test period** (AUC 0.89 / 0.93 / 0.87; Brier at 90 days 0.092 against 0.099). In validation the model is clearly better (Brier at 90 days 0.127 against 0.173).
  - **Lead time** (days the alarm was on without interruption before the first day below 30%, 90-day horizon, alarm at 0.5 / at 0.2): 23 Jan 2023: 6 / 23; 29 Aug 2023: 90 / 90 (the maximum; storage had only just recovered above 30%); 8 Nov 2024: 25 / 42; **27 Sep 2025: 35 / 58**. The historical-change ensemble gives 0, 90, 38 / 81 and 40 / 64. A lower alarm level buys lead time at the price of more false alarms (precision about 54% at both levels for the model at 90 days in the test period).
  - Only four crossings exist in the two periods, and after Feb 2024 almost half of the days have no published level, so the warning statistics rest on few independent events.
  - Outputs for figures and the Replay page: `data/processed/hindcast_daily.parquet`, `hindcast_warnings.parquet`.
  - Next: M8 (figures and tables for assignment 2), then M9 (app).
- 2026-12-19 (continued): **M8 done: figures and tables for assignment 2.** `uv run python -m reservoir.plots` writes 17 figures to `reports/figures/`; `reports/README.md` maps every report section to its figures, tables and code.
  - **Tuning** (`models/tuning.py`, `reports/tables/lgbm_tuning_cv.csv`): 24 random candidates and the default, 5 expanding-window folds on 2000–2021 with a 90-day gap. Best candidate 0.344 points RMSE against 0.356 for the default, while one fold differs from another by up to 0.24. The default settings are kept; the search is reported as evidence that the model is not sensitive to them.
  - **SHAP** (`explain.py`, `reports/tables/feature_importance.csv`): the day's rain on the European side leads, then the 30- and 90-day rain-minus-evaporation balances, 3-day rain and the storage level.
  - Seen in the 2025 case-study figure: from June 2025 every median forecast stayed above the published level; the summer draw-down was faster than the model expects. This is the test-period bias in one picture, and the natural place where the missing demand information shows.
  - New numbers for the EDA text: storage falls on 70% of days (median −0.13 points); the 3.5% of days that rise by more than 1 point bring 52% of all refill.
  - Not done: the report text itself (`.docx`); it follows in a later step.
  - Next: M9, the Streamlit app.
- 2026-12-19 (continued): **Investigation: can the model be improved?** (`notebooks/model_improvement_experiments.py`, tables `reports/tables/model_improvement_round1..4.csv`). Nothing in `src/` was changed; the test period was not looked at.
  - **Protocol.** Development years 2012–2023: the model is retrained six times (to 2011, 2013, … 2021) and forecasts the next two years from an origin every 5 days (786 forecasts); scored with recorded weather and as an honest ESP forecast (weather spread only, no model-error noise).
  - **Helps:** (1) recent storage changes over 1, 7 and 30 days as state features, fed back during the roll-out; (2) a monotonic constraint so that more rain can never lower the predicted change. Together: ESP CRPS 2.43 / 4.02 / 5.47 at 30/60/90 days against 2.61 / 4.39 / 5.90 now (about 7% better), median MAE 3.33 / 5.71 / 7.68 against 3.50 / 6.06 / 8.04. Better in all six retraining periods (hardly at all in 2022–2023); mean CRPS change −0.33, 95% interval −0.53 to −0.15 (bootstrap over 90-day blocks). Warning on days still at or above 30%: AUC 0.90 / 0.91 / 0.94 against 0.84 / 0.82 / 0.87, Brier 0.016 / 0.038 / 0.049 against 0.021 / 0.045 / 0.057.
  - **Does not help the honest forecast:** 180- and 365-day rain sums; weighting recent years more; a soil-wetness index; averaging five seeds; 150 or 1,000 trees instead of 400; linear trees (small gain with recorded weather only); two extra ERA5 points (Istranca 41.75/28.0 and east 41.0/29.75: 90-day error with recorded weather 4.05 against 4.44, but ESP CRPS unchanged, and they would add collectors for every forecast product). A third point tried for the west fell into the same ERA5 cell as the existing European point.
  - **Architecture check:** a direct model per horizon without roll-out is worse (MAE 3.7 / 6.3 / 8.0 against 3.3 / 5.7 / 7.7), so the roll-out design stands.
  - **Where the ceiling is:** with recorded weather the 90-day error is about 4.4 points, as an honest forecast about 7.7. Most of the remaining error is unknown future rain, which no model change removes; only forecasts can, and only for the first two weeks.
  - **Proposed, awaiting a decision:** adopt (1) and (2) in `features.py`, `rollout.py`, `hindcast.py` and `forecast.py`, then re-run the hindcast once. After Feb 2024 the 1/7/30-day changes will often rest on interpolated or missing levels; LightGBM accepts missing values, but the effect on the test period is unknown until it is run.
- 2026-12-19 (continued): **The proposed model change was tried on the test period and not adopted.** (Earlier entries of this day were dated 20 December by mistake; all of this happened on 19 December.)
  - Implemented recent storage changes (1/7/30 days) and the monotonic rain constraint in `src/`. Side finding: with these features, early stopping on the one-day error asks for about 1,700 trees and that model is worse over 90 days, so the tree count has to be fixed (400).
  - **Confirmation failed** (`reports/tables/model_improvement_confirmation.csv`): validation CRPS improved (2.80 / 4.75 / 6.62 against 2.90 / 4.96 / 6.95), but on the test period it was 2.80 / 5.51 / 7.90 against 2.65 / 5.56 / 7.54. Paired difference over all horizons +0.14 (95% interval −0.09 to +0.58, bootstrap over quarters); at 90 days +0.36 (0.06 to 0.76), worse in 9 of 11 quarters. Warning scores were about equal, and the 90-day lead time for 27 Sep 2025 fell from 35 to 27 days.
  - **Not caused by the data gaps:** laying the post-2024 gap pattern over 2020–2022 left the candidate's advantage there unchanged (`model_improvement_round5.csv`). The reason for the test-period result is not established.
  - **Decision:** keep the simpler model of M6–M8; all its tables and figures are unchanged. The candidate is kept as `notebooks/recent_changes_and_monotone.patch` (apply with `git apply`) for a later re-test when more complete data exist. The report should mention the attempt: better on 12 development years, not confirmed on the held-out years.
  - **Blending the model's warning probability with the historical-change ensemble** gives no clear gain (test Brier at 90 days 0.094 against 0.099 and 0.092; worse than the model alone on validation).
  - Thresholds of 40% or 50% would not give many more events to evaluate (5 and 4 crossings since 2022, against 4 at 30%).
  - Open project risks, in order: (1) the forecast collector has run on one day only and every missed day is lost for good; (2) no write access to the team repository; (3) 480 of 1,033 days after Feb 2024 are interpolated or missing; (4) the app (M9) and the report text do not exist yet.
- 2026-12-19 (evening): **Project improvements, items 1 and 3–8 of the improvement list.**
  - **Collectors scheduled (item 1).** `scripts/daily_collect.sh` runs the forecast, İSKİ and third-party collectors every day and ERA5 plus the past-forecast archive on Mondays; log in `logs/`. Installed in Bora's crontab at 09:30 and 19:30. It only runs while the machine is on.
  - **Data gap (item 3).** Wayback retry started (result in the next entry). A request to İSKİ or İBB for the daily series is still the only way to close the gap fully; that needs a person.
  - **Older demand records (item 4).** Three unused İBB Open Data files were found and saved, unchanged, in `data/raw/ibb/`: monthly water supplied to the city 2009–2023 (`istanbula-verilen-temiz-su-miktarlar-tr-en.xlsx`; thousand m³ to 2019, m³ from 2020; December 2019 holds 51,278, not a full month), yearly billed consumption since 1991 (`m3-in-total-since-1991.xlsx`) and billed consumption by district 2000–2015. Supplied water is 1.24 to 1.40 times billed water. A monthly supply series for 2000–2023 built from them (2000–2008 estimated from billed totals) was tried as a model input, as "same month last year": worse than without (development CRPS 2.69 / 4.58 / 6.18 against 2.61 / 4.39 / 5.90). Demand rises every year, so each forecast year lies outside what the trees have seen. Not used in the model; the files are useful for the report. No transfer data before 2014 was found.
  - **Tests on GitHub (item 6).** `.github/workflows/tests.yml` runs pytest on every push; data-dependent tests skip themselves there.
  - **Forecast bias (item 7).** Scaling the archived deterministic forecasts to ERA5 (factors 0.89–1.08, estimated only from days already verified at forecast time) changes nothing measurable; left switched off (`correct_bias`). Ensemble and EC46 still cannot be checked.
  - **ERA5 delay (item 8).** The test hindcast now takes the last 5 days before each forecast day from one-day-ahead forecasts instead of ERA5. Scores are unchanged, so the earlier simplification was harmless. 516 forecast days (was 523) now use issued forecasts.
  - **Worth of the issued 7-day forecast:** without it (ESP only) the test MAE is 4.3 / 8.1 / 9.9; with it 3.7 / 7.4 / 9.8.
  - **Band calibration (item 8).** `hindcast.widen` stretches each path around the median, growing to 1.15 at day 90; the factor was fitted on 2022–2023 (coverage 81% / 81% / 80%). Test coverage is now 78% / 73% / 71% (was 75% / 70% / 68%).
  - **Current test-period numbers (replace those of the M7 entry):** MAE 3.65 / 7.40 / 9.83, CRPS 2.66 / 5.47 / 7.45. Warning on days still at or above 30%: AUC 0.96 / 0.94 / 0.90; at alarm level 0.5 recall 46% / 43% / 44%, precision 100% / 60% / 53%. Lead time at 90 days, alarm 0.5 / 0.2: 8 Nov 2024: 21 / 42; 27 Sep 2025: 40 / 64. Tables and figures regenerated.
- 2026-12-19 (evening): **M9: the Streamlit app runs locally.** `app/streamlit_app.py` with the three pages of section 2 item 9.
  - `reservoir.forecast` was rebuilt around a `Bundle` (weather scenarios, fixed model-error tracks, reference consumption and transfers of the same days last year). `compute_paths` recomputes all 500 paths under a scenario in about 0.3 s; `export_app_data` writes `app/data/` (6 MB: model, bundle, recent record, hindcast tables), the only thing the app reads.
  - Scenario page: consumption −20…+10%, transfers ±50%, rainfall ×0.5…×1.5. "Days gained" = change of the median level after 90 days, expressed in days of city consumption. Example from 18 Dec 2026: consumption −20% gives +2.8 points, about 10 days.
  - "Days of water" on the Today page is stored volume divided by the last 7 days' mean consumption (215 days on 18 Dec 2026), labelled as valid only without rain and transfers.
  - Checked with Streamlit's test runner (no exceptions, sliders react) and with screenshots of all three pages.
  - **Not done:** hosting on Hugging Face Spaces (needs an account and the repository to be pushed) and the daily refresh of `app/data/` there. Locally the cron job rebuilds the tables and the forecast after each collection.

- 2026-12-19 (night): **Assignment 2 report drafted.** `scripts/build_assignment2_report.py` writes `docs/assignment2_report_draft.docx` (19 pages, 16 figures, 5 tables) in the template's section order. The numbers in the text are read from `reports/tables/` and the processed data when the script runs, so the report follows the latest pipeline run; fixed facts (cleaning rules, seasonal cycle, autocorrelation) are the ones verified in M2.
  - Stated openly in the report: the assignment-1 rainfall trend was a product switch; consumption and transfers are a water-balance assumption, not a learned effect; the warning is about as good as the historical-change ensemble in the test period; the attempted model improvement failed on the test years; only four crossings and many unpublished days after February 2024.
  - **For the team to do by hand:** read and edit the draft (it is a draft, in our words where needed), add screenshots of the app if wanted, and check the reference list against assignment 1.
  - The daily script now also rebuilds the processed tables and the forecast after each collection.
- 2026-12-19 (night, continued): **Wayback retry finished.** 118 more İSKİ responses saved (259 files in `data/raw/iski/wayback/`); 217 still fail with HTTP 503 from the Internet Archive and can be retried another day (`uv run python -m reservoir.collect.wayback` skips what is present). Most new files repeat days we already had: published days after 19 Feb 2024 rose only from 553 to 556 (132 İSKİ, 270 news, 154 third party), 386 interpolated, 91 missing. Hindcast, forecast, figures and the report were rerun; test MAE is now 3.68 / 7.38 / 9.77 and CRPS 2.68 / 5.44 / 7.41 (coverage 78% / 73% / 72%). The remaining gap can only be closed by a data request to İSKİ or İBB.
- 2026-12-21: **Gap after Feb 2024 filled with lower-trust newspaper readings; daily collection repaired.**
  - **Sources checked.** No open dataset exists past Feb 2024. Fotomaç publishes a daily article (891 found in the Internet Archive index; 192 downloaded so far, `collect_fotomac` resumes, about 30 s per file because the archive throttles). A friend of the team supplied `data/raw/compiled/istanbul_daily_2024-02_to_2026-12_complete_v3.csv` (1,034 rows, 754 real and 280 interpolated by its author). Cumhuriyet, Milliyet, Hürriyet and NTV do not allow automated crawlers in robots.txt, so those sites are not fetched by our collectors.
  - **Accuracy of the file, measured on 88 İSKİ days:** 74% equal within 0.06 points, mean difference 0.10, largest 2.11. Typical fault: the previous day's value under the next date (about 18% of rows); a few gross errors (16 Apr 2024: 74.52 against 81.07); 7 rows hold the Ömerli value as the total. Fotomaç has the same lag problem (wrong on 2 of 4 days inspected by hand). Neither qualifies as `news`.
  - **Decision (reversible):** new label `news_compiled`, flag `single_news_reading`, lowest priority, totals only. Screening in `clean/backfill.load_compiled` (rules in `data/README.md`); 41 readings rejected (25 outside the range of the trusted values around them, 9 file/Fotomaç disagreements, 7 Ömerli values). After screening: mean difference to İSKİ 0.06, largest 0.45 (83 shared days). **Not in `features.OBSERVED_SOURCES`:** no training, no scoring on these days.
  - **Coverage of the 1,035 days 20 Feb 2024 – 20 Dec 2026:** 560 trusted (İSKİ 136, news 270, third party 154), 368 single news readings, 107 interpolated, 0 missing (was 556 / 386 interpolated / 91 missing).
  - **Scores.** Standard test hindcast (trusted days only): MAE 3.66 / 7.42 / 10.01, CRPS 2.68 / 5.51 / 7.57, coverage 78% / 72% / 72%; lead time at 90 days, alarm 0.5: 8 Nov 2024: 21 days, 27 Sep 2025: 35 days. Sensitivity run that also scores on the single readings (`reports/tables/hindcast_scores_with_single_news_readings.csv`, more than twice the forecast days): 4.15 / 7.31 / 10.00, CRPS 3.08 / 5.34 / 7.19; the model still beats every baseline at each horizon.
  - **Still to review:** +9.86 points on 31 Mar 2026 (İSKİ value after a single reading that repeats the day before; 30 mm of rain fell on 30 Mar, so the rise is real but probably spread over two days) and +4.90 on 5 Nov 2026 (single reading).
  - **Daily collection.** The laptop was off from 20 Dec 05:06 to 21 Dec 13:07, so **the forecasts issued on 20 Dec were not saved and cannot be recovered.** On catching up the forecast step failed; causes fixed: the weather collectors now run every day (were Monday only), `previous_runs` asks only for the newest days (the whole-year request was refused with HTTP 429), `clean.forecast_archive` is now a step of the daily script (nothing rebuilt its table before), each step is retried once, and `scenarios.known_weather` fills the ERA5 delay with the shortest available lead.
  - **Next:** let the Fotomaç download finish (about 700 files, six hours) for more two-source confirmations; push when write access exists; a machine that is always on (or a hosted schedule after the push) for the daily collector.
- 2026-12-21 (later): **Finalisation pass: app, reproducibility, deployment, README, presentation.**
  - **App.** New expander "What is moving the forecast over the next 30 days?" (`forecast.explain_paths`: LightGBM's own SHAP split at every roll-out step, averaged over paths, grouped into rain, rain minus evaporation, evaporation and temperature, storage level, time of year); this is the per-forecast attribution of section 2 item 8. Accuracy figures in the app are read from `app/data/hindcast_scores.csv` (they were typed in before). New page "About and limits". `requirements.txt` was incomplete (scikit-learn and statsmodels are imported by modules the app loads); found by running the app in a fresh environment, fixed.
  - **Fresh clone rebuilds everything.** The İBB files are now in git, and the figures read from news articles are kept in `data/interim/news_readings.csv`, `fotomac_readings.csv`, `news_rejected.csv` (the article pages stay local). Checked: clone, `uv sync`, build, forecast, tests give identical tables and forecast.
  - **Deployment prepared, not live.** `.github/workflows/daily.yml` (collect, rebuild, forecast, commit, optional upload to a Hugging Face Space; never run on GitHub because nothing is pushed), `deploy/space/` (Dockerfile; image built and the app opened in it locally), `scripts/build_space.sh`, guide in `docs/deployment.md`. Unknown until the first run: whether İSKİ answers GitHub's servers.
  - `scripts/daily_collect.sh` lacked the `clean.forecast_archive` step that the previous entry claimed; added now.
  - **Presentation draft:** `docs/final_presentation_draft.pptx`, 7 slides in the course's order (Problem, Data, Model, Live demo, Impact and limits) with speaker notes; built by `scripts/presentation_data.py` and `scripts/build_presentation.js` (pptxgenjs) from the tables, so it follows the latest run.
  - **Left for the team:** (1) write access to the team repository, then `git push` and switch on the workflow permissions; (2) create the Hugging Face Space and add `HF_TOKEN` / `HF_SPACE`; (3) the team reads and edits the report draft and the slides, checks the references; (4) rehearse the five minutes with the live app.
  - **Left for code, optional:** rerun build, hindcast, plots, report and slides after the Fotomaç download ends; review the two jumps of the previous entry; SEAS5 reweighting; bias check of ensemble and EC46 once enough daily forecasts are archived.

- 2026-12-21 (evening): **Pushed to the team repository** (`edasaruhan/SIC_AI_20_Capstone_Group_5`, branch `main`). The brief moved from the repository root to `docs/project_brief.md`.
  - **Bug found by the first test run on GitHub:** the `holidays` package names holidays in the machine's language, so on a server without an English locale `features.bayram_days` returned nothing and `is_bayram` would have been 0 on every day. English names are now requested explicitly; results on the development machine are unchanged (its locale was English). Tests pass on GitHub.
  - **Still open:** the "daily update" workflow has not run yet (needs "Read and write permissions" for Actions in the repository settings, then one manual run); Hugging Face Space; the Fotomaç download is still running.
- 2026-12-21 (night): **Hosting changed to Streamlit Community Cloud** (Bora's decision; section 2 item 9 updated). Hugging Face now offers Docker and Gradio Spaces only on a paid plan. Streamlit Community Cloud reads `requirements.txt`, `packages.txt` (new: `libgomp1` for LightGBM) and `app/streamlit_app.py` from the repository and refreshes on every push, so no token is needed. Steps in `docs/deployment.md`. **Not deployed yet:** the service lets only a repository admin deploy, so the repository owner has to do it, or a fork is deployed. The brief was also reworded as a team document.
- 2026-12-21 (night): **The app is live** at https://istanbul-reservoir-foresight.streamlit.app, deployed by Bora on Streamlit Community Cloud from his fork `CagilciBora/SIC_AI_20_Capstone_Group_5` (the service lets only a repository admin deploy). It refreshes when the fork's `main` changes, so pushes go to both the team repository and the fork. Still open: the "daily update" workflow in the team repository (owner has to allow write permission for Actions), without which the forecast only moves when someone pushes.
- 2026-12-21 (night): **Assignment 2 report completed:** `docs/assignment2_report.docx` (was `assignment2_report_draft.docx`), 20 pages, 19 figures, 5 tables, headings as in the course template. New: three screenshots of the app (Today, Scenario at −20% consumption, Replay of 30 July 2025), taken by `scripts/presentation_data.py --screenshot`. The daily update now runs as a GitHub workflow in Bora's fork, which the hosted app follows.
