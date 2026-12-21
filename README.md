# Istanbul Reservoir Foresight

A 90-day probabilistic early-warning forecast of the total water stored in Istanbul's ten
drinking-water reservoirs. Samsung Innovation Campus AI course capstone (SDG 6 and SDG 13), Group 5:
Bora Çağılcı, Baran Öztürk, Hilal Asya Akbaş, Efe Taşdelen.

Every day it answers three questions that today's published percentage cannot:

- Where will storage probably be in 30, 60 and 90 days (median and 80% band)?
- How likely is it to fall below 30% of capacity in that time?
- How much would a change in consumption, transfers or rainfall move that?

**Live app:** https://istanbul-reservoir-foresight.streamlit.app

This is a student project, not an official İSKİ or İBB forecast.

## How it works

1. **Data.** Daily storage of the ten reservoirs since 2000 (İBB Open Data), extended past February 2024
   from İSKİ's website, news articles and a site that republishes İSKİ's figure; ERA5 weather and ECMWF
   forecasts from Open-Meteo. Every value carries its source.
2. **Model.** LightGBM predicts the change in total storage from one day to the next, from the weather of
   the last 1 to 90 days, the current level and the time of year.
3. **Roll-out.** The predicted change is added day by day for 90 days, 500 times, each time with a
   different possible weather: ECMWF ensemble members for two weeks, the ECMWF extended range to day 45,
   then the weather of each past year. The spread of the 500 paths is the uncertainty.
4. **Check.** Forecasts were re-made for every past day of 2024 to 2026 using only what was known on that
   day (including the weather forecast issued that day), and compared with what happened.

## Results on the test years (2024 to 2026)

Mean error of the median forecast, in percentage points of storage:

| Method | 30 days | 60 days | 90 days |
|---|---|---|---|
| **LightGBM roll-out (this project)** | **3.7** | **7.4** | **10.0** |
| SARIMAX, calendar only | 4.7 | 8.1 | 10.8 |
| Day-of-year climatology | 5.1 | 9.0 | 11.2 |
| Historical-change ensemble | 5.3 | 9.4 | 11.5 |
| Persistence (no change) | 9.2 | 17.0 | 21.9 |

- The 80% band contained the outcome 78%, 72% and 72% of the time.
- Warning "below 30% within 90 days", raised when the chance reaches 50%: it was on without interruption
  for 21 days before the fall of 8 November 2024 and for 35 days before that of 27 September 2025.
- Stated openly: on days still above 30% the warning caught 41% of the cases at that alarm level, and a
  simple method based on what past years did from the same date warned about as early (38 and 40 days).
  Only four falls below 30% exist in the checked years.

The full account, with the things that did not work, is in
[docs/assignment2_report_draft.docx](docs/assignment2_report_draft.docx) and in the status log of
[docs/project_brief.md](docs/project_brief.md) (section 9).

## Run it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Everything needed is in the repository.

```bash
uv sync                                        # install
uv run python -m reservoir.clean.build         # build the data tables (checks 60 published numbers)
uv run python -m reservoir.clean.forecast_archive
uv run python -m reservoir.forecast            # latest forecast; refreshes app/data/
uv run streamlit run app/streamlit_app.py      # the app
uv run pytest                                  # tests
```

The app has four pages: **Today** (level, 90-day fan chart, chance of falling below 30%, what is moving
the forecast), **Scenario** (consumption, transfer and rainfall sliders), **Replay** (the forecast made on
a past day next to what happened) and **About and limits**.

To redo the evaluation and the figures, see [reports/README.md](reports/README.md). To collect new data,
see [data/README.md](data/README.md). To host the app and schedule the daily update, see
[docs/deployment.md](docs/deployment.md).

## Layout

```
src/reservoir/   collect/ (one collector per source), clean/ (parsing, merging, flags), features.py,
                 models/ (baselines, LightGBM, tuning), scenarios.py, rollout.py, hindcast.py,
                 evaluate.py, explain.py, forecast.py, plots.py
app/             Streamlit app and the small data files it reads
data/            raw files as collected, parsed figures, processed tables (see data/README.md)
reports/         generated figures and tables
scripts/         daily collection, report builder, Space builder
deploy/space/    Dockerfile to run the app in a container (optional)
docs/            proposal, earlier assignments, report draft, deployment guide
tests/           unit tests
```

## Data sources

- İBB Open Data Portal (data.ibb.gov.tr): reservoir levels, capacities, rain gauges, consumption, transfers.
- İSKİ (iski.istanbul): daily levels and water supplied.
- Open-Meteo (open-meteo.com): ERA5 reanalysis and ECMWF forecasts.
- BirGün and Habertürk daily articles, dolulukorani.com, and a hand-compiled list of newspaper readings
  for days İSKİ's page no longer shows. Only the figures are kept here, not the articles.
