# Data

Nothing in `data/raw/` is ever edited by hand or by code. Collectors save the
raw response first; parsers read from `raw/` and write to `interim/` and
`processed/`, which can always be rebuilt.

## Folders

| Folder | Content | In git? |
|---|---|---|
| `raw/ibb/` | Files from the İBB Open Data Portal (data.ibb.gov.tr) | Yes |
| `raw/open_meteo/` | Open-Meteo daily weather for the two grid points | Yes (CSV) |
| `raw/iski/`, `raw/third_party/`, `raw/compiled/` | Raw responses and files for the period after 19 Feb 2024 | Yes |
| `raw/news/` | Saved newspaper articles | No (the pages are not ours to redistribute) |
| `interim/` | Figures read from the saved articles (`news_readings.csv`, `fotomac_readings.csv`, `news_rejected.csv`). Rewritten when articles are present, read when they are not, so a fresh clone can rebuild everything | Yes |
| `processed/` | Final tables used by the models and the app | No |

## Manual drop

The İBB, İSKİ and e-Devlet sites may not answer from outside Türkiye. Anyone
who can reach them downloads the files and places them, unchanged, in the
matching `raw/` folder. `raw/ibb/PUT_IBB_FILES_HERE.md` lists the five İBB
datasets; they are in git.

## Rebuilding

```bash
uv run python -m reservoir.clean.build
```

Parses every historical file in `raw/ibb/` and `raw/open_meteo/` and writes:

| File | Content |
|---|---|
| `processed/storage_daily.parquet` | Per-dam occupancy (%), capacity-weighted total (% and m³), `source`, `flag`; 2000-10-23 to 2024-02-19 |
| `processed/rain_consumption_daily.parquet` | Rain at each dam (mm) and city consumption (m³/day); 2011-01-01 to 2024-02-18 |
| `processed/transfers_monthly.parquet` | Melen and Yeşilçay transfers (m³); 2014 to 2023 |
| `processed/weather_daily.parquet` | Open-Meteo daily weather for both sides |
| `../reports/tables/historical_verification.md` | Every published number from assignment 1 next to the computed value |

Flags used so far: `unit_fixed_pct` (rows stored as 0–100 instead of 0–1),
`corrupt_row_replaced` (25 Dec 2007, linearly interpolated),
`annual_total_split_by_days` and `halfyear_total_split_by_days` (transfers
published only as period totals, spread evenly over the days).

## Collectors (each saves the raw response first; all can be re-run)

| Command | What it collects | Saved to |
|---|---|---|
| `uv run python -m reservoir.collect.iski` | İSKİ's public dam page, read with a browser (run `uv run playwright install chromium` once). Shows only the last 14 days, so run it at least every two weeks | `raw/iski/<UTC time>/` |
| `uv run python -m reservoir.collect.wayback` | Wayback Machine copies of the same İSKİ responses (slow, resumable) | `raw/iski/wayback/` |
| `uv run python -m reservoir.collect.news` | Daily dam articles of BirGün and Habertürk; archived copies of Fotomaç's daily article from the Internet Archive (slow: one file per 30 s, resumable) | `raw/news/<outlet>/` (not in git) |
| (file dropped in by hand) | `istanbul_daily_2024-02_to_2026-12_complete_v3.csv`: daily totals a teammate's friend compiled from newspaper pages, 20 Feb 2024 – 19 Dec 2026 | `raw/compiled/` (in git) |
| `uv run python -m reservoir.collect.dolulukorani` | dolulukorani.com daily Istanbul total | `raw/third_party/dolulukorani/` |
| `uv run python -m reservoir.collect.open_meteo` | Pure ERA5 for both points and new days for the original weather files | `raw/open_meteo/` |

After collecting, run the build command above. It extends `storage_daily.parquet`
to yesterday and writes `../reports/tables/storage_coverage.md`, which lists the
days per source, the remaining gaps and the values to review.

## Automatic collection

`scripts/daily_collect.sh` runs, in order: today's weather forecasts (lost for good if a day is missed), the
İSKİ page, the third-party list, ERA5 and the archive of past forecasts; then it rebuilds the tables and the
forecast. Each step is tried twice; the log is in `logs/`. Two ways to schedule it:

- GitHub Actions: `.github/workflows/daily.yml` runs it twice a day and commits the new files
  (see `docs/deployment.md`). This does not depend on anybody's laptop.
- A machine in Türkiye (needed if İSKİ refuses GitHub's servers), in the crontab:

```
30 9,19 * * * "<project folder>/scripts/daily_collect.sh"
```

## Lower-trust readings (`source = news_compiled`)

The hand-compiled file in `raw/compiled/` and the archived Fotomaç articles are not exact enough to count as
published values (about one row in four is off, mostly by carrying the previous day's number). `clean/backfill.py`
uses them only for days that no trusted source covers, and only after screening: the file's own interpolated rows,
rows copied from dolulukorani.com and rows whose total is really the Ömerli value are dropped; days on which the file
and Fotomaç disagree are dropped; a value must lie within 0.5 points of the range of the nearest trusted readings
before and after it. These days carry `flag = single_news_reading`. They fill the series for display and for the
starting level of a forecast, but they are **not** in `features.OBSERVED_SOURCES`: the model is not trained on them
and forecasts are not scored against them. Rejected readings are listed in `reports/tables/storage_coverage.md`.
