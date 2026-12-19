# Data

Nothing in `data/raw/` is ever edited by hand or by code. Collectors save the
raw response first; parsers read from `raw/` and write to `interim/` and
`processed/`, which can always be rebuilt.

## Folders

| Folder | Content | In git? |
|---|---|---|
| `raw/ibb/` | Files from the İBB Open Data Portal (data.ibb.gov.tr) | CSV files only |
| `raw/open_meteo/` | Open-Meteo daily weather for the two grid points | Yes (CSV) |
| `raw/iski/`, `raw/edevlet/`, `raw/news/` | Raw responses for the period after 19 Feb 2024 | CSV files only |
| `interim/` | Parsed, not yet merged tables | No |
| `processed/` | Final tables used by the models and the app | No |

## Manual drop

The İBB, İSKİ and e-Devlet sites may not answer from outside Türkiye. Anyone
who can reach them downloads the files and places them, unchanged, in the
matching `raw/` folder. `raw/ibb/PUT_IBB_FILES_HERE.md` lists the five İBB
datasets. The XLSX files are not in git, so they must be dropped in once per
machine.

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

The backfill after 19 Feb 2024 (milestone 3) and the weather fetcher
(milestone 4) are added here when they exist.
