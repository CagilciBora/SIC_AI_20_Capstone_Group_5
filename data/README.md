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

The rebuild commands are added here as each pipeline step is implemented
(historical pipeline in milestone 2, backfill in milestone 3, weather in
milestone 4).
