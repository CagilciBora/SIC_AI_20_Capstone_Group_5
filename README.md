# Istanbul Reservoir Foresight

A 90-day probabilistic early-warning forecast of the total storage of Istanbul's
10 drinking-water reservoirs. Samsung Innovation Campus AI course capstone
(SDG 6 and SDG 13), group 5 (`SIC_AI_20_Capstone_Group_5`).

The full project brief, model design and status log are in [docs/project_brief.md](docs/project_brief.md).

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create .venv and install dependencies
uv run pytest    # run the tests
```

## Layout

```
src/reservoir/   package: config, collectors, cleaning, features, models, evaluation
tests/           unit tests
data/            raw, interim and processed data (see data/README.md)
docs/            proposal, project report, assignments
*.docx, *.pdf     course submissions uploaded by the team (repository root)
reports/         generated figures and tables
app/             Streamlit app
notebooks/       EDA and report figures only; logic lives in src/
```

## Status

Milestone 1 (scaffold and environment) is done. See section 9 of docs/project_brief.md
for the current state and the next step.

## The app

```
uv run python -m reservoir.forecast          # today's forecast; also refreshes app/data/
uv run streamlit run app/streamlit_app.py
```

Three pages: **Today** (current level, 90-day fan chart, chance of falling below 30%), **Scenario**
(consumption, transfer and rainfall sliders) and **Replay** (the forecast made on a past day next to
what happened). The app reads only `app/data/`, so it can be hosted without the raw data;
`requirements.txt` lists what a host such as Hugging Face Spaces needs.
