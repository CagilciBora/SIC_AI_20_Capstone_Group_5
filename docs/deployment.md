# Hosting the app and the daily update

Two things have to run outside a laptop: the daily collection (today's weather forecasts cannot be
downloaded later) and the app. Both are prepared; each needs a few clicks by a person with the right account.

## 1. Daily update on GitHub Actions

File: `.github/workflows/daily.yml`. Twice a day it runs `scripts/daily_collect.sh` (collect, rebuild,
forecast), and commits the new raw files and `app/data/`; the hosted app (step 2) picks the commit up by itself.

Set up once, by someone with admin rights on the repository:

1. Settings > Actions > General > Workflow permissions: choose "Read and write permissions".
2. Actions tab > "daily update" > "Run workflow" to try it by hand. Read the log of the step
   "Collect, rebuild, forecast".

What to look for in the first run:

- `FAILED: reservoir.collect.iski` means İSKİ refuses GitHub's servers (they are outside Türkiye). The run
  still succeeds: the daily level then comes from dolulukorani.com (one decimal). In that case keep running
  `uv run python -m reservoir.collect.iski` on a machine in Türkiye at least every two weeks and commit the
  new folder under `data/raw/iski/`; İSKİ's page shows the last 14 days.
- The run fails only if today's forecasts could not be saved or the forecast could not be made.

Once the workflow runs, remove the cron line on the laptop (`crontab -e`) or pull before each local run;
otherwise both write the same files and the next `git pull` reports conflicts.

Not tested: the workflow has not run on GitHub yet, because nothing could be pushed so far. Its steps were
run locally from a fresh clone of the repository (build, forecast and tests give identical results).

## 2. The app on Streamlit Community Cloud

Hugging Face Spaces was the first plan, but since December 2026 a Space that runs code (Docker or Gradio)
needs a paid plan. Streamlit Community Cloud is free and reads the app straight from this public repository:
`requirements.txt` (Python packages), `packages.txt` (the system library LightGBM needs) and
`app/streamlit_app.py`. Each push to `main` refreshes the app, so the daily workflow of step 1 keeps it
current without any token.

Only a person with **admin rights on the GitHub repository** can deploy (a rule of Streamlit Community Cloud):

1. Go to share.streamlit.io and sign in with GitHub; allow access to the repository when asked.
2. "Create app" > "Deploy a public app from GitHub".
3. Repository `edasaruhan/SIC_AI_20_Capstone_Group_5`, branch `main`, main file path `app/streamlit_app.py`.
4. Under "Advanced settings" choose Python 3.12. Optionally pick a custom address (App URL).
5. "Deploy". The first build takes a few minutes.

Without admin rights: fork the repository to your own account and deploy the fork the same way. The fork
only shows new forecasts after "Sync fork" on GitHub, so do that before a demo.

A free app goes to sleep after some days without visitors and takes about a minute to wake up; open it
before a demo.

Deployed on 21 December 2026 from the fork `CagilciBora/SIC_AI_20_Capstone_Group_5` at
https://istanbul-reservoir-foresight.streamlit.app. The fork has to receive each new commit (a push to it, or "Sync fork" on
GitHub) for the app to refresh.

## 3. Running the app in a container (optional)

`deploy/space/Dockerfile` builds an image with the app; it also fits a Hugging Face Docker Space, should the
team take a paid plan (the workflow uploads to one if the secret `HF_TOKEN` and the variable `HF_SPACE` exist).

```bash
bash scripts/build_space.sh /tmp/space
docker build -t reservoir-foresight /tmp/space
docker run --rm -p 7860:7860 reservoir-foresight     # then open http://localhost:7860
```
