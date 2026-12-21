# Hosting the app and the daily update

Two things have to run outside a laptop: the daily collection (today's weather forecasts cannot be
downloaded later) and the app. Both are prepared; each needs a few clicks by a person with the right account.

## 1. Daily update on GitHub Actions

File: `.github/workflows/daily.yml`. Twice a day it runs `scripts/daily_collect.sh` (collect, rebuild,
forecast), commits the new raw files and `app/data/`, and publishes the app if step 2 is set up.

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

## 2. The app on Hugging Face Spaces

The Space runs a Docker image (`deploy/space/Dockerfile`): Python 3.12, the packages in `requirements.txt`,
the app, the `reservoir` package and `app/data/`. The image was built and opened locally.

1. On huggingface.co: New Space, SDK "Docker" (blank template), public. Note its name, for example
   `your-name/istanbul-reservoir-foresight`.
2. First upload, by hand:

   ```bash
   bash scripts/build_space.sh /tmp/space
   git clone https://huggingface.co/spaces/your-name/istanbul-reservoir-foresight /tmp/space-repo
   cp -r /tmp/space/. /tmp/space-repo/
   cd /tmp/space-repo && git add -A && git commit -m "First version" && git push
   ```

   (`git push` asks for the Hugging Face user name and a write token as password.)
3. Automatic refresh: in the GitHub repository add the secret `HF_TOKEN` (a Hugging Face token with write
   access) and the variable `HF_SPACE` (the Space name). The daily workflow then uploads the fresh files
   after each run.

A free Space sleeps when nobody visits it and takes about a minute to wake up; open it before a demo.

## 3. Running the same image locally

```bash
bash scripts/build_space.sh /tmp/space
docker build -t reservoir-foresight /tmp/space
docker run --rm -p 7860:7860 reservoir-foresight     # then open http://localhost:7860
```
