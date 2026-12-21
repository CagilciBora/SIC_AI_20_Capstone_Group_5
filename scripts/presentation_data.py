"""Numbers and the app screenshot for the final presentation.

    uv run python scripts/presentation_data.py [--screenshot]

Writes reports/tables/presentation_data.json from the processed data and the
hindcast tables. With --screenshot it also starts the app for a moment and
saves reports/figures/app_today.png (needs `playwright install chromium`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pandas as pd

from reservoir import config, features

TABLES = config.ROOT / "reports" / "tables"
MODEL = "LightGBM roll-out"


def numbers() -> dict:
    storage = pd.read_parquet(config.PROCESSED / "storage_daily.parquet")
    monthly = storage["total_pct"].resample("MS").mean().dropna().round(1)
    after = storage[storage.index > "2024-02-19"]
    counts = after["source"].fillna("missing").value_counts()
    scores = pd.read_csv(TABLES / "hindcast_scores.csv")
    scores = scores[scores["period"].str.startswith("test")]
    lead = pd.read_csv(TABLES / "warning_lead_times.csv")
    lead = lead[(lead["horizon"] == 90) & lead["period"].str.startswith("test")]
    trade = pd.read_csv(TABLES / "warning_trade_off_above_threshold.csv")
    alarm = trade[trade["period"].str.startswith("test") & (trade["model"] == MODEL) & (trade["alarm_at"] == 0.5) & (trade["horizon"] == 90)].iloc[0]
    level = storage["total_pct"].dropna()
    low = level["2025"].idxmin()
    return {
        "monthly": {"labels": [d.strftime("%Y-%m") for d in monthly.index], "values": monthly.tolist()},
        "coverage": {
            "trusted": int(after["source"].isin(features.OBSERVED_SOURCES).sum()),
            "single": int(counts.get("news_compiled", 0)),
            "interpolated": int(counts.get("interpolated", 0)),
            "missing": int(counts.get("missing", 0)),
            "days": int(len(after)),
        },
        "mae": {name: part.set_index("horizon")["mae"].round(1).to_dict() for name, part in scores.groupby("model")},
        "coverage80": scores[scores["model"] == MODEL].set_index("horizon")["coverage_80"].round(2).to_dict(),
        "n_forecasts": int(scores.loc[scores["model"] == MODEL, "n"].max()),
        "lead": {f"{r.crossing}|{r.model}": int(r.lead_days) for r in lead.itertuples()},
        "recall90": round(float(alarm["recall"]), 2),
        "precision90": round(float(alarm["precision"]), 2),
        "low_2025": [str(low.date()), round(float(level[low]), 1)],
        "last": [f"{level.index[-1]:%-d %B %Y}", round(float(level.iloc[-1]), 1)],
    }


def screenshot() -> None:
    from playwright.sync_api import sync_playwright

    app = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(config.ROOT / "app" / "streamlit_app.py"),
         "--server.headless", "true", "--server.port", "8766"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(8)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
            page.goto("http://localhost:8766")
            page.wait_for_selector("text=Total storage", timeout=90_000)
            page.wait_for_timeout(5000)
            figures = config.ROOT / "reports" / "figures"
            clip = {"x": 40, "y": 100, "width": 1200, "height": 760}
            page.screenshot(path=str(figures / "app_today.png"), clip=clip)
            # Scenario page with consumption moved to -20%, and the Replay page (used in the report).
            page.get_by_role("tab", name="Scenario").click()
            page.wait_for_timeout(1500)
            slider = page.get_by_role("slider").first
            slider.focus()
            for _ in range(40):
                if slider.get_attribute("aria-valuenow") == "-20":
                    break
                page.keyboard.press("ArrowLeft")
                page.wait_for_timeout(150)
            page.wait_for_timeout(4000)
            page.screenshot(path=str(figures / "app_scenario.png"), clip=clip)
            page.get_by_role("tab", name="Replay").click()
            page.wait_for_timeout(5000)
            page.screenshot(path=str(figures / "app_replay.png"), clip=clip)
            browser.close()
    finally:
        app.terminate()


if __name__ == "__main__":
    (TABLES / "presentation_data.json").write_text(json.dumps(numbers(), indent=1), encoding="utf-8")
    print("wrote reports/tables/presentation_data.json")
    if "--screenshot" in sys.argv:
        screenshot()
        print("wrote reports/figures/app_today.png")
