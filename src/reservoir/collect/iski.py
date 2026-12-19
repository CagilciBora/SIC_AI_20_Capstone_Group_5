"""Collector for the public İSKİ dam-occupancy page.

The page (https://iski.istanbul/baraj-doluluk/) is a JavaScript app that
loads its numbers from İSKİ's API. Calling that API directly is refused, so
this collector opens the public page in a real browser, exactly as a visitor
would, and saves every JSON response the page receives.

Raw responses are written unchanged to data/raw/iski/<UTC timestamp>/ before
anything is parsed. Run with:

    uv run python -m reservoir.collect.iski
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from reservoir import config

PAGE_URL = "https://iski.istanbul/baraj-doluluk/"
API_MARKER = "/api/iski/baraj/"
DAM_SELECT = "select.chart-select"
DAM_TAB_TEXT = "BARAJ DETAY GRAFİKLERİ"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36"
)


def _filename(url: str) -> str:
    """Turn an API URL into a safe file name, e.g. `gunlukOzet_v2.json`."""
    tail = url.split(API_MARKER, 1)[1]
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", tail).strip("_") + ".json"


def collect(raw_dir: Path = config.RAW_ISKI, wait_ms: int = 8000, dam_wait_ms: int = 2500) -> Path:
    """Open the page once and save every API response it receives.

    Returns the folder that holds the raw responses and a `manifest.json`
    listing the URL, HTTP status and file of each one.
    """
    from playwright.sync_api import sync_playwright

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = raw_dir / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, dict] = {}  # keyed by URL: the page repeats some requests

    def on_response(response) -> None:
        if API_MARKER not in response.url:
            return
        entry = {"url": response.url, "method": response.request.method, "status": response.status}
        try:
            body = response.body()
        except Exception as error:  # the body can be gone if the page navigates away
            entry["error"] = str(error)
        else:
            name = _filename(response.url)
            (out_dir / name).write_bytes(body)
            entry["file"] = name
            entry["bytes"] = len(body)
        manifest[response.url] = entry

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_context(user_agent=USER_AGENT, locale="tr-TR").new_page()
        page.on("response", on_response)
        page.goto(PAGE_URL, wait_until="networkidle", timeout=60_000)
        page.wait_for_timeout(wait_ms)
        # The per-dam charts load one dam at a time: choose each dam in the
        # page's own drop-down so the page requests its data.
        page.get_by_text(DAM_TAB_TEXT, exact=True).first.click()
        selector = page.locator(DAM_SELECT)
        selector.wait_for(state="visible", timeout=15_000)
        for value in selector.locator("option").evaluate_all("options => options.map(o => o.value)"):
            selector.select_option(value)
            page.wait_for_timeout(dam_wait_ms)
        (out_dir / "page.html").write_text(page.content(), encoding="utf-8")
        browser.close()

    (out_dir / "manifest.json").write_text(
        json.dumps({"collected_utc": stamp, "page": PAGE_URL, "responses": list(manifest.values())}, indent=1),
        encoding="utf-8",
    )
    return out_dir


def main() -> None:
    out_dir = collect()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    print("saved to", out_dir.relative_to(config.ROOT))
    for entry in manifest["responses"]:
        print(f"  {entry['status']}  {entry['method']:4}  {entry.get('bytes', 0):>7} B  {entry.get('file', entry.get('error'))}")


if __name__ == "__main__":
    main()
