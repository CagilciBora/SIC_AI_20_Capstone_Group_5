"""Collector for dolulukorani.com, a site that republishes official dam figures.

Its public history endpoint returns a daily capacity-weighted Istanbul total
to one decimal (licence CC BY 4.0, attribution "dolulukorani.com"). It is a
third party, not İSKİ, so its values are used only where no İSKİ or news
value exists, and are marked `third_party`.

The raw response is saved unchanged to data/raw/third_party/dolulukorani/.
Run with:

    uv run python -m reservoir.collect.dolulukorani
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import requests

from reservoir import config

HISTORY_URL = "https://www.dolulukorani.com/api/v1/provinces/istanbul/history"
MAX_DAYS = 1100  # the endpoint caps the request at this value
USER_AGENT = "istanbul-reservoir-foresight (student research project)"
RAW_DIR = config.RAW / "third_party" / "dolulukorani"


def collect(raw_dir: Path = RAW_DIR) -> Path:
    """Save one response with the longest history the endpoint gives."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        HISTORY_URL, params={"days": MAX_DAYS}, headers={"User-Agent": USER_AGENT}, timeout=60
    )
    response.raise_for_status()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = raw_dir / f"{stamp}__history.json"
    path.write_bytes(response.content)
    return path


def main() -> None:
    import json

    path = collect()
    payload = json.loads(path.read_text(encoding="utf-8"))
    days = [row["date"] for row in payload["data"]]
    print("saved", path.relative_to(config.ROOT))
    print(f"daily list: {len(days)} days, {min(days)} to {max(days)}")
    print("stated source:", payload.get("source"))


if __name__ == "__main__":
    main()
