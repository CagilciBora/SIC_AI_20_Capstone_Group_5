"""Collector for daily news articles that republish İSKİ's dam figures.

BirGün publishes an article on most days whose address contains the date,
e.g. `.../istanbul-guncel-baraj-doluluk-orani-24-mart-2025-...-609840`.
The newspaper has no listing of these articles, so their addresses are taken
from the Wayback Machine's index (which only lists addresses it has seen;
days it never saw are simply absent). Each article is then downloaded from
the newspaper itself and saved unchanged to data/raw/news/birgun/.

Run with (resumable; files already present are skipped):

    uv run python -m reservoir.collect.news
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

from reservoir import config

CDX_URL = "http://web.archive.org/cdx/search/cdx"
BIRGUN_PREFIX = "birgun.net/haber/istanbul-guncel-baraj-doluluk-orani*"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36"
)
PAUSE_SECONDS = 2.5


def clean_address(original: str) -> str:
    """Canonical https address without query string or tracking parameters."""
    address = re.sub(r"^https?://", "", original.strip()).split("?")[0].split("#")[0]
    address = re.sub(r"^(www\.)?birgun\.net(:\d+)?", "www.birgun.net", address)
    return "https://" + address.rstrip("/")


def article_id(address: str) -> str | None:
    """The numeric id that ends a BirGün article address."""
    match = re.search(r"-(\d{5,})$", address)
    return match.group(1) if match else None


def list_articles(session: requests.Session) -> list[str]:
    """Addresses of all daily dam articles the Wayback index knows about."""
    response = session.get(
        CDX_URL,
        params={"url": BIRGUN_PREFIX, "output": "json", "fl": "original", "collapse": "urlkey"},
        timeout=180,
    )
    response.raise_for_status()
    addresses = {clean_address(row[0]) for row in response.json()[1:]}
    return sorted(a for a in addresses if article_id(a))


def collect(raw_dir: Path = config.RAW_NEWS / "birgun") -> dict:
    """Download every listed article not yet on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    index_path = raw_dir / "index.json"
    known = set(json.loads(index_path.read_text(encoding="utf-8"))) if index_path.exists() else set()
    try:
        known |= set(list_articles(session))
    except requests.RequestException as error:
        print("could not refresh the article list, using the saved one:", error)
    index_path.write_text(json.dumps(sorted(known), indent=1), encoding="utf-8")

    counts = {"listed": len(known), "already_present": 0, "downloaded": 0, "failed": 0}
    for address in sorted(known):
        path = raw_dir / f"{article_id(address)}.html"
        if path.exists():
            counts["already_present"] += 1
            continue
        try:
            response = session.get(address, timeout=40)
            response.raise_for_status()
        except requests.RequestException as error:
            counts["failed"] += 1
            print("failed", address, error, flush=True)
        else:
            path.write_bytes(response.content)
            counts["downloaded"] += 1
        time.sleep(PAUSE_SECONDS)
    return counts


def main() -> None:
    print(collect())


if __name__ == "__main__":
    main()
