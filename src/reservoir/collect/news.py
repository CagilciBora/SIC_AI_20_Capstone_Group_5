"""Collector for daily news articles that republish İSKİ's dam figures.

BirGün publishes an article on most days whose address contains the date,
e.g. `.../istanbul-guncel-baraj-doluluk-orani-24-mart-2025-...-609840`.
Their addresses come from two listings: the newspaper's own "baraj" tag pages
and the Wayback Machine's index. Each article is then downloaded from the
newspaper itself and saved unchanged to data/raw/news/birgun/.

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


TAG_URL = "https://www.birgun.net/etiket/baraj-120"
_ARTICLE_LINK = re.compile(r"/haber/(istanbul-guncel-baraj-doluluk-orani-[a-z0-9-]+-\d{5,})")
_SLUG_YEAR = re.compile(r"-(20\d{2})-istanbul-baraj")


def list_articles_from_tag(session: requests.Session, first_year: int = 2024, max_pages: int = 400) -> list[str]:
    """Addresses of daily dam articles listed on BirGün's "baraj" tag pages.

    The tag pages run from newest to oldest, 24 articles each. Reading stops
    after three pages in a row whose dam articles are all older than
    `first_year`, or at an empty page.
    """
    found: set[str] = set()
    old_pages = 0
    for page in range(1, max_pages + 1):
        response = session.get(TAG_URL, params={"p": page}, timeout=40)
        if response.status_code != 200:
            # The site refuses deep paging after many requests (HTTP 403 seen
            # at page 100). Keep what was listed so far instead of losing it.
            print(f"tag listing stopped at page {page}: HTTP {response.status_code}", flush=True)
            break
        if "/haber/" not in response.text:
            break
        slugs = set(_ARTICLE_LINK.findall(response.text))
        found |= {f"https://www.birgun.net/haber/{slug}" for slug in slugs}
        years = [int(y) for slug in slugs for y in _SLUG_YEAR.findall(slug)]
        old_pages = old_pages + 1 if years and max(years) < first_year else 0
        if old_pages >= 3:
            break
        time.sleep(PAUSE_SECONDS)
    return sorted(found)


def collect(raw_dir: Path = config.RAW_NEWS / "birgun") -> dict:
    """Download every listed article not yet on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    index_path = raw_dir / "index.json"
    known = set(json.loads(index_path.read_text(encoding="utf-8"))) if index_path.exists() else set()
    for lister in (list_articles_from_tag, list_articles):
        try:
            known |= set(lister(session))
        except requests.RequestException as error:
            print(f"{lister.__name__} failed, keeping the saved list:", error)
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


HABERTURK_PREFIX = "haberturk.com/istanbul-baraj-doluluk*"


def list_haberturk(session: requests.Session) -> list[str]:
    """Habertürk's dated dam articles known to the Wayback index.

    Habertürk's robots.txt disallows its tag and search pages, so the Wayback
    index is the only listing used; days it never saw are absent.
    """
    response = session.get(
        CDX_URL,
        params={"url": HABERTURK_PREFIX, "from": "20240101", "output": "json", "fl": "original", "collapse": "urlkey"},
        timeout=180,
    )
    response.raise_for_status()
    addresses = set()
    for row in response.json()[1:]:
        address = re.sub(r"^https?://(www\.)?", "", row[0].strip()).split("?")[0].split("#")[0]
        address = address.removesuffix("-amp").rstrip("/")
        if article_id(address):
            addresses.add("https://www." + address)
    return sorted(addresses)


def collect_haberturk(raw_dir: Path = config.RAW_NEWS / "haberturk") -> dict:
    """Download every listed Habertürk article not yet on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    index_path = raw_dir / "index.json"
    known = set(json.loads(index_path.read_text(encoding="utf-8"))) if index_path.exists() else set()
    try:
        known |= set(list_haberturk(session))
    except requests.RequestException as error:
        print("list_haberturk failed, keeping the saved list:", error)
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
    print("birgun", collect())
    print("haberturk", collect_haberturk())


if __name__ == "__main__":
    main()
