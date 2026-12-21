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

import calendar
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


FOTOMAC_ADDRESS = re.compile(r"/haberler/(20\d{2})/(\d{2})/(\d{2})/([a-z0-9-]+)$")


def fotomac_file_name(address: str) -> str | None:
    """`2025-08-12__<slug>.html` for a dated Fotomaç address."""
    match = FOTOMAC_ADDRESS.search(address)
    return f"{match[1]}-{match[2]}-{match[3]}__{match[4][:120]}.html" if match else None


def list_fotomac(session: requests.Session, last_year: int | None = None) -> dict[str, str]:
    """Fotomaç's daily Istanbul dam articles in the Wayback index: address -> capture time.

    The addresses carry the publication day, e.g.
    `/haberler/2025/08/12/baraj-doluluk-istanbul-baraj-doluluk-oranlari-iski-12-agustos`.
    Fotomaç later redirects most of these addresses to a newer article, so the
    archived copy is what gets downloaded. The article is updated during its
    day, so the last capture made on the publication day (Istanbul time) is
    chosen, or else the first one after it.
    """
    last_year = last_year or time.gmtime().tm_year
    captures: dict[str, list[str]] = {}
    for year in range(2024, last_year + 1):
        response = session.get(
            CDX_URL,
            params={
                "url": f"fotomac.com.tr/haberler/{year}/*", "output": "json", "fl": "timestamp,original",
                "filter": ["original:.*baraj.*", "statuscode:200"],
            },
            timeout=300,
        )  # fmt: skip
        response.raise_for_status()
        for stamp, original in response.json()[1:]:
            address = re.sub(r"^https?://(www\.)?", "", original.strip()).split("?")[0].split("#")[0]
            address = "https://www." + re.sub(r"/amp$", "", address.rstrip("/"))
            if re.search(r"istanbul|iski", address) and FOTOMAC_ADDRESS.search(address):
                captures.setdefault(address, []).append(stamp)
        time.sleep(PAUSE_SECONDS)

    chosen = {}
    for address, stamps in captures.items():
        year, month, day, _ = FOTOMAC_ADDRESS.search(address).groups()
        # Istanbul is three hours ahead of the index's UTC stamps.
        day_start = f"{year}{month}{day}000000"
        local = sorted((_shift_hours(s, 3), s) for s in stamps)
        same_day = [s for shifted, s in local if shifted[:8] == day_start[:8]]
        later = [s for shifted, s in local if shifted >= day_start]
        if same_day or later:
            chosen[address] = same_day[-1] if same_day else later[0]
    return chosen


def _shift_hours(stamp: str, hours: int) -> str:
    moved = time.gmtime(calendar.timegm(time.strptime(stamp, "%Y%m%d%H%M%S")) + hours * 3600)
    return time.strftime("%Y%m%d%H%M%S", moved)


FOTOMAC_FIRST_DAY = "2024-02-20"  # the İBB file covers everything before
ARCHIVE_PAUSE_SECONDS = 30  # the archive answers HTTP 429 when asked faster


def collect_fotomac(
    raw_dir: Path = config.RAW_NEWS / "fotomac", attempts: int = 4, first_days: set[str] | None = None
) -> dict:
    """Download the archived copy of every listed Fotomaç article not yet on disk.

    `index.json` records for each address which capture was saved. Articles
    for `first_days` ("2025-08-01", ...) are fetched before the others, so the
    days still missing from the record arrive first.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    index_path = raw_dir / "index.json"
    known: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    try:
        for address, stamp in list_fotomac(session).items():
            known.setdefault(address, stamp)  # keep the capture already saved
    except (requests.RequestException, ValueError) as error:
        print("listing fotomac failed, keeping the saved list:", error)
    index_path.write_text(json.dumps(dict(sorted(known.items())), indent=1), encoding="utf-8")

    counts = {"listed": len(known), "already_present": 0, "downloaded": 0, "failed": 0}
    first_days = first_days or set()
    order = sorted(known.items(), key=lambda item: (fotomac_file_name(item[0])[:10] not in first_days, item[0]))
    for address, stamp in order:
        path = raw_dir / fotomac_file_name(address)
        if path.name[:10] < FOTOMAC_FIRST_DAY:
            continue
        if path.exists():
            counts["already_present"] += 1
            continue
        for attempt in range(attempts):
            try:
                response = session.get(f"https://web.archive.org/web/{stamp}id_/{address}", timeout=60)
                response.raise_for_status()
            except requests.RequestException as error:
                last_error = error
                time.sleep(300 * (attempt + 1))
            else:
                path.write_bytes(response.content)
                counts["downloaded"] += 1
                break
        else:
            counts["failed"] += 1
            print("failed", address, last_error, flush=True)
        time.sleep(ARCHIVE_PAUSE_SECONDS)
    return counts


def main() -> None:
    print("birgun", collect())
    print("haberturk", collect_haberturk())
    print("fotomac", collect_fotomac())


if __name__ == "__main__":
    main()
