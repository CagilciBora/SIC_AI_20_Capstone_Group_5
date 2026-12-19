"""Collector for Wayback Machine copies of İSKİ's dam data.

The live İSKİ page only shows the last 14 days. The Internet Archive has, on
some days since 2024, saved the same JSON responses the page receives. Each
copy is an official İSKİ response as it was on the capture day, so together
they recover part of the period after 19 Feb 2024.

Raw copies are saved unchanged to data/raw/iski/wayback/ as
`<capture timestamp>__<endpoint>.json`; files already present are skipped,
so the command can be re-run. Run with:

    uv run python -m reservoir.collect.wayback
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from reservoir import config
from reservoir.collect.iski import API_MARKER, _filename

CDX_URL = "http://web.archive.org/cdx/search/cdx"
API_PREFIX = "iskiapi.iski.istanbul/api/iski/baraj*"
RAW_URL = "https://web.archive.org/web/{timestamp}id_/{original}"  # id_ = body as captured
USER_AGENT = "istanbul-reservoir-foresight (student research project)"
PAUSE_SECONDS = 2.0


def list_captures(session: requests.Session, since: str = "20240101") -> list[dict]:
    """All successful captures of İSKİ dam endpoints since `since` (YYYYMMDD)."""
    response = session.get(
        CDX_URL,
        params={
            "url": API_PREFIX,
            "from": since,
            "output": "json",
            "fl": "timestamp,original,statuscode",
            "filter": "statuscode:200",
        },
        timeout=120,
    )
    response.raise_for_status()
    rows = response.json()
    return [dict(zip(rows[0], row)) for row in rows[1:]]


# The archive answers slowly (tens of seconds per file), so the endpoints
# that carry daily series are fetched first.
_FIRST = (
    "sonOnDortGunDoluluk",
    "sonOndortGundeVerilenSu",
    "sonBirYildakiAySonlariDoluluk",
    "gunlukOzet",
    "listesi",
    "sonGunDolulukOraniYillaraGore",
    "sonGunMevcutSuYillaraGore",
    "melenveYesilcay",
)


def _priority(capture: dict) -> tuple[int, str]:
    for rank, name in enumerate(_FIRST):
        if f"/{name}" in capture["original"]:
            return rank, capture["timestamp"]
    return len(_FIRST), capture["timestamp"]


def collect(raw_dir: Path = config.RAW_ISKI / "wayback") -> dict:
    """Download every capture not yet on disk. Returns counts of what happened."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    captures = list_captures(session)
    (raw_dir / "cdx_index.json").write_text(json.dumps(captures, indent=1), encoding="utf-8")

    counts = {"listed": len(captures), "already_present": 0, "downloaded": 0, "failed": 0}
    for capture in sorted(captures, key=_priority):
        if API_MARKER not in capture["original"]:
            continue
        path = raw_dir / f"{capture['timestamp']}__{_filename(capture['original'])}"
        if path.exists():
            counts["already_present"] += 1
            continue
        url = RAW_URL.format(timestamp=capture["timestamp"], original=capture["original"])
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()
        except requests.RequestException as error:
            counts["failed"] += 1
            print("failed", capture["timestamp"], capture["original"], error)
        else:
            path.write_bytes(response.content)
            counts["downloaded"] += 1
            print("saved", path.name, flush=True)
        time.sleep(PAUSE_SECONDS)
    return counts


def main() -> None:
    print(collect())


if __name__ == "__main__":
    main()
