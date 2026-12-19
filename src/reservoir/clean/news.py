"""Parser for BirGün's daily dam articles (data/raw/news/birgun/).

Parsing is deliberately strict. An article is used only when
- its headline names a date, and that date equals the publication date, and
- every statement of the city total in the text gives the same number.
Anything else is rejected with a reason, never guessed.

Output rows use the same columns as `reservoir.clean.iski` so the two can be
compared and merged: the total is given to one decimal and the per-dam values
as whole percentages, exactly as printed.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

from reservoir import config
from reservoir.clean.ibb import canonical_dam
from reservoir.clean.iski import COLUMNS

_MONTHS = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
    "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}  # fmt: skip
_NUMBER = r"(\d{1,3}(?:[.,]\d+)?)"
_HEADLINE_DATE = re.compile(r"(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(20\d{2})")
_TOTAL = re.compile(r"doluluk oranı\s+yüzde\s+" + _NUMBER, re.IGNORECASE)
_DAM = re.compile(
    r"(Alibey|Büyükçekmece|Darlık|Elmalı|Istrancalar|Kazandere|Pabuçdere|Sazlıdere|Terkos|Ömerli)\s*:\s*%\s*" + _NUMBER
)


def _text(page: str) -> str:
    body = re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body)))


def _lower_tr(word: str) -> str:
    return word.replace("I", "ı").replace("İ", "i").lower()


def parse_article(page: str) -> tuple[dict | None, str]:
    """Figures in one article, or (None, reason) when it fails a check."""
    headline = re.search(r'"headline"\s*:\s*"([^"]+)"', page)
    published = re.search(r'"datePublished"\s*:\s*"([^"]+)"', page)
    if not headline or not published:
        return None, "no headline or publication date"
    found = _HEADLINE_DATE.search(html.unescape(headline.group(1)))
    if not found or _lower_tr(found.group(2)) not in _MONTHS:
        return None, "no date in headline"
    day = pd.Timestamp(int(found.group(3)), _MONTHS[_lower_tr(found.group(2))], int(found.group(1)))
    published_at = pd.Timestamp(published.group(1)).tz_localize(None)
    if published_at.normalize() != day:
        return None, f"headline date {day.date()} differs from publication date {published_at.date()}"

    text = _text(page)
    start = text.find("İSTANBUL GÜNCEL BARAJ DOLULUK ORANI")
    section = text[start:] if start >= 0 else text
    totals = {float(v.replace(",", ".")) for v in _TOTAL.findall(section)}
    if len(totals) != 1:
        return None, f"expected one city total, found {sorted(totals)}"
    total = totals.pop()
    if not 0 < total <= 100:
        return None, f"city total out of range: {total}"

    dams: dict[str, float] = {}
    for name, value in _DAM.findall(section):
        dams.setdefault(canonical_dam(name), float(value.replace(",", ".")))
    return {"date": day, "published": published_at, "total": total, "dams": dams}, "ok"


def load_observations(raw_dir: Path = config.RAW_NEWS / "birgun") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observations from all saved articles, and the rejected files with reasons."""
    records = []
    rejected = []
    for path in sorted(raw_dir.glob("*.html")):
        parsed, reason = parse_article(path.read_text(encoding="utf-8", errors="replace"))
        if parsed is None:
            rejected.append((path.name, reason))
            continue
        common = ("birgun", parsed["published"], "news")
        records.append((parsed["date"], "total", "pct", parsed["total"], *common))
        for dam, value in parsed["dams"].items():
            records.append((parsed["date"], dam, "pct", value, *common))
    return (
        pd.DataFrame(records, columns=COLUMNS),
        pd.DataFrame(rejected, columns=["file", "reason"]),
    )
