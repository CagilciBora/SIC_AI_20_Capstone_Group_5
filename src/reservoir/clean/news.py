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


_TITLE_DAY = re.compile(r"(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)")
_PCT = r"(?:yüzde\s*%?|%)\s*" + _NUMBER


def _haberturk_patterns(day: pd.Timestamp) -> list[re.Pattern]:
    """Sentence shapes that tie a city total to the article's own day.

    Habertürk writes free prose and often quotes yesterday's or last year's
    value next to today's, so a number is accepted only when the sentence
    says "today", names the article's date, or calls it the general or total
    rate.
    """
    month = next(name for name, number in _MONTHS.items() if number == day.month)
    date_words = rf"{day.day}\s+{month}(?:\s+{day.year})?"
    return [
        re.compile(r"doluluk oran[ıi]\s+bugün\s+" + _PCT, re.IGNORECASE),
        re.compile(date_words + r"(?:\s+\w+)?(?:\s+günü)?(?:\s+için)?\s+(?:barajların\s+|baraj\s+)?doluluk oran[ıi]\s+" + _PCT, re.IGNORECASE),
        re.compile(r"doluluk oran[ıi]\s+" + date_words + r"\s+itibar[ıi]yla\s+" + _PCT, re.IGNORECASE),
        re.compile(r"(?:toplam|genel)\s+doluluk oran[ıi]\s+" + _PCT, re.IGNORECASE),
    ]


def parse_haberturk(page: str) -> tuple[dict | None, str]:
    """Figures in one Habertürk article; rejected unless exactly one total is tied to its day."""
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    published = re.search(r'"datePublished"\s*:\s*"([^"]+)"', page)
    if not title or not published:
        return None, "no title or publication date"
    published_at = pd.Timestamp(published.group(1)).tz_localize(None)
    day = published_at.normalize()
    title_days = {
        (int(d), _MONTHS[_lower_tr(m)])
        for d, m in _TITLE_DAY.findall(html.unescape(title.group(1)))
        if _lower_tr(m) in _MONTHS
    }
    if (day.day, day.month) not in title_days:
        return None, "title does not name the publication day"

    text = _text(page)
    totals = set()
    for pattern in _haberturk_patterns(day):
        totals |= {float(v.replace(",", ".")) for v in pattern.findall(text)}
    if len(totals) != 1:
        return None, f"expected one city total tied to the day, found {sorted(totals)}"
    total = totals.pop()
    if not 0 < total <= 100:
        return None, f"city total out of range: {total}"
    return {"date": day, "published": published_at, "total": total, "dams": {}}, "ok"


_FOTOMAC_TOTAL = re.compile(
    r"(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)(?:\s+(20\d{2}))?(?:\s+[A-Za-zÇĞİÖŞÜçğıöşü]+)?\s+günü,?"
    r"[^.!?]{0,90}?yüzde\s*%?\s*" + _NUMBER + r"\s+olarak ölçüldü",
    re.IGNORECASE,
)
_FOTOMAC_DAM = re.compile(
    r"(Alibey|Büyükçekmece|Darlık|Elmalı|Istrancalar|Kazandere|Pabuçdere|Sazlıdere|Terkos|Ömerli) Barajı\s*:\s*%\s*"
    + _NUMBER
)
FOTOMAC_DAM_TOLERANCE = 0.02
FOTOMAC_EARLIEST_HOUR = 10


def _weighted_totals(dams: dict[str, float]) -> list[float]:
    """City total implied by ten per-dam percentages, once for each capacity period."""
    return [
        sum(dams[name] * m3 for name, m3 in period.m3.items()) / period.total_m3
        for period in config.CAPACITY_PERIODS
    ]


def parse_fotomac(page: str) -> tuple[dict | None, str]:
    """Figures in one Fotomaç article (an archived copy).

    Fotomaç reuses one text and overwrites the numbers each day, and the copy
    may have been archived before that day's update. An article is therefore
    used only when
    - every sentence of the form "<day> <month> ... günü ... yüzde X olarak
      ölçüldü" names the same day and the same total,
    - the article was last edited on that same day at or after
      `FOTOMAC_EARLIEST_HOUR`. Articles for the next day are filed during the
      night with the new date and the old numbers, and early-morning copies
      still carry the previous day's reading.
    The per-dam list is often still the previous day's. It is kept only when
    its capacity-weighted mean reproduces the total to the second decimal.
    """
    published = re.search(r'"dateModified"\s*:\s*"([^"]+)"', page)
    body = re.search(r'"articleBody"\s*:\s*"(.*?)"\s*[,}]', page, re.S)
    if not published or not body:
        return None, "no publication date or article text"
    published_at = pd.Timestamp(published.group(1)).tz_localize(None)
    text = re.sub(r"\s+", " ", html.unescape(body.group(1)))

    days, totals = set(), set()
    for day, month, year, value in _FOTOMAC_TOTAL.findall(text):
        if _lower_tr(month) not in _MONTHS:
            continue
        number = _MONTHS[_lower_tr(month)]
        # Without a year in the sentence, take the one that puts the day next to the publication day.
        candidates = [int(year)] if year else [published_at.year - 1, published_at.year, published_at.year + 1]
        try:
            stamps = [pd.Timestamp(y, number, int(day)) for y in candidates]
        except ValueError:
            return None, f"impossible date {day} {month}"
        days.add(min(stamps, key=lambda stamp: abs(stamp - published_at)))
        totals.add(float(value.replace(",", ".")))
    if len(days) != 1 or len(totals) != 1:
        return None, f"expected one day and one city total, found {len(days)} days and totals {sorted(totals)}"
    day, total = days.pop(), totals.pop()
    if day != published_at.normalize():
        return None, f"figures are for {day.date()} but the article was last edited {published_at.date()}"
    if published_at.hour < FOTOMAC_EARLIEST_HOUR:
        return None, f"last edited at {published_at:%H:%M}, before that day's reading is reliably in"
    if not 0 < total <= 100:
        return None, f"city total out of range: {total}"

    dams: dict[str, float] = {}
    for name, value in _FOTOMAC_DAM.findall(text):
        dams.setdefault(canonical_dam(name), float(value.replace(",", ".")))
    if len(dams) != 10 or min(abs(implied - total) for implied in _weighted_totals(dams)) > FOTOMAC_DAM_TOLERANCE:
        dams = {}
    return {"date": day, "published": published_at, "total": total, "dams": dams}, "ok"


_OUTLETS = {"birgun": parse_article, "haberturk": parse_haberturk}


# The saved articles are newspaper pages and stay out of git. The figures read
# from them are kept in these two small tables, so that a fresh clone (or the
# scheduled job on GitHub) can rebuild the series without the articles.
READINGS_FILE = config.INTERIM / "news_readings.csv"
FOTOMAC_FILE = config.INTERIM / "fotomac_readings.csv"
REJECTED_FILE = config.INTERIM / "news_rejected.csv"


def load_fotomac(raw_dir: Path = config.RAW_NEWS / "fotomac", saved: Path | None = FOTOMAC_FILE) -> pd.Series:
    """City total per day from the saved Fotomaç articles (lower trust, see `backfill.load_compiled`).

    Without saved articles the figures come from the `saved` table, which is
    rewritten whenever articles are present.
    """
    pages = sorted(raw_dir.glob("*.html"))
    if not pages and saved is not None and saved.exists():
        return pd.read_csv(saved, parse_dates=["date"]).set_index("date")["total_pct"]
    totals: dict[pd.Timestamp, float] = {}
    for path in pages:
        parsed, _ = parse_fotomac(path.read_text(encoding="utf-8", errors="replace"))
        if parsed is not None:
            totals.setdefault(parsed["date"], parsed["total"])
    series = pd.Series(totals, dtype="float64").sort_index().rename("total_pct").rename_axis("date")
    if pages and saved is not None:
        saved.parent.mkdir(parents=True, exist_ok=True)
        series.to_csv(saved)
    return series


def load_observations(
    raw_dir: Path = config.RAW_NEWS, saved: tuple[Path, Path] | None = (READINGS_FILE, REJECTED_FILE)
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observations from all saved articles of all outlets, and the rejected files with reasons.

    Without saved articles both tables are read from `saved`, which is
    rewritten whenever articles are present.
    """
    pages = {outlet: sorted((raw_dir / outlet).glob("*.html")) for outlet in _OUTLETS}
    if not any(pages.values()) and saved is not None and saved[0].exists():
        return (
            pd.read_csv(saved[0], parse_dates=["date", "retrieved"]),
            pd.read_csv(saved[1]) if saved[1].exists() else pd.DataFrame(columns=["file", "reason"]),
        )
    records = []
    rejected = []
    for outlet, parser in _OUTLETS.items():
        for path in pages[outlet]:
            parsed, reason = parser(path.read_text(encoding="utf-8", errors="replace"))
            if parsed is None:
                rejected.append((f"{outlet}/{path.name}", reason))
                continue
            common = (outlet, parsed["published"], "news")
            records.append((parsed["date"], "total", "pct", parsed["total"], *common))
            for dam, value in parsed["dams"].items():
                records.append((parsed["date"], dam, "pct", value, *common))
    observations = pd.DataFrame(records, columns=COLUMNS)
    rejections = pd.DataFrame(rejected, columns=["file", "reason"])
    if any(pages.values()) and saved is not None:
        saved[0].parent.mkdir(parents=True, exist_ok=True)
        observations.to_csv(saved[0], index=False)
        rejections.to_csv(saved[1], index=False)
    return observations, rejections
