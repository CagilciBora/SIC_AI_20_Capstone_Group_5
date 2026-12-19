"""Parser for İSKİ dam-page responses, live captures and Wayback copies alike.

Every raw JSON file becomes rows of one long table of observations:

    date, series, variable, value, endpoint, retrieved, origin

`series` is "total" or a canonical dam name; `variable` is one of `pct`,
`volume_million_m3`, `capacity_million_m3`, `consumption_million_m3`.
`retrieved` is when İSKİ served the response and `origin` is `live` or
`wayback`. Nothing is merged or corrected here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from reservoir import config
from reservoir.clean.ibb import canonical_dam

_DAM_ALIASES = {"BCekmece": "Buyukcekmece"}
COLUMNS = ["date", "series", "variable", "value", "endpoint", "retrieved", "origin"]


def _dam(name: str) -> str:
    return _DAM_ALIASES.get(name) or canonical_dam(name)


def _day(text: str) -> pd.Timestamp:
    return pd.to_datetime(text, format="%d.%m.%Y")


def _endpoint_and_dam(filename: str) -> tuple[str, str | None]:
    """`sonOnDortGundekiSu_v2_barajAdi=Alibey.json` → (`sonOnDortGundekiSu`, `Alibey`)."""
    stem = filename.removesuffix(".json")
    dam = None
    if "barajAdi=" in stem:
        stem, dam = stem.split("_barajAdi=")
        dam = _dam(dam)
    stem = re.sub(r"_v\d+$", "", stem)
    return stem.removeprefix("icmeSuyuAritma_"), dam


def parse_response(payload: dict, filename: str) -> list[tuple]:
    """Observations in one response as (date, series, variable, value) tuples."""
    endpoint, dam = _endpoint_and_dam(filename)
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    rows: list[tuple] = []

    def add(day: str, series: str, variable: str, value: object) -> None:
        if value is None or value == "":
            return
        rows.append((_day(day), series, variable, float(value)))

    for item in data:
        if endpoint in ("sonOnDortGunDoluluk", "sonBirYildakiAySonlariDoluluk", "sonGunDolulukOraniYillaraGore"):
            add(item["tarih"], "total", "pct", item.get("dolulukOrani", item.get("oran")))
        elif endpoint == "sonGunMevcutSuYillaraGore":
            add(item["tarih"], "total", "volume_million_m3", item["mevcutSuMilyonm3"])
        elif endpoint == "sonOndortGundeVerilenSu":
            add(item["tarih"], "total", "consumption_million_m3", item["verilenTemizSuM3"])
        elif endpoint == "gunlukOzet":
            add(item["tarih"], _dam(item["baraj"]), "pct", item["yuzde"])
            add(item["tarih"], _dam(item["baraj"]), "volume_million_m3", item["m3"])
        elif endpoint in ("sonOnDortGundekiSu", "sonBirYildakiAySonuDolulukOranlari", "sonOnYildakiDolulukOrani"):
            add(item["tarih"], dam, "pct", item.get("dolulukOrani", item.get("oran")))
        elif endpoint == "sonOndortGundekiMevcutSuHacmi":
            add(item["tarih"], dam, "volume_million_m3", item["mevcutSuHacmi"])
            add(item["tarih"], dam, "capacity_million_m3", item["biriktirmeHacmi"])
    return rows


def _retrieved(payload: dict, fallback: pd.Timestamp) -> pd.Timestamp:
    """İSKİ's own "last updated" time, or the capture time if it is absent."""
    stamp = payload.get("sonGuncellemeZamani")
    if stamp:
        return pd.to_datetime(stamp, format="%d/%m/%Y %H:%M:%S")
    return fallback


def _capture_files(raw_dir: Path) -> list[tuple[Path, str, pd.Timestamp, str]]:
    """Every raw response on disk as (path, endpoint file name, capture time, origin)."""
    found = []
    for folder in sorted(raw_dir.glob("[0-9]*T[0-9]*Z")):
        when = pd.to_datetime(folder.name, format="%Y%m%dT%H%M%SZ")
        for path in sorted(folder.glob("*.json")):
            if path.name != "manifest.json":
                found.append((path, path.name, when, "live"))
    for path in sorted((raw_dir / "wayback").glob("*__*.json")):
        stamp, name = path.name.split("__", 1)
        found.append((path, name, pd.to_datetime(stamp, format="%Y%m%d%H%M%S"), "wayback"))
    return found


def load_observations(raw_dir: Path = config.RAW_ISKI) -> tuple[pd.DataFrame, list[str]]:
    """All observations from all captures, plus the files that could not be read."""
    records = []
    unreadable = []
    for path, name, when, origin in _capture_files(raw_dir):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = parse_response(payload, name)
        except (ValueError, KeyError, TypeError) as error:
            unreadable.append(f"{path.name}: {type(error).__name__}: {error}")
            continue
        retrieved = _retrieved(payload, when)
        endpoint = _endpoint_and_dam(name)[0]
        records.extend((*row, endpoint, retrieved, origin) for row in rows)
    return pd.DataFrame(records, columns=COLUMNS), unreadable


def reconcile(observations: pd.DataFrame, tolerance: float = 0.011) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One value per (date, series, variable), and the cases where captures disagree.

    The most recently retrieved value is kept, because İSKİ sometimes revises
    a day after first publishing it. Disagreements above `tolerance` between
    captures are returned separately so they can be reviewed.
    """
    keys = ["date", "series", "variable"]
    ordered = observations.sort_values("retrieved")
    spread = ordered.groupby(keys)["value"].agg(["min", "max", "count"])
    conflicts = spread[(spread["max"] - spread["min"]) > tolerance].reset_index()
    latest = ordered.groupby(keys, as_index=False).last()
    return latest, conflicts
