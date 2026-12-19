"""Parsing and reconciling İSKİ dam-page responses."""

import pandas as pd

from reservoir.clean import iski


def _frame(rows, retrieved, endpoint="x"):
    return pd.DataFrame(
        [(*r, endpoint, pd.Timestamp(retrieved), "live") for r in rows], columns=iski.COLUMNS
    )


def test_total_series_is_parsed_with_day_first_dates():
    payload = {"data": [{"dolulukOrani": 73.01, "tarih": "06.12.2026"}]}
    rows = iski.parse_response(payload, "sonOnDortGunDoluluk_v2.json")
    assert rows == [(pd.Timestamp("2026-12-06"), "total", "pct", 73.01)]


def test_per_dam_file_uses_the_dam_in_its_name():
    payload = {"data": [{"biriktirmeHacmi": 129.89, "mevcutSuHacmi": 90.87, "tarih": "19.12.2026"}]}
    rows = iski.parse_response(payload, "sonOndortGundekiMevcutSuHacmi_v2_barajAdi=BCekmece.json")
    assert {(r[1], r[2], r[3]) for r in rows} == {
        ("Buyukcekmece", "volume_million_m3", 90.87),
        ("Buyukcekmece", "capacity_million_m3", 129.89),
    }


def test_daily_summary_gives_percent_and_volume_per_dam():
    payload = {"data": [{"baraj": "Omerli", "m3": "208.27", "tarih": "19.12.2026", "yuzde": 85.17}]}
    rows = iski.parse_response(payload, "gunlukOzet_v2.json")
    assert [(r[1], r[2], r[3]) for r in rows] == [
        ("Omerli", "pct", 85.17),
        ("Omerli", "volume_million_m3", 208.27),
    ]


def test_response_without_a_list_gives_nothing():
    assert iski.parse_response({"data": {"oran": 75.83}}, "genelOran_v2.json") == []
    assert iski.parse_response({"data": None, "error": {"status": 403}}, "gunlukOzet_v2.json") == []


def test_reconcile_keeps_latest_value_and_reports_disagreement():
    day = pd.Timestamp("2025-06-01")
    first = _frame([(day, "total", "pct", 50.0)], "2025-06-02")
    later = _frame([(day, "total", "pct", 50.4)], "2025-06-10")
    latest, conflicts = iski.reconcile(pd.concat([later, first]))
    assert latest["value"].tolist() == [50.4]
    assert len(conflicts) == 1
