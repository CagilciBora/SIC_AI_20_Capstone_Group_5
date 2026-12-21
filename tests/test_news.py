"""Strict parsing of daily news articles."""

import pandas as pd

from reservoir.clean import news

PAGE = """
<script type="application/ld+json">{"headline":"İstanbul güncel baraj doluluk oranı: 24 Mart 2025 İstanbul baraj doluluk oranları","datePublished":"%s"}</script>
<h2>İSTANBUL GÜNCEL BARAJ DOLULUK ORANI</h2>
<p>İstanbul genelinde baraj doluluk oranı yüzde %s seviyesine geldi.</p>
<p>barajları için ortalama doluluk oranı yüzde %s seviyesinde.</p>
<p>Alibey: %%64 Büyükçekmece: %%74 Ömerli: %%91</p>
"""


def test_article_with_consistent_figures_is_parsed():
    parsed, reason = news.parse_article(PAGE % ("2025-03-24T12:19:00+03:00", "79.7", "79.7"))
    assert reason == "ok"
    assert parsed["date"] == pd.Timestamp("2025-03-24")
    assert parsed["total"] == 79.7
    assert parsed["dams"] == {"Alibey": 64.0, "Buyukcekmece": 74.0, "Omerli": 91.0}


def test_article_published_on_another_day_is_rejected():
    parsed, reason = news.parse_article(PAGE % ("2025-03-25T09:00:00+03:00", "79.7", "79.7"))
    assert parsed is None and "differs" in reason


def test_article_with_two_different_totals_is_rejected():
    parsed, reason = news.parse_article(PAGE % ("2025-03-24T12:19:00+03:00", "79.7", "78.1"))
    assert parsed is None and "expected one city total" in reason


FOTOMAC = """
<script type="application/ld+json">{"datePublished":"2025-08-12T09:33:10+03:00","dateModified":"2025-08-12T11:05:00+03:00",
"articleBody":"Megakentte barajlardaki toplam doluluk oranı ise 12 Ağustos Salı günü yüzde %s olarak ölçüldü.
12 AĞUSTOS 2025 BARAJ DOLULUK ORANLARI 12 Ağustos Salı günü, İstanbul'a su sağlayan 10 barajın toplam doluluk oranı
yüzde %s olarak ölçüldü. Ömerli Barajı: %%50 Darlık Barajı: %%50 Elmalı Barajı: %%50 Terkos Barajı: %%50
Alibey Barajı: %%50 Büyükçekmece Barajı: %%50 Sazlıdere Barajı: %%50 Istrancalar Barajı: %%50
Kazandere Barajı: %%50 Pabuçdere Barajı: %%50"}</script>
"""


def test_fotomac_article_is_parsed_and_keeps_dams_that_reproduce_the_total():
    parsed, reason = news.parse_fotomac(FOTOMAC % ("50", "50"))
    assert reason == "ok"
    assert parsed["date"] == pd.Timestamp("2025-08-12") and parsed["total"] == 50.0
    assert len(parsed["dams"]) == 10


def test_fotomac_dam_list_from_another_day_is_dropped_but_total_kept():
    parsed, reason = news.parse_fotomac(FOTOMAC % ("48,3", "48,3"))
    assert reason == "ok" and parsed["total"] == 48.3 and parsed["dams"] == {}


def test_fotomac_article_with_two_totals_is_rejected():
    parsed, reason = news.parse_fotomac(FOTOMAC % ("48,3", "48,1"))
    assert parsed is None and "one city total" in reason


def test_fotomac_figures_for_an_earlier_day_are_rejected():
    page = (FOTOMAC % ("48,3", "48,3")).replace("2025-08-12T11", "2025-08-14T11")
    parsed, reason = news.parse_fotomac(page)
    assert parsed is None and "last edited" in reason


def test_fotomac_early_morning_copy_is_rejected():
    page = (FOTOMAC % ("48,3", "48,3")).replace("2025-08-12T11:05", "2025-08-12T07:20")
    parsed, reason = news.parse_fotomac(page)
    assert parsed is None and "before" in reason


def test_compiled_readings_are_screened(tmp_path, monkeypatch):
    from reservoir.clean import backfill

    file = tmp_path / "compiled.csv"
    file.write_text(
        "date,total_fill_rate,is_interpolated,omerli,source\n"
        "2025-01-02,50.4,0,60.0,hurriyet_news\n"  # fine
        "2025-01-03,50.2,1,,linear_interpolated\n"  # the file's own interpolation
        "2025-01-04,61.0,0,61.0,milliyet_news\n"  # Ömerli value in the total column
        "2025-01-05,55.0,0,59.0,cumhuriyet_sitemap\n"  # far outside its trusted neighbours
        "2025-01-06,49.7,0,58.0,dolulukorani_api\n"  # already collected directly
        "2025-01-07,49.6,0,58.0,hurriyet_news\n",  # contradicted by Fotomaç
        encoding="utf-8",
    )
    monkeypatch.setattr(news, "load_fotomac", lambda: pd.Series({pd.Timestamp("2025-01-07"): 49.1}))
    trusted = pd.Series({pd.Timestamp("2025-01-01"): 50.6, pd.Timestamp("2025-01-10"): 49.0})
    used, rejected = backfill.load_compiled(trusted, file)
    assert used["date"].tolist() == [pd.Timestamp("2025-01-02")]
    assert (used["origin"] == "news_compiled").all()
    assert sorted(rejected["reason"].str[:12]) == ["outside the ", "the two disa", "total equals"]
