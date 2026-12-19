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
