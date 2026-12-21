The İBB Open Data Portal files (data.ibb.gov.tr), unchanged, with their original names. They are kept in git so
that the whole pipeline can be rebuilt from a fresh clone. If the portal publishes newer versions, download them
here under the same names and run `uv run python -m reservoir.clean.build`.

1. İstanbul Barajları Günlük Doluluk Oranları (XLSX)
2. İstanbul Barajları Maksimum Biriktirme Hacimleri (XLSX)
3. İstanbul Geneli Baraj Doluluk Oranları (CSV)
4. İstanbul Barajlarında Yağış ve Günlük Tüketim Verileri (XLSX)
5. Melen ve Yeşilçay Regülatörlerinden Alınan Su Miktarları (CSV + two monthly XLSX files)
6. Water supplied and billed consumption files (three XLSX files; used in the report only)
