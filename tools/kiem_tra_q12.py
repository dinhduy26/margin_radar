import duckdb

con = duckdb.connect("data/margin_radar.duckdb", read_only=True)
q = """
WITH r AS (SELECT symbol, trade_date, close / lag(close) OVER w - 1 AS ret,
           date_diff('day', lag(trade_date) OVER w, trade_date) AS gapd, row_number() OVER w AS rn
           FROM daily WINDOW w AS (PARTITION BY symbol ORDER BY trade_date)),
a AS (SELECT * FROM r WHERE abs(ret) > 0.075 AND gapd <= 7 AND rn > 5),
s AS (SELECT symbol, count(*) AS so_phien_nhay, min(trade_date) AS nhay_dau, max(trade_date) AS nhay_cuoi,
             round(max(abs(ret)), 3) AS nhay_lon_nhat FROM a GROUP BY symbol)
SELECT s.*, (SELECT count(*) FROM daily d WHERE d.symbol = s.symbol AND d.trade_date <= s.nhay_cuoi) AS dong_bi_loai
FROM s ORDER BY dong_bi_loai DESC
"""
t = con.execute(q).df()
print("So ma:", len(t), "| tong dong bi loai:", int(t["dong_bi_loai"].sum()))
print("\nPhan bo nam cua phien nhay cuoi cung:")
print(t["nhay_cuoi"].astype(str).str[:4].value_counts().sort_index().to_string())
print("\nSo ma chi co 1 phien nhay (nghi la loi du lieu):", int((t["so_phien_nhay"] == 1).sum()))
print("\n30 ma bi loai nhieu dong nhat:")
print(t.head(30).to_string(index=False))
print("\n15 ma chi co 1 phien nhay:")
print(t[t["so_phien_nhay"] == 1].head(15).to_string(index=False))