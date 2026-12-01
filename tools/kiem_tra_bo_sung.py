from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta

from src import config
from src.data import db
from src.ssi_api.client import SSIClient, SSIError, fmt_d, fmt_dt

OUT = {}


def show(title, obj):
    print("\n=== %s ===" % title)
    print(json.dumps(obj, ensure_ascii=True, indent=1, default=str)[:1500])
    OUT[title] = obj


def call(c, path, params):
    try:
        js = c.get(path, params, attempts=2)
        rows = c.rows(js)
        return {"ok": True, "n": len(rows), "keys": sorted(rows[0].keys()) if rows else [],
                "first": rows[0] if rows else None, "last": rows[-1] if rows else None,
                "itemsCount": js.get("itemsCount") if isinstance(js, dict) else None}
    except SSIError as e:
        return {"ok": False, "error": str(e)[:200]}


def contract_codes(today: date):
    codes = []
    for k in (0, 1):
        y, m = today.year + (today.month - 1 + k) // 12, (today.month - 1 + k) % 12 + 1
        codes.append("VN30F%02d%02d" % (y % 100, m))
    for y in (2018, 2020, 2022, 2024):
        codes.append("VN30F%02d06" % (y % 100))
    return codes


def main():
    c = SSIClient()
    c.token()
    today = date.today()

    show("A1 corporateActions 5 ngay toi (moi ma)", call(c, "/api/v3/data/corporateActions",
         {"from": fmt_d(today), "to": fmt_d(today + timedelta(days=5)), "pageSize": 100, "pageIndex": 1}))
    show("A2 corporateActions 5 ngay truoc (moi ma)", call(c, "/api/v3/data/corporateActions",
         {"from": fmt_d(today - timedelta(days=5)), "to": fmt_d(today), "pageSize": 100, "pageIndex": 1}))
    show("A3 corporateActions FPT 2024/06/10-14", call(c, "/api/v3/data/corporateActions",
         {"symbol": "FPT", "from": "2024/06/10", "to": "2024/06/14", "pageSize": 100, "pageIndex": 1}))

    for d in (date(2018, 3, 15), date(2022, 6, 15), today - timedelta(days=3)):
        show("B indexSummary VN30 %s" % d, call(c, "/api/v3/data/indexSummary", {"index": "VN30", "tradingDate": fmt_d(d)}))
    long_from = fmt_dt(datetime(2017, 1, 1))
    now_to = fmt_dt(datetime.combine(today, time(23, 59, 59)))
    show("B2 ohlc 1d ma VN30 (tu 2017)", call(c, "/api/v3/data/ohlc", {
        "symbol": "VN30", "timeFrame": "1d", "pageIndex": 1, "pageSize": 500, "from": long_from, "to": now_to}))

    for sym in ["VN30F1M", "VN30F2M"] + contract_codes(today):
        show("C ohlc 1d %s (tu 2017)" % sym, call(c, "/api/v3/data/ohlc", {
            "symbol": sym, "timeFrame": "1d", "pageIndex": 1, "pageSize": 500, "from": long_from, "to": now_to}))
    for sym in ("VN30F1M", contract_codes(today)[0]):
        show("C securitiesSummary %s (30 ngay)" % sym, call(c, "/api/v3/data/securitiesSummary", {
            "symbol": sym, "from": fmt_d(today - timedelta(days=30)), "to": fmt_d(today), "pageIndex": 1, "pageSize": 100}))

    try:
        con = db.connect_ro(config.DB_PATH)
        r = con.execute("""SELECT year(trade_date) y, count(*) n,
                count(*) FILTER (WHERE coalesce(prop_buy_val,0) + coalesce(prop_sell_val,0) > 0) prop_days,
                count(*) FILTER (WHERE coalesce(foreign_buy_val,0) + coalesce(foreign_sell_val,0) > 0) frgn_days,
                count(*) FILTER (WHERE total_match_value > 0) liq_days
                FROM market GROUP BY 1 ORDER BY 1""").fetchall()
        con.close()
        show("D bang market theo nam [nam, so ngay, ngay co tu doanh, ngay co khoi ngoai, ngay co thanh khoan]", r)
    except Exception as e:
        show("D bang market", {"error": str(e)[:200]})

    print("\nDa goi API %d lan." % c.calls)
    p = config.OUT_DIR / "kiem_tra_bo_sung.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("Da luu %s" % p)


if __name__ == "__main__":
    main()