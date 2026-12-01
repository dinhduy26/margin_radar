from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import db

MIN_FLOOR_YEARS = 3


def _ours(con) -> pd.DataFrame:
    return db.query(con, """
        WITH r AS (
            SELECT symbol, trade_date, volume,
                   close / lag(close) OVER w - 1 AS ret,
                   date_diff('day', lag(trade_date) OVER w, trade_date) AS gapd,
                   row_number() OVER w AS rn
            FROM daily WINDOW w AS (PARTITION BY symbol ORDER BY trade_date)),
        a AS (SELECT symbol, trade_date, lag(trade_date) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev
              FROM r WHERE abs(ret) > ? AND gapd <= 7 AND rn > 5),
        lastabn AS (SELECT symbol, max(trade_date) AS d FROM a
                    WHERE date_diff('day', prev, trade_date) <= ? GROUP BY symbol),
        h AS (SELECT r.* FROM r LEFT JOIN lastabn USING (symbol) WHERE lastabn.d IS NULL OR r.trade_date > lastabn.d)
        SELECT trade_date, count(*) FILTER (WHERE volume > 0) AS our_traded,
               count(*) FILTER (WHERE ret <= ? AND ret >= ?) AS our_floor
        FROM h GROUP BY trade_date""",
        [config.REGIME_JUMP, config.REGIME_WINDOW_DAYS, config.NEAR_FLOOR, -(config.HOSE_BAND + 0.005)])


def yearly_table(con) -> pd.DataFrame:
    ours = _ours(con)
    mkt = db.query(con, "SELECT trade_date, advance, decline, no_change, floor FROM market")
    if ours.empty or mkt.empty:
        return pd.DataFrame()
    d = ours.merge(mkt, on="trade_date", how="inner")
    d["mkt_total"] = d["advance"] + d["decline"] + d["no_change"]
    d["year"] = pd.to_datetime(d["trade_date"]).dt.year
    d["band7"] = pd.to_datetime(d["trade_date"]) >= pd.Timestamp(config.BAND7_FROM)
    y = d.groupby("year").agg(days=("trade_date", "count"), our_traded=("our_traded", "sum"),
                              breadth_days=("mkt_total", lambda s: int((s > 0).sum()))).reset_index()
    v = d[d["mkt_total"] > 0]
    y = y.merge(v.groupby("year").agg(our_on_valid=("our_traded", "sum"), mkt_total=("mkt_total", "sum")).reset_index(),
                on="year", how="left")
    f = v[v["band7"]].groupby("year").agg(our_floor=("our_floor", "sum"), mkt_floor=("floor", "sum"),
                                          our_t7=("our_traded", "sum"), mkt_t7=("mkt_total", "sum"),
                                          floor_days=("floor", lambda s: int((s > 0).sum()))).reset_index()
    y = y.merge(f, on="year", how="left")
    valid = y["breadth_days"] >= 0.8 * y["days"]
    y["coverage"] = (y["our_on_valid"] / y["mkt_total"]).where(valid)
    full = y[valid & (y["days"] >= 100)]
    ref = full["coverage"].iloc[-1] if len(full) else np.nan
    y["coverage_rel"] = y["coverage"] / ref
    y["floor_rate_ours"] = y["our_floor"] / y["our_t7"]
    credible = (y["mkt_floor"] > 0) & (y["floor_days"] >= 0.3 * y["days"])
    y["floor_rate_mkt"] = (y["mkt_floor"] / y["mkt_t7"]).where(credible)
    y["floor_credible"] = credible.fillna(False)
    return y


def choose_start_year(y: pd.DataFrame, min_rel: float = config.COVERAGE_MIN) -> int:
    if y.empty:
        return config.HISTORY_START.year
    t = y.sort_values("year")
    ok = (t["coverage_rel"] >= min_rel).to_numpy()
    years = t["year"].to_numpy()
    start = int(years[-1])
    for i in range(len(years) - 1, -1, -1):
        if not ok[i]:
            break
        start = int(years[i])
    return max(start, config.HISTORY_START.year)


def multiplier(y: pd.DataFrame, start_year: int) -> tuple:
    c = y[(y["year"] >= start_year) & y["floor_credible"] & (y["floor_rate_ours"] > 0)].copy()
    if len(c) < MIN_FLOOR_YEARS:
        return 1.0, ("Chi co %d nam du lieu so ma san (totalFloorStock) dang tin trong giai doan huan luyen, can >= %d: "
                     "khong uoc luong duoc thien lech su kien, khong hieu chinh (m = 1)." % (len(c), MIN_FLOOR_YEARS))
    c["ratio"] = c["floor_rate_mkt"] / c["floor_rate_ours"]
    ref = c.sort_values("year")["ratio"].tail(2).mean()
    c["event_multiplier"] = c["ratio"] / ref
    m = float(np.average(c["event_multiplier"], weights=c["our_traded"]))
    return float(min(max(m, 1.0), 3.0)), "Uoc luong tu %d nam co so ma san dang tin." % len(c)


PLAUSIBLE_MAX = 1.15
MIN_TEST_YEARS = 3


def decide_start(y: pd.DataFrame) -> tuple:
    t = y.sort_values("year")
    years = t["year"].to_numpy()
    valid = t["coverage"].notna().to_numpy()
    a = int(years[-1])
    for i in range(len(years) - 1, -1, -1):
        if not valid[i]:
            break
        a = int(years[i])
    notes = ["Nam som nhat tu do moi nam deu du du lieu do rong thi truong: %d." % a]
    rel = t[t["year"] >= a]["coverage_rel"]
    if rel.notna().any() and (rel > PLAUSIBLE_MAX).any():
        bad = t[(t["year"] >= a) & (t["coverage_rel"] > PLAUSIBLE_MAX)]["year"].tolist()
        notes.append("Do phu tuong doi > %.2f o nam %s: cach dem so ma cua indexSummary thay doi giua cac nam, "
                     "khong dung do phu de chon nam bat dau." % (PLAUSIBLE_MAX, bad))
        start = a
    else:
        start = max(a, choose_start_year(y))
        notes.append("Do phu tuong doi >= %.0f%% tu nam %d." % (100 * config.COVERAGE_MIN, start))
    cap = int(years[-1]) - config.MIN_TRAIN_YEARS - (MIN_TEST_YEARS - 1)
    if start > cap:
        notes.append("Lui nam bat dau ve %d de con %d nam kiem dinh." % (cap, MIN_TEST_YEARS))
        start = cap
    return max(start, config.HISTORY_START.year), " ".join(notes)


def analyze(con) -> dict:
    y = yearly_table(con)
    if y.empty:
        return {"ok": False, "reason": "Chua co du lieu daily/market de do do phu"}
    start, start_note = decide_start(y)
    m, why = multiplier(y, start)
    measured = y[y["coverage"].notna()]["year"].tolist()
    res = {"ok": True, "start_year": start, "start_note": start_note, "multiplier": m, "multiplier_note": why,
           "min_rel": config.COVERAGE_MIN, "measured_years": measured, "table": y.replace({np.nan: None}).to_dict("records")}
    db.save_result(con, "coverage", res)
    return res
