from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import db

SIGNALS = {
    "trend50": ("Xu hướng: VN-Index so với trung bình 50 phiên", 1, "indexSummary"),
    "mom20": ("Động lượng: VN-Index so với trung bình 20 phiên", 1, "indexSummary"),
    "breadth5": ("Độ rộng thị trường bình quân 5 phiên", 1, "indexSummary"),
    "vol": ("Biến động VN-Index (EWMA)", -1, "indexSummary"),
    "liq": ("Thanh khoản so với trung bình 20 phiên", 1, "indexSummary"),
    "frgn5": ("Khối ngoại ròng 5 phiên / giá trị giao dịch", 1, "securitiesSummary (cộng dồn)"),
    "prop5": ("Tự doanh ròng 5 phiên / giá trị giao dịch", 1, "indexSummary"),
    "floor5": ("Tỷ lệ mã giảm sàn bình quân 5 phiên", -1, "indexSummary"),
    "basis": ("Chênh lệch VN30F1M so với VN30", 1, "ohlc (VN30F1M, VN30)"),
    "model_risk": ("Chỉ số rủi ro của mô hình (xác suất giảm ≥ 5%)", -1, "mô hình"),
    "vix": ("VIX - biến động kỳ vọng thị trường Mỹ", -1, "FRED (tùy chọn)"),
    "usd20": ("Chỉ số USD thay đổi 20 ngày", -1, "FRED (tùy chọn)"),
}
CATS = ["Tiêu cực", "Thận trọng", "Trung tính", "Tích cực"]


def category(score):
    if score is None or pd.isna(score):
        return None
    lo, mid, hi = config.THERMO_BINS
    return CATS[0] if score < lo else CATS[1] if score < mid else CATS[2] if score < hi else CATS[3]


def raw_signals(con) -> pd.DataFrame:
    m = db.query(con, "SELECT * FROM market ORDER BY trade_date")
    if m.empty:
        return pd.DataFrame()
    m["trade_date"] = pd.to_datetime(m["trade_date"])
    m = m.set_index("trade_date")
    idx = m["index_value"]
    out = pd.DataFrame(index=m.index)
    out["index_value"] = idx
    out["trend50"] = idx / idx.rolling(50, min_periods=30).mean() - 1
    out["mom20"] = idx / idx.rolling(20, min_periods=10).mean() - 1
    tot = (m["advance"] + m["decline"] + m["no_change"]).where(lambda x: x > 0)
    out["breadth5"] = ((m["advance"] - m["decline"]) / tot).rolling(5, min_periods=3).mean()
    r = idx.pct_change().where(lambda x: x.abs() < 0.2)
    out["vol"] = np.sqrt((r ** 2).ewm(alpha=1 - config.EWMA_LAMBDA, adjust=False, ignore_na=True).mean() * 252)
    tmv = m["total_match_value"].where(lambda x: x > 0)
    out["liq"] = tmv / tmv.rolling(20, min_periods=10).mean()
    fr = db.query(con, """SELECT trade_date, sum(coalesce(foreign_buy_val, 0) - coalesce(foreign_sell_val, 0)) AS fnet,
                          count(foreign_buy_val) AS n FROM summary GROUP BY 1""")
    if len(fr):
        fr["trade_date"] = pd.to_datetime(fr["trade_date"])
        fnet = fr.set_index("trade_date")["fnet"].where(fr.set_index("trade_date")["n"] > 0).reindex(out.index)
        out["frgn5"] = fnet.rolling(5, min_periods=3).sum() / tmv.rolling(5, min_periods=3).sum()
    prop = (m["prop_buy_val"].fillna(0) - m["prop_sell_val"].fillna(0)).where(
        (m["prop_buy_val"].fillna(0) + m["prop_sell_val"].fillna(0)) > 0)
    out["prop5"] = prop.rolling(5, min_periods=3).sum() / tmv.rolling(5, min_periods=3).sum()
    fl = (m["floor"] / tot)
    credible = fl.groupby(fl.index.year).transform(lambda s: (s > 0).mean() >= 0.3)
    out["floor5"] = fl.where(credible).rolling(5, min_periods=3).mean()
    ix = db.query(con, "SELECT symbol, trade_date, close FROM index_daily") if db.has_table(con, "index_daily") else pd.DataFrame()
    if len(ix):
        ix["trade_date"] = pd.to_datetime(ix["trade_date"])
        pv = ix.pivot_table(index="trade_date", columns="symbol", values="close")
        if {"VN30", "VN30F1M"} <= set(pv.columns):
            out["basis"] = (pv["VN30F1M"] / pv["VN30"] - 1).reindex(out.index)
    risk = _model_risk(con)
    if risk is not None:
        out["model_risk"] = risk.reindex(out.index)
    if db.has_table(con, "global_daily"):
        g = db.query(con, "SELECT series, trade_date, value FROM global_daily")
        if len(g):
            g["trade_date"] = pd.to_datetime(g["trade_date"])
            gv = g.pivot_table(index="trade_date", columns="series", values="value").sort_index()
            gv = gv.reindex(gv.index.union(out.index)).ffill(limit=5).reindex(out.index)
            if "VIXCLS" in gv:
                out["vix"] = gv["VIXCLS"]
            if "DTWEXBGS" in gv:
                out["usd20"] = gv["DTWEXBGS"] / gv["DTWEXBGS"].shift(20) - 1
    return out


def _model_risk(con) -> Optional[pd.Series]:
    parts = []
    if db.has_table(con, "wf_pred_y1"):
        w = db.query(con, "SELECT trade_date, avg(p_logit) AS p FROM wf_pred_y1 GROUP BY 1")
        parts.append(w)
    if db.has_table(con, "prob_hist"):
        h = db.query(con, "SELECT trade_date, avg(prob) AS p FROM prob_hist WHERE target = 'y1' AND model = 'logit' GROUP BY 1")
        parts.append(h)
    if not parts:
        return None
    s = pd.concat(parts)
    s["trade_date"] = pd.to_datetime(s["trade_date"])
    return s.groupby("trade_date")["p"].last().sort_index()


def _pit_percentile(x: pd.Series, window: int) -> pd.Series:
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        lo = max(0, i - window)
        hist = vals[lo:i]
        hist = hist[~np.isnan(hist)]
        if len(hist) >= 60:
            out[i] = (hist < vals[i]).mean() + 0.5 * (hist == vals[i]).mean()
    return pd.Series(out, index=x.index)


def scores(raw: pd.DataFrame, window: int = config.THERMO_WINDOW) -> pd.DataFrame:
    sc = pd.DataFrame(index=raw.index)
    for k, (_, direction, _) in SIGNALS.items():
        if k in raw and raw[k].notna().sum() >= 60:
            p = _pit_percentile(raw[k], window)
            sc[k] = p if direction > 0 else 1 - p
    sc["composite"] = sc[[c for c in sc.columns if c in SIGNALS]].mean(axis=1)
    sc["n_signals"] = sc[[c for c in sc.columns if c in SIGNALS]].notna().sum(axis=1)
    sc["category"] = sc["composite"].map(category)
    return sc


def validate(raw: pd.DataFrame, sc: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    idx = raw["index_value"]
    fwd = idx.shift(-horizon) / idx - 1
    d = pd.DataFrame({"category": sc["category"], "fwd": fwd}).dropna()
    d = d[d.index >= pd.Timestamp(2018, 1, 1)]
    if d.empty:
        return pd.DataFrame()
    t = d.groupby("category").agg(days=("fwd", "size"), mean_fwd=("fwd", "mean"),
                                  p_drop3=("fwd", lambda s: float((s <= -0.03).mean())),
                                  p_drop5=("fwd", lambda s: float((s <= -0.05).mean()))).reindex(CATS).reset_index()
    t["base_p_drop3"] = float((d["fwd"] <= -0.03).mean())
    return t


def analyze(con) -> Dict:
    raw = raw_signals(con)
    if raw.empty:
        return {"ok": False}
    sc = scores(raw)
    val = validate(raw, sc)
    tab = raw.join(sc, rsuffix="_score").reset_index().rename(columns={"index": "trade_date"})
    db.replace_table(con, "thermo", tab)
    res = {"ok": True, "asof": str(raw.index.max().date()), "validation": val.replace({np.nan: None}).to_dict("records"),
           "signals_since": {k: (str(raw[k].first_valid_index().date()) if k in raw and raw[k].notna().any() else None)
                             for k in SIGNALS}}
    db.save_result(con, "thermo", res)
    return res
