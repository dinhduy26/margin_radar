from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .. import config
from ..data import db

LEVERAGE = 2.0
MARGIN_RATE = 0.13
PLACEBO_DRAWS = 20


def load(con, target: str = "y1", model: str = "logit") -> pd.DataFrame:
    if not db.has_table(con, "wf_pred_" + target):
        return pd.DataFrame()
    p = db.query(con, "SELECT trade_date, symbol, y, p_%s AS p, thr_%s AS thr FROM wf_pred_%s" % (model, model, target))
    r = db.query(con, """SELECT symbol, trade_date,
                                lead(close) OVER (PARTITION BY symbol ORDER BY trade_date) / close - 1 AS r_next,
                                lead(open) OVER (PARTITION BY symbol ORDER BY trade_date) / close - 1 AS r_gap
                         FROM daily""")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    r["trade_date"] = pd.to_datetime(r["trade_date"])
    d = p.merge(r, on=["trade_date", "symbol"], how="left")
    d = d[d["r_next"].abs() < config.HOSE_BAND + 0.005]
    d["r_gap"] = d["r_gap"].where(d["r_gap"].abs() < config.HOSE_BAND + 0.005, d["r_next"])
    d["alert"] = d["p"] >= d["thr"]
    return d


def _series(d: pd.DataFrame, drop: pd.Series, costs: bool = True) -> pd.Series:
    keep = ~drop
    g = d.assign(k=keep).groupby("trade_date")
    gross = g["k"].mean() * LEVERAGE
    held = d["r_next"].where(keep, d["r_gap"])
    ret = held.groupby(d["trade_date"]).mean().reindex(gross.index).fillna(0) * LEVERAGE
    turnover = d.assign(k=keep).sort_values(["symbol", "trade_date"]).groupby("symbol")["k"].diff().abs().fillna(0)
    cost = (turnover * (config.FEE_RATE + config.SELL_TAX / 2)).groupby(d["trade_date"]).sum() / g.size() * LEVERAGE
    loan = (gross - 1).clip(lower=0)
    return ret - (cost.reindex(ret.index).fillna(0) if costs else 0.0) - loan * MARGIN_RATE / 252


def _stats(r: pd.Series) -> Dict:
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    q = r.quantile(0.05)
    return {"total_return": float(eq.iloc[-1] - 1), "ann_vol": float(r.std() * np.sqrt(252)),
            "max_drawdown": float(dd.min()), "worst_day": float(r.min()), "es5": float(r[r <= q].mean()),
            "days_loss_3": int((r <= -0.03).sum()), "days": int(len(r))}


def run(con, target: str = "y1", model: str = "logit") -> Dict:
    d = load(con, target, model)
    if d.empty:
        return {"ok": False, "reason": "Chua co du bao ngoai mau (chay train)"}
    d = d.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    a = _series(d, pd.Series(False, index=d.index))
    b = _series(d, d["alert"])
    rng = np.random.default_rng(config.RANDOM_STATE)
    n_alert = d.groupby("trade_date")["alert"].transform("sum").to_numpy()
    placebo, placebo_gross = [], []
    for _ in range(PLACEBO_DRAWS):
        u = pd.Series(rng.random(len(d)), index=d.index)
        rank = u.groupby(d["trade_date"]).rank(method="first").to_numpy()
        pick = pd.Series(rank <= n_alert, index=d.index)
        placebo.append(_series(d, pick))
        placebo_gross.append(_stats(_series(d, pick, costs=False)))
    c = pd.concat(placebo, axis=1).mean(axis=1)
    sa, sb, sc = _stats(a), _stats(b), _stats(c)
    bg = _stats(_series(d, d["alert"], costs=False))
    beat = float(np.mean([bg["max_drawdown"] > x["max_drawdown"] for x in placebo_gross]))
    d["r_intra"] = (1 + d["r_next"]) / (1 + d["r_gap"]) - 1
    stock = d.groupby("alert").agg(n=("r_next", "size"), mean_next=("r_next", "mean"), mean_gap=("r_gap", "mean"),
                                   mean_intra=("r_intra", "mean"),
                                   p_drop5=("r_next", lambda s: float((s <= -0.05).mean())),
                                   p_gap5=("r_gap", lambda s: float((s <= -0.05).mean())),
                                   worst=("r_next", "min")).reset_index()
    eq = pd.DataFrame({"trade_date": a.index, "giu_nguyen": (1 + a).cumprod().values,
                       "ha_don_bay": (1 + b).cumprod().values, "ngau_nhien": (1 + c).cumprod().values})
    res = {"ok": True, "target": target, "model": model, "leverage": LEVERAGE, "margin_rate": MARGIN_RATE,
           "from": str(d["trade_date"].min().date()), "to": str(d["trade_date"].max().date()),
           "alert_share": float(d["alert"].mean()), "events_caught": float(d.loc[d["alert"], "y"].sum() / max(d["y"].sum(), 1)),
           "hold": sa, "deleverage": sb, "placebo": sc, "placebo_beaten_share": beat,
           "deleverage_gross": bg, "placebo_gross_mdd": float(np.mean([x["max_drawdown"] for x in placebo_gross])),
           "by_level": stock.to_dict("records")}
    db.save_result(con, "backtest_%s_%s" % (target, model), res)
    db.replace_table(con, "backtest_equity_%s" % target, eq)
    return res
