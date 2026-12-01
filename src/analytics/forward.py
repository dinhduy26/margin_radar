from __future__ import annotations

from datetime import date, datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import db
from ..timeutil import now_vn
from . import model as M


def latest_rows(feat: pd.DataFrame, asof: Optional[date] = None) -> pd.DataFrame:
    d = feat if asof is None else feat[feat["trade_date"] <= pd.Timestamp(asof)]
    if d.empty:
        return d
    last = d["trade_date"].max()
    return d[(d["trade_date"] == last) & d["eligible"]].copy()


def score(feat_rows: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    out = feat_rows[["trade_date", "symbol", "sector", "price_vnd", "adv20"]].copy()
    for kind, item in bundle["models"].items():
        m: M.Model = item["model"]
        raw = m.raw(feat_rows)
        out["p_" + kind] = m.adjusted(feat_rows)
        out["raw_" + kind] = raw
        out["level_" + kind] = M.levels(raw, m.base_rate, item["k"])
    return out


def record(con, feat: pd.DataFrame, bundles: Dict[str, dict], now: Optional[datetime] = None,
           max_lag_days: int = 4) -> dict:
    now = now or now_vn()
    rows = latest_rows(feat)
    if rows.empty:
        return {"ok": False, "reason": "Khong co dong du lieu hop le de du bao"}
    asof = rows["trade_date"].max().date()
    lag = int(np.busday_count(asof, now.date()))
    if lag > max_lag_days:
        return {"ok": False, "reason": "Du lieu cu (%s, tre %d ngay lam viec): khong ghi du bao" % (asof, lag)}
    total = 0
    for target, b in bundles.items():
        sc = score(rows, b)
        for kind in b["models"]:
            df = pd.DataFrame({"asof_date": asof, "symbol": sc["symbol"], "target": target, "model": kind,
                               "prob": sc["p_" + kind], "level": sc["level_" + kind],
                               "model_version": b.get("version", ""), "created_at": now})
            total += db.insert_new(con, "predictions", df, ["asof_date", "symbol", "target", "model"])
    return {"ok": True, "asof": str(asof), "inserted": total, "symbols": int(len(rows))}


def evaluate(con, feat: pd.DataFrame) -> dict:
    pr = db.query(con, "SELECT * FROM predictions")
    if pr.empty:
        res = {"n_days": 0, "rows": []}
        db.save_result(con, "forward", res)
        return res
    pr["asof_date"] = pd.to_datetime(pr["asof_date"])
    real = feat[["trade_date", "symbol", "y1", "y5"]].rename(columns={"trade_date": "asof_date"})
    j = pr.merge(real, on=["asof_date", "symbol"], how="left")
    j["y"] = np.where(j["target"] == "y1", j["y1"], j["y5"])
    done = j[j["y"].notna()]
    rows = []
    for (t, kind), g in done.groupby(["target", "model"]):
        met = M.metrics(g["y"].to_numpy(), g["prob"].to_numpy(), g["asof_date"])
        alert = g["level"] == "Cảnh báo"
        met.update(target=t, model=kind, days=int(g["asof_date"].nunique()),
                   alerts=int(alert.sum()), alert_hits=int((alert & (g["y"] == 1)).sum()),
                   alert_precision=float(g.loc[alert, "y"].mean()) if alert.any() else float("nan"),
                   first=str(g["asof_date"].min().date()), last=str(g["asof_date"].max().date()))
        rows.append(met)
    res = {"n_days": int(pr["asof_date"].nunique()), "n_pred": int(len(pr)), "n_done": int(len(done)),
           "first": str(pr["asof_date"].min().date()), "last": str(pr["asof_date"].max().date()), "rows": rows}
    db.save_result(con, "forward", res)
    return res


RECENT_DAYS = 760
HIST_DAYS = 260


def snapshot(con, feat: pd.DataFrame, bundles: Dict[str, dict]) -> dict:
    from ..finance.features import FEATURES
    dates = np.sort(feat["trade_date"].unique())
    if len(dates) == 0 or not bundles:
        return {"ok": False}
    rec_from = dates[max(0, len(dates) - RECENT_DAYS)]
    hist_from = dates[max(0, len(dates) - HIST_DAYS)]
    keep = ["symbol", "trade_date", "sector", "close", "price_vnd", "adv20", "value_vnd", "vol_ewma", "ret1",
            "near_floor_today", "eligible", "r_next", "r_5", "y1", "y5"] + [c for c in FEATURES if c != "ret1"]
    recent = feat[feat["trade_date"] >= rec_from][keep].copy()
    db.replace_table(con, "feat_recent", recent)

    latest = latest_rows(feat)
    sc = latest[["trade_date", "symbol", "sector", "price_vnd", "adv20", "vol_ewma"]].copy()
    contrib_rows, hist = [], []
    hrows = feat[(feat["trade_date"] >= hist_from) & feat["eligible"]]
    for target, b in bundles.items():
        s = score(latest, b)
        for kind in b["models"]:
            sc["%s_p_%s" % (target, kind)] = s["p_" + kind].to_numpy()
            sc["%s_level_%s" % (target, kind)] = s["level_" + kind].to_numpy()
        m = b["models"].get("logit", {}).get("model")
        if m is not None and len(latest):
            c = m.contributions(latest)
            c["symbol"] = latest["symbol"].to_numpy()
            long = c.melt(id_vars="symbol", var_name="feature", value_name="contribution")
            long["target"] = target
            long["value"] = latest.set_index("symbol")[list(m.cols)].reindex(c["symbol"]).to_numpy().T.reshape(-1)
            contrib_rows.append(long)
        for kind in ("baseline", "logit", "hgb"):
            if kind in b["models"] and len(hrows):
                mm = b["models"][kind]["model"]
                h = hrows[["trade_date", "symbol"]].copy()
                h["target"], h["model"] = target, kind
                h["prob"] = mm.adjusted(hrows)
                h["alert"] = (mm.raw(hrows) >= b["models"][kind]["k"] * mm.base_rate).astype(int)
                hist.append(h)
    db.replace_table(con, "scores_latest", sc)
    if contrib_rows:
        db.replace_table(con, "contrib_latest", pd.concat(contrib_rows, ignore_index=True))
    if hist:
        db.replace_table(con, "prob_hist", pd.concat(hist, ignore_index=True))
    meta = {t: {"version": b.get("version"), "train_end": b.get("train_end"), "start_year": b.get("start_year"),
                "multiplier": b.get("multiplier"),
                "models": {k: {"k": v["k"], "base_rate": v["model"].base_rate, "shift": v["model"].shift}
                           for k, v in b["models"].items()}} for t, b in bundles.items()}
    db.save_result(con, "snapshot", {"asof": str(pd.Timestamp(dates[-1]).date()), "symbols": int(len(sc)),
                                     "price_unit": feat.attrs.get("price_unit"), "bundles": meta,
                                     "created_at": now_vn().isoformat(timespec="seconds")})
    return {"ok": True, "symbols": int(len(sc))}
