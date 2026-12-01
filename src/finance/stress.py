from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .margin import Position, margin_ratio

EPISODES = [
    ("Điều chỉnh mạnh 2018", "2018-04-01", "2018-07-31"),
    ("Covid-19 năm 2020", "2020-01-15", "2020-04-30"),
    ("Giảm sâu năm 2022", "2022-04-01", "2022-11-30"),
    ("Cú sốc thuế quan 2025", "2025-03-15", "2025-05-15"),
]


def locate(index: pd.Series) -> List[Dict]:
    out = []
    idx = index.dropna().sort_index()
    for name, a, b in EPISODES:
        w = idx[(idx.index >= pd.Timestamp(a)) & (idx.index <= pd.Timestamp(b))]
        if len(w) < 10:
            continue
        trough = w.idxmin()
        peak = w[:trough].idxmax()
        if peak >= trough:
            continue
        out.append({"name": name, "peak": peak, "trough": trough, "days": int(((w.index >= peak) & (w.index <= trough)).sum()),
                    "index_drop": float(w[trough] / w[peak] - 1)})
    return out


def run(positions: List[Position], prices_now: Dict[str, float], cash: float, loan: float,
        closes: pd.DataFrame, index: pd.Series, episode: Dict, m_call: float, m_force: float) -> Dict:
    days = closes.index[(closes.index >= episode["peak"]) & (closes.index <= episode["trough"])]
    ix = index.reindex(days).ffill()
    ix_path = ix / ix.iloc[0]
    vals, proxies = [], []
    for p in positions:
        v0 = p.qty * prices_now[p.symbol]
        s = closes[p.symbol].reindex(days) if p.symbol in closes else pd.Series(np.nan, index=days)
        r = s.pct_change()
        bad = s.isna().mean() > 0.2 or (r.abs() > 0.085).any()
        if bad:
            path = ix_path
            proxies.append(p.symbol)
        else:
            path = (s.ffill() / s.ffill().iloc[0])
        vals.append(v0 * path.to_numpy())
    mv = np.sum(vals, axis=0) if vals else np.zeros(len(days))
    ratio = np.array([margin_ratio(x, cash, loan) for x in mv])
    def first(mask):
        i = np.argmax(mask) if mask.any() else None
        return (int(i), str(days[i].date())) if i is not None else (None, None)
    call_i, call_d = first(ratio < m_call) if loan > 0 else (None, None)
    force_i, force_d = first(ratio < m_force) if loan > 0 else (None, None)
    equity = mv + cash - loan
    e0 = equity[0] if len(equity) else np.nan
    return {"name": episode["name"], "peak": str(episode["peak"].date()), "trough": str(episode["trough"].date()),
            "sessions": len(days), "index_drop": episode["index_drop"],
            "portfolio_drop": float(mv[-1] / mv[0] - 1) if len(mv) else np.nan,
            "min_ratio": float(np.nanmin(ratio)) if len(ratio) else np.nan,
            "equity_loss": float(equity.min() / e0 - 1) if e0 and e0 > 0 else np.nan,
            "call_session": call_i, "call_date": call_d, "force_session": force_i, "force_date": force_d,
            "proxies": proxies, "dates": [str(d.date()) for d in days], "ratio_path": ratio.tolist()}
