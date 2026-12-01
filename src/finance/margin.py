from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import config


def margin_ratio(mv: float, cash: float, loan: float) -> float:
    total = mv + cash
    return (total - loan) / total if total > 0 else float("nan")


def allowable_drop(mv: float, cash: float, loan: float, m: float) -> float:
    if loan <= 0 or mv <= 0:
        return 1.0
    d = 1 - (loan / (1 - m) - cash) / mv
    return float(min(max(d, 0.0), 1.0))


def tick_size(price_vnd):
    p = np.asarray(price_vnd, dtype=float)
    return np.where(p < 10000, 10.0, np.where(p < 50000, 50.0, 100.0))


def floor_price(ref_vnd, band: float = config.HOSE_BAND):
    raw = np.asarray(ref_vnd, dtype=float) * (1 - band)
    t = tick_size(raw)
    return np.ceil(np.round(raw / t, 6)) * t


@dataclass
class Position:
    symbol: str
    qty: float


def standardized_returns(feat: pd.DataFrame, symbols: List[str], years: int = config.SIM_YEARS) -> pd.DataFrame:
    f = feat[feat["symbol"].isin(symbols)][["symbol", "trade_date", "ret1", "vol_ewma"]].copy()
    if f.empty:
        return pd.DataFrame(columns=symbols)
    f = f.sort_values(["symbol", "trade_date"])
    f["sig_prev"] = f.groupby("symbol")["vol_ewma"].shift(1)
    f["z"] = (f["ret1"] / f["sig_prev"].clip(lower=0.003)).clip(-8, 8)
    end = f["trade_date"].max()
    f = f[f["trade_date"] > end - pd.Timedelta(days=365 * years)]
    z = f.pivot_table(index="trade_date", columns="symbol", values="z").reindex(columns=symbols)
    return z.sort_index().fillna(0.0)


def simulate(z: pd.DataFrame, sigma_now: np.ndarray, horizon: int, paths: int = config.SIM_PATHS,
             seed: int = config.RANDOM_STATE, band: float = config.HOSE_BAND) -> np.ndarray:
    n = len(z)
    if n <= horizon:
        return np.zeros((0, z.shape[1]))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - horizon + 1, size=paths)
    arr = z.to_numpy(dtype=float)
    growth = np.ones((paths, arr.shape[1]))
    for k in range(horizon):
        r = np.clip(arr[starts + k] * sigma_now[None, :], -band, band)
        growth *= 1 + r
    return growth - 1


def risk_report(positions: List[Position], cash: float, loan: float, feat: pd.DataFrame,
                prices: Optional[Dict[str, float]] = None, m_call: float = config.MARGIN_MAINT,
                m_force: float = config.MARGIN_FORCE, paths: int = config.SIM_PATHS) -> dict:
    syms = [p.symbol for p in positions]
    last = feat.sort_values("trade_date").groupby("symbol").tail(1).set_index("symbol")
    missing = [s for s in syms if s not in last.index]
    if missing:
        raise ValueError("Khong co du lieu cho ma: %s" % ", ".join(missing))
    px = np.array([float((prices or {}).get(s, last.loc[s, "price_vnd"])) for s in syms])
    qty = np.array([p.qty for p in positions], dtype=float)
    val = px * qty
    mv = float(val.sum())
    out = {"mv": mv, "cash": cash, "loan": loan, "ratio": margin_ratio(mv, cash, loan),
           "drop_to_call": allowable_drop(mv, cash, loan, m_call), "drop_to_force": allowable_drop(mv, cash, loan, m_force),
           "m_call": m_call, "m_force": m_force}
    sigma = np.nan_to_num(last.loc[syms, "vol_ewma"].to_numpy(dtype=float), nan=0.03)
    z = standardized_returns(feat, syms)
    out["sim_days"] = len(z)
    for h in (1, config.H5):
        rets = simulate(z, sigma, h, paths)
        if len(rets) == 0:
            out["p_call_%d" % h] = out["p_force_%d" % h] = out["var95_%d" % h] = out["es95_%d" % h] = float("nan")
            continue
        mv_h = (rets + 1) @ val
        port_ret = mv_h / mv - 1 if mv > 0 else np.zeros(len(mv_h))
        ratios = (mv_h + cash - loan) / (mv_h + cash)
        out["p_call_%d" % h] = float(np.mean(ratios < m_call)) if loan > 0 else 0.0
        out["p_force_%d" % h] = float(np.mean(ratios < m_force)) if loan > 0 else 0.0
        q = np.quantile(port_ret, 0.05)
        out["var95_%d" % h] = float(-q)
        out["es95_%d" % h] = float(-port_ret[port_ret <= q].mean())
        out["dist_%d" % h] = np.quantile(port_ret, np.linspace(0.01, 0.99, 50)).tolist()
    out["positions"] = liquidity_table(positions, feat, px).to_dict("records")
    return out


def liquidity_table(positions: List[Position], feat: pd.DataFrame, px: np.ndarray,
                    participation: float = config.PARTICIPATION) -> pd.DataFrame:
    f = feat
    stress = f[f["near_floor_today"] == 1].assign(ratio=lambda d: d["value_vnd"] / d["adv20"])
    mkt_ratio = float(stress["ratio"].median()) if len(stress) else 0.3
    rows = []
    for p, price in zip(positions, px):
        s = f[f["symbol"] == p.symbol].sort_values("trade_date")
        lastrow = s.iloc[-1]
        adv_sh = float(lastrow["adv20"]) / price if price > 0 else float("nan")
        own = stress[stress["symbol"] == p.symbol]["ratio"]
        ratio = float(own.median()) if len(own) >= 3 else mkt_ratio
        ratio = min(max(ratio, 1e-3), 1.0)
        days = p.qty / (participation * adv_sh) if adv_sh > 0 else float("inf")
        rows.append({"symbol": p.symbol, "qty": p.qty, "price": price, "value": p.qty * price,
                     "adv20_vnd": float(lastrow["adv20"]), "days_normal": days,
                     "stress_ratio": ratio, "days_stress": days / ratio,
                     "floor_next": float(floor_price(price)), "vol_ewma": float(lastrow["vol_ewma"])})
    return pd.DataFrame(rows)
