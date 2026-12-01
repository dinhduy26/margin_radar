from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..data import db
from ..data.quality import price_unit

FEATURES = [
    "ret1", "ret5", "ret20", "rel_ret1", "log_vol_ewma", "vol_ratio", "log_pk_vol", "dd20", "down_streak",
    "near_floor_today", "log_amihud", "log_adv", "vol_z", "imb", "imb5", "frgn_flow5", "room_used",
    "mkt_ret1", "mkt_ret5", "log_mkt_vol", "mkt_dd20", "breadth", "floor_share", "mkt_frgn",
]
BASELINE = ["log_vol_ewma"]
LABELS = {
    "ret1": "Lợi suất phiên gần nhất", "ret5": "Lợi suất 5 phiên", "ret20": "Lợi suất 20 phiên",
    "rel_ret1": "Lợi suất vượt thị trường (1 phiên)", "log_vol_ewma": "Biến động EWMA (log)",
    "vol_ratio": "Biến động ngắn hạn / dài hạn", "log_pk_vol": "Biến động biên độ cao-thấp (log)",
    "dd20": "Mức sụt từ đỉnh 20 phiên", "down_streak": "Số phiên giảm liên tiếp",
    "near_floor_today": "Hôm nay giảm gần sàn", "log_amihud": "Kém thanh khoản Amihud (log)",
    "log_adv": "Giá trị giao dịch bình quân 20 phiên (log)", "vol_z": "Khối lượng bất thường (z)",
    "imb": "Mất cân bằng lệnh mua-bán", "imb5": "Mất cân bằng lệnh 5 phiên", "frgn_flow5": "Khối ngoại mua ròng 5 phiên / ADV",
    "room_used": "Tỷ lệ room ngoại đã dùng", "mkt_ret1": "Lợi suất chỉ số", "mkt_ret5": "Lợi suất chỉ số 5 phiên",
    "log_mkt_vol": "Biến động chỉ số (log)", "mkt_dd20": "Chỉ số sụt từ đỉnh 20 phiên",
    "breadth": "Độ rộng thị trường", "floor_share": "Tỷ lệ mã giảm sàn toàn sàn", "mkt_frgn": "Khối ngoại ròng toàn sàn / GTGD",
}
SUSPECT_JUMP = config.HOSE_BAND + 0.005


def load_panel(con, start=None) -> tuple:
    where = "WHERE d.trade_date >= ?" if start else ""
    params = [start] if start else []
    panel = db.query(con, """SELECT d.symbol, d.trade_date, d.open, d.high, d.low, d.close, d.volume, d.value,
            s.close_raw, s.total_match, s.total_match_value, s.total_buy, s.total_sell,
            s.foreign_buy_val, s.foreign_sell_val, s.remain_room, s.total_room
        FROM daily d LEFT JOIN summary s USING (symbol, trade_date) %s ORDER BY d.symbol, d.trade_date""" % where, params)
    market = db.query(con, "SELECT * FROM market ORDER BY trade_date")
    sectors = db.query(con, "SELECT symbol, icb_name FROM securities")
    return panel, market, sectors


def _units(p: pd.DataFrame) -> tuple:
    recent = p[p["trade_date"] >= p["trade_date"].max() - pd.Timedelta(days=365)]
    pu = price_unit(recent["close_raw"].fillna(recent["close"]))
    est = (recent["total_match"] * recent["close_raw"] * pu / recent["total_match_value"]).replace([np.inf, -np.inf], np.nan)
    med = est[(est > 0)].median()
    vu = 10.0 ** round(np.log10(med)) if pd.notna(med) and med > 0 else 1.0
    return pu, vu


def _market_features(m: pd.DataFrame) -> pd.DataFrame:
    m = m.sort_values("trade_date").copy()
    r = m["index_value"] / m["index_value"].shift(1) - 1
    r = r.where(r.abs() < 0.2)
    tot = (m["advance"] + m["decline"] + m["no_change"]).where(lambda x: x > 0)
    out = pd.DataFrame({"trade_date": m["trade_date"]})
    out["mkt_ret1"] = r
    out["mkt_ret5"] = m["index_value"] / m["index_value"].shift(5) - 1
    out["log_mkt_vol"] = np.log(np.sqrt((r ** 2).ewm(alpha=1 - config.EWMA_LAMBDA, adjust=False, ignore_na=True).mean()) + 1e-6)
    out["mkt_dd20"] = m["index_value"] / m["index_value"].rolling(20, min_periods=5).max() - 1
    out["breadth"] = (m["advance"] - m["decline"]) / tot
    out["floor_share"] = m["floor"] / tot
    out["mkt_frgn"] = (m["foreign_buy_val"] - m["foreign_sell_val"]) / m["total_match_value"].where(lambda x: x > 0)
    return out


def _rev_roll_max(s: pd.Series, n: int) -> pd.Series:
    return s[::-1].rolling(n, min_periods=1).max()[::-1].shift(-1)


def _off_hose(p: pd.DataFrame, r: pd.Series, gap: pd.Series, k: pd.Series) -> pd.Series:
    strong = (r.abs() > config.REGIME_JUMP) & (gap == 1) & (k >= 5)
    sd = p.loc[strong, ["symbol", "trade_date"]].copy()
    if sd.empty:
        return pd.Series(False, index=p.index)
    sd["prev"] = sd.groupby("symbol")["trade_date"].shift()
    clustered = sd[(sd["trade_date"] - sd["prev"]).dt.days <= config.REGIME_WINDOW_DAYS]
    if clustered.empty:
        return pd.Series(False, index=p.index)
    end = clustered.groupby("symbol")["trade_date"].max()
    lim = pd.to_datetime(p["symbol"].map(end))
    return (lim.notna() & (p["trade_date"] <= lim)).astype(bool)


def build(panel: pd.DataFrame, market: pd.DataFrame, sectors: pd.DataFrame | None = None) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame(columns=["symbol", "trade_date"] + FEATURES)
    p = panel.copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    p = p[(p["close"] > 0) & ~(p["high"] < p["low"])].sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    pu, vu = _units(p)

    cal = pd.Index(sorted(set(pd.to_datetime(market["trade_date"])) |
                          set(p.groupby("trade_date").size().loc[lambda s: s >= 5].index)))
    p["didx"] = cal.get_indexer(p["trade_date"])
    p = p[p["didx"] >= 0].copy()

    g = p.groupby("symbol", sort=False)
    gap = g["didx"].diff()
    r = p["close"] / g["close"].shift(1) - 1
    p["suspect"] = (r.abs() > SUSPECT_JUMP) | (gap > 1)
    p["ret1"] = r.where(~p["suspect"])
    p["off_hose"] = _off_hose(p, r, gap, g.cumcount())
    g = p.groupby("symbol", sort=False)

    p["n_hist"] = g.cumcount() + 1
    p["ret5"] = p["close"] / g["close"].shift(5) - 1
    p["ret20"] = p["close"] / g["close"].shift(20) - 1
    lam = 1 - config.EWMA_LAMBDA
    p["vol_ewma"] = np.sqrt(g["ret1"].transform(lambda x: (x ** 2).ewm(alpha=lam, adjust=False, ignore_na=True).mean()))
    p["log_vol_ewma"] = np.log(p["vol_ewma"] + 1e-6)
    long_sd = g["ret1"].transform(lambda x: x.rolling(config.LONG_VOL_WIN, min_periods=60).std())
    p["vol_ratio"] = p["vol_ewma"] / long_sd
    hl = np.log(p["high"] / p["low"]).where(p["low"] > 0) ** 2
    p["log_pk_vol"] = np.log(np.sqrt(hl.groupby(p["symbol"]).transform(
        lambda x: x.rolling(20, min_periods=10).mean()) / (4 * np.log(2))) + 1e-6)
    p["dd20"] = p["close"] / g["close"].transform(lambda x: x.rolling(20, min_periods=5).max()) - 1
    down = (p["ret1"] < 0).astype(int)
    p["down_streak"] = down.groupby((down != down.groupby(p["symbol"]).shift()).cumsum()).cumsum().clip(upper=config.STREAK_CAP)
    p["near_floor_today"] = (p["ret1"] <= config.NEAR_FLOOR).astype(float)

    val = p["total_match_value"].where(p["total_match_value"] > 0) * vu
    val = val.fillna(p["volume"] * p["close_raw"].fillna(p["close"]) * pu)
    p["value_vnd"] = val
    p["adv20"] = val.groupby(p["symbol"]).transform(lambda x: x.rolling(config.ADV_WIN, min_periods=10).mean())
    p["log_adv"] = np.log(p["adv20"] + 1.0)
    illiq = (p["ret1"].abs() / (val / 1e9)).replace([np.inf, -np.inf], np.nan)
    p["log_amihud"] = np.log1p(illiq.groupby(p["symbol"]).transform(lambda x: x.rolling(config.ADV_WIN, min_periods=10).mean()))
    lv = np.log1p(p["total_match"].fillna(p["volume"]).clip(lower=0))
    mu = lv.groupby(p["symbol"]).transform(lambda x: x.shift(1).rolling(config.Z_WIN, min_periods=20).mean())
    sd = lv.groupby(p["symbol"]).transform(lambda x: x.shift(1).rolling(config.Z_WIN, min_periods=20).std())
    p["vol_z"] = ((lv - mu) / sd.clip(lower=0.10)).clip(-10, 10)

    tb, ts = p["total_buy"], p["total_sell"]
    p["imb"] = ((tb - ts) / (tb + ts)).where((tb > 0) & (ts > 0))
    p["imb5"] = p["imb"].groupby(p["symbol"]).transform(lambda x: x.rolling(5, min_periods=3).mean())
    fnet = (p["foreign_buy_val"] - p["foreign_sell_val"]) * vu
    p["frgn_flow5"] = fnet.groupby(p["symbol"]).transform(lambda x: x.rolling(5, min_periods=3).sum()) / p["adv20"]
    p["frgn_flow5"] = p["frgn_flow5"].clip(-5, 5)
    ok_room = (p["total_room"] > 0) & (p["remain_room"] <= p["total_room"] * 1.0001) & (p["remain_room"] >= 0)
    p["room_used"] = (1 - p["remain_room"] / p["total_room"]).where(ok_room)

    mf = _market_features(market.assign(trade_date=pd.to_datetime(market["trade_date"]))) if len(market) else \
        pd.DataFrame(columns=["trade_date"] + [c for c in FEATURES if c.startswith("mkt_") or c in ("breadth", "floor_share")])
    agg = fnet.groupby(p["trade_date"]).sum(min_count=1).rename("frgn_net_all").reset_index()
    if len(mf):
        tmv = market.assign(trade_date=pd.to_datetime(market["trade_date"]))[["trade_date", "total_match_value"]]
        agg = agg.merge(tmv, on="trade_date", how="left")
        agg["mkt_frgn"] = (agg["frgn_net_all"] / agg["total_match_value"].where(lambda x: x > 0)).clip(-1, 1)
        mf = mf.drop(columns=["mkt_frgn"]).merge(agg[["trade_date", "mkt_frgn"]], on="trade_date", how="left")
    p = p.merge(mf, on="trade_date", how="left")
    p["rel_ret1"] = p["ret1"] - p["mkt_ret1"]

    g = p.groupby("symbol", sort=False)
    nxt_ok = (g["didx"].shift(-1) - p["didx"] == 1) & ~g["suspect"].shift(-1, fill_value=True)
    p["r_next"] = (g["close"].shift(-1) / p["close"] - 1).where(nxt_ok)
    p["y1"] = (p["r_next"] <= config.TARGET_1D).astype(float).where(p["r_next"].notna())
    fwd_bad = g["suspect"].transform(lambda s: _rev_roll_max(s.astype(float), config.H5))
    ok5 = (g["didx"].shift(-config.H5) - p["didx"] == config.H5) & (fwd_bad == 0)
    p["r_5"] = (g["close"].shift(-config.H5) / p["close"] - 1).where(ok5)
    p["y5"] = (p["r_5"] <= config.TARGET_5D).astype(float).where(p["r_5"].notna())

    p["price_vnd"] = p["close_raw"].fillna(p["close"]) * pu
    p["eligible"] = (p["n_hist"] >= config.MIN_HISTORY) & (p["adv20"] >= config.MIN_ADV20_VALUE) \
        & (p["price_vnd"] >= config.MIN_PRICE_VND) & ~p["suspect"] & ~p["off_hose"]
    if sectors is not None and len(sectors):
        p = p.merge(sectors.rename(columns={"icb_name": "sector"}), on="symbol", how="left")
    else:
        p["sector"] = None
    p["sector"] = p["sector"].fillna("Khác")
    keep = ["symbol", "trade_date", "sector", "close", "price_vnd", "adv20", "value_vnd", "vol_ewma", "eligible",
            "suspect", "off_hose", "r_next", "r_5", "y1", "y5"] + FEATURES
    out = p[keep].copy()
    out[FEATURES] = out[FEATURES].replace([np.inf, -np.inf], np.nan)
    out.attrs["price_unit"] = pu
    out.attrs["value_unit"] = vu
    return out


def from_db(con, start=None) -> pd.DataFrame:
    panel, market, sectors = load_panel(con, start)
    return build(panel, market, sectors)
