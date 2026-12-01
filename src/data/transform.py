from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

DAILY_COLS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "value"]
SUMMARY_MAP = {
    "symbol": "symbol", "tradingDate": "trade_date", "close": "close_raw", "totalMatch": "total_match",
    "totalMatchValue": "total_match_value", "totalBuy": "total_buy", "totalSell": "total_sell",
    "totalTradeBuy": "total_trade_buy", "totalTradeSell": "total_trade_sell",
    "totalForeignBuy": "foreign_buy_vol", "totalForeignBuyValue": "foreign_buy_val",
    "totalForeignSell": "foreign_sell_vol", "totalForeignSellValue": "foreign_sell_val",
    "remainForeignRoom": "remain_room", "totalForeignRoom": "total_room",
    "totalDeal": "deal_vol", "totalDealValue": "deal_val",
}
MARKET_MAP = {
    "tradingDate": "trade_date", "indexValue": "index_value", "indexChangePercentage": "index_change_pct",
    "totalMatchValue": "total_match_value", "totalAdvanceStock": "advance", "totalDeclineStock": "decline",
    "totalNoChangeStock": "no_change", "totalCeilingStock": "ceiling", "totalFloorStock": "floor",
    "totalBuyForeignValue": "foreign_buy_val", "totalSellForeignValue": "foreign_sell_val",
    "netPurchasesForeignValue": "foreign_net_val", "totalPropBuyValue": "prop_buy_val",
    "totalPropSellValue": "prop_sell_val",
}
SEC_COLS = ["symbol", "board", "name", "icb_code", "icb_name", "listed_share", "as_of"]
LIMIT_COLS = ["symbol", "trade_date", "ref_price", "ceiling", "floor"]
_STOCK = re.compile(r"^[A-Z]{3}$")


def to_date(s: pd.Series) -> pd.Series:
    txt = s.astype(str).str.strip().str[:10].str.replace("-", "/", regex=False)
    return pd.to_datetime(txt, format="%Y/%m/%d", errors="coerce").dt.date


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _frame(rows: List[Dict[str, Any]], mapping: Dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(rows).rename(columns=mapping)
    for c in mapping.values():
        if c not in df:
            df[c] = None
    return df[list(dict.fromkeys(mapping.values()))].copy()


def daily(rows: List[Dict[str, Any]], symbol: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=DAILY_COLS)
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"symbol": symbol, "trade_date": to_date(df["tradingDate"])})
    for c in ("open", "high", "low", "close", "volume", "value"):
        out[c] = to_num(df[c]) if c in df else float("nan")
    out = out.dropna(subset=["trade_date"])
    return out.drop_duplicates(["symbol", "trade_date"], keep="last")[DAILY_COLS].reset_index(drop=True)


def summary(rows: List[Dict[str, Any]], symbol: str) -> pd.DataFrame:
    cols = list(SUMMARY_MAP.values())
    if not rows:
        return pd.DataFrame(columns=cols)
    df = _frame(rows, SUMMARY_MAP)
    df["symbol"] = df["symbol"].fillna(symbol).astype(str)
    df["trade_date"] = to_date(df["trade_date"])
    for c in cols[2:]:
        df[c] = to_num(df[c])
    df = df.dropna(subset=["trade_date"])
    return df.drop_duplicates(["symbol", "trade_date"], keep="last")[cols].reset_index(drop=True)


def market(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    cols = list(MARKET_MAP.values())
    if not rows:
        return pd.DataFrame(columns=cols)
    df = _frame(rows, MARKET_MAP)
    df["trade_date"] = to_date(df["trade_date"])
    for c in cols[1:]:
        df[c] = to_num(df[c])
    df = df.dropna(subset=["trade_date"])
    df["_n"] = df[["advance", "decline", "no_change"]].sum(axis=1, min_count=1).fillna(-1)
    df = df.sort_values(["trade_date", "_n"]).drop_duplicates(["trade_date"], keep="last")
    return df[cols].reset_index(drop=True)


def securities(rows: List[Dict[str, Any]], as_of) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=SEC_COLS)
    df = pd.DataFrame(rows)
    sym = df["symbol"].astype(str).str.strip().str.upper() if "symbol" in df else pd.Series([], dtype=str)
    out = pd.DataFrame({
        "symbol": sym,
        "board": df["board"] if "board" in df else None,
        "name": df["symbolNameVi"] if "symbolNameVi" in df else None,
        "icb_code": df["icbCode"].astype(str) if "icbCode" in df else None,
        "icb_name": df["icbName"] if "icbName" in df else None,
        "listed_share": to_num(df["listedShare"]) if "listedShare" in df else float("nan"),
        "as_of": as_of,
    })
    if "cwUnderlyingSymbol" in df:
        out = out[df["cwUnderlyingSymbol"].isna() | (df["cwUnderlyingSymbol"].astype(str).str.strip() == "")
                  | (df["cwUnderlyingSymbol"].astype(str) == "None")]
    out = out[out["symbol"].str.match(_STOCK)]
    return out.drop_duplicates("symbol", keep="last")[SEC_COLS].reset_index(drop=True)


def limits(rows: List[Dict[str, Any]], symbols=None) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=LIMIT_COLS)
    df = pd.DataFrame(rows).rename(columns={"tradingDate": "trade_date", "refPrice": "ref_price",
                                            "ceilingPrice": "ceiling", "floorPrice": "floor"})
    for c in LIMIT_COLS:
        if c not in df:
            df[c] = None
    df = df[LIMIT_COLS].copy()
    df["trade_date"] = to_date(df["trade_date"])
    for c in ("ref_price", "ceiling", "floor"):
        df[c] = to_num(df[c])
    df = df.dropna(subset=["trade_date", "symbol"])
    if symbols is not None:
        df = df[df["symbol"].isin(set(symbols))]
    return df.drop_duplicates(["symbol", "trade_date"], keep="last").reset_index(drop=True)


CA_COLS = ["symbol", "event_title", "exright_date", "record_date", "issue_date", "exchange", "ratio", "event_type"]
_CA_TYPES = [
    ("Cổ tức tiền", ("bằng tiền",)),
    ("Cổ phiếu thưởng / cổ tức cổ phiếu", ("cổ phiếu thưởng", "bằng cổ phiếu", "thưởng cổ phiếu")),
    ("Quyền mua / phát hành thêm", ("quyền mua", "phát hành thêm", "chào bán")),
    ("Đại hội / lấy ý kiến cổ đông", ("đại hội", "lấy ý kiến", "đhđcđ", "đhcđ")),
    ("Giao dịch nội bộ", ("nội bộ", "cđl", "cổ đông lớn")),
]
PRICE_ADJUSTING = {"Cổ tức tiền", "Cổ phiếu thưởng / cổ tức cổ phiếu", "Quyền mua / phát hành thêm"}


def event_type(title: str) -> str:
    t = str(title or "").lower()
    for name, keys in _CA_TYPES:
        if any(k in t for k in keys):
            return name
    return "Khác"


def corp_actions(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=CA_COLS)
    df = pd.DataFrame(rows).rename(columns={"eventTitle": "event_title", "exrightDate": "exright_date",
                                            "recordDate": "record_date", "issueDate": "issue_date"})
    for c in CA_COLS[:-1]:
        if c not in df:
            df[c] = None
    for c in ("exright_date", "record_date", "issue_date"):
        df[c] = to_date(df[c].fillna(""))
    df["ratio"] = to_num(df["ratio"])
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["event_title"] = df["event_title"].astype(str).str.strip()
    df["event_type"] = df["event_title"].map(event_type)
    df = df[df["symbol"].str.len() > 0]
    return df.drop_duplicates(["symbol", "event_title"], keep="last")[CA_COLS].reset_index(drop=True)
