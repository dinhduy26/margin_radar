from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Callable, Iterable, List, Optional

import pandas as pd
import requests

from .. import config
from ..ssi_api.client import SSIClient, SSIError
from . import db, transform

log = logging.getLogger("margin_radar.ingest")


def refresh_securities(client: SSIClient, con, as_of: date) -> List[str]:
    df = transform.securities(client.securities_by_board(config.BOARD), as_of)
    if df.empty:
        raise SSIError("securitiesByBoard tra ve danh sach rong cho san %s" % config.BOARD)
    db.upsert(con, "securities", df)
    db.log_fetch(con, "securities", config.BOARD, len(df))
    return sorted(df["symbol"].tolist())


def _start_for(con, table: str, sym: str, start: date) -> date:
    last = db.last_date(con, table, sym)
    if last is None or last < start:
        return start
    return max(start, last - timedelta(days=config.UPDATE_LOOKBACK_DAYS))


def update_symbol(client: SSIClient, con, sym: str, start: date, end: date) -> int:
    s1 = _start_for(con, "daily", sym, start)
    d = transform.daily(client.ohlc_daily(sym, s1, end), sym)
    n1 = db.upsert(con, "daily", d)
    s2 = _start_for(con, "summary", sym, start)
    s = transform.summary(client.securities_summary(sym, s2, end), sym)
    n2 = db.upsert(con, "summary", s)
    db.log_fetch(con, "symbol", sym, n1 + n2, detail="%s..%s daily=%d summary=%d" % (s1, end, n1, n2))
    return n1 + n2


def trading_dates(con, start: date, end: date, min_symbols: int = 5) -> List[date]:
    n_sym = con.execute("SELECT count(DISTINCT symbol) FROM daily").fetchall()[0][0] or 1
    min_symbols = max(1, min(min_symbols, n_sym))
    r = con.execute("""SELECT trade_date FROM daily WHERE trade_date BETWEEN ? AND ?
                       GROUP BY trade_date HAVING count(*) >= ? ORDER BY trade_date""",
                    [start, end, min_symbols]).fetchall()
    return [x[0] for x in r]


def update_market(client: SSIClient, con, start: date, end: date, say: Callable[[str], None] = print) -> int:
    have = {x[0] for x in con.execute("SELECT trade_date FROM market").fetchall()}
    recent = end - timedelta(days=config.UPDATE_LOOKBACK_DAYS)
    todo = [d for d in trading_dates(con, start, end) if d not in have or d >= recent]
    total, fails = 0, 0
    for i, d in enumerate(todo, 1):
        try:
            total += db.upsert(con, "market", transform.market(client.index_summary(d)))
        except SSIError as e:
            fails += 1
            db.log_fetch(con, "market", str(d), 0, "error", str(e))
        if i % 250 == 0:
            say("  indexSummary: %d/%d ngay" % (i, len(todo)))
    db.log_fetch(con, "market", "%s..%s" % (start, end), total, "ok" if not fails else "partial",
                 "%d ngay loi" % fails)
    return total


def update_limits(client: SSIClient, con, end: date, symbols: Iterable[str], days: int = 7) -> int:
    try:
        df = transform.limits(client.masterdata(end - timedelta(days=days), end), symbols)
    except SSIError as e:
        db.log_fetch(con, "limits", str(end), 0, "error", str(e))
        return 0
    n = db.upsert(con, "limits", df)
    db.log_fetch(con, "limits", str(end), n)
    return n


def update_index_daily(client: SSIClient, con, end: date) -> int:
    total = 0
    for sym, start in config.INDEX_SYMBOLS.items():
        last = con.execute("SELECT max(trade_date) FROM index_daily WHERE symbol = ?", [sym]).fetchall()[0][0]
        s = start if last is None else max(start, last - timedelta(days=config.UPDATE_LOOKBACK_DAYS))
        try:
            df = transform.daily(client.ohlc_daily(sym, s, end), sym)
            total += db.upsert(con, "index_daily", df)
            db.log_fetch(con, "index_daily", sym, len(df))
        except Exception as e:
            db.log_fetch(con, "index_daily", sym, 0, "error", str(e))
    return total


def update_corp_actions(client: SSIClient, con, today: date) -> int:
    try:
        rows = client.corporate_actions(today - timedelta(days=config.CORP_ACTION_DAYS_BACK),
                                        today + timedelta(days=config.CORP_ACTION_DAYS_AHEAD))
    except Exception as e:
        db.log_fetch(con, "corp_actions", str(today), 0, "error", str(e))
        return 0
    df = transform.corp_actions(rows)
    df = df[df["exchange"].fillna("").str.upper().isin(["HOSE", "HSX", ""])]
    df["fetched_at"] = pd.Timestamp.now()
    n = db.upsert(con, "corp_actions", df)
    db.log_fetch(con, "corp_actions", str(today), n)
    return n


def update_fred(con, end: date, session=None) -> int:
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        return 0
    sess = session or requests.Session()
    total = 0
    for sid in config.FRED_SERIES:
        last = con.execute("SELECT max(trade_date) FROM global_daily WHERE series = ?", [sid]).fetchall()[0][0]
        start = config.FRED_START if last is None else last - timedelta(days=10)
        try:
            r = sess.get("https://api.stlouisfed.org/fred/series/observations", timeout=30,
                         params={"series_id": sid, "api_key": key, "file_type": "json",
                                 "observation_start": start.isoformat(), "observation_end": end.isoformat()})
            obs = r.json().get("observations", []) if r.status_code == 200 else []
            if r.status_code != 200:
                raise ValueError("HTTP %s" % r.status_code)
        except Exception as e:
            db.log_fetch(con, "fred", sid, 0, "error", str(e)[:200])
            continue
        df = pd.DataFrame({"series": sid, "trade_date": transform.to_date(pd.Series([o.get("date") for o in obs], dtype=str)),
                           "value": pd.to_numeric(pd.Series([o.get("value") for o in obs]), errors="coerce")})
        df = df.dropna()
        total += db.upsert(con, "global_daily", df)
        db.log_fetch(con, "fred", sid, len(df))
    return total


def run_update(client: SSIClient, con, end: date, start: date = config.HISTORY_START,
               symbols: Optional[List[str]] = None, say: Callable[[str], None] = print) -> dict:
    if symbols is None:
        symbols = refresh_securities(client, con, end)
        say("Danh sach co phieu %s: %d ma" % (config.BOARD, len(symbols)))
        if len(symbols) < 150:
            say("CANH BAO: san %s thuong co ~400 co phieu; danh sach chi co %d ma. Kiem tra phan hoi securitiesByBoard."
                % (config.BOARD, len(symbols)))
    failed: List[str] = []
    for i, sym in enumerate(symbols, 1):
        try:
            n = update_symbol(client, con, sym, start, end)
            say("[%d/%d] %s: %d dong" % (i, len(symbols), sym, n))
        except SSIError as e:
            failed.append(sym)
            db.log_fetch(con, "symbol", sym, 0, "error", str(e))
            log.error("%s: %s", sym, e)
            say("[%d/%d] %s: LOI %s" % (i, len(symbols), sym, str(e)[:120]))
    say("Tai indexSummary (do rong thi truong)...")
    n_mkt = update_market(client, con, start, end, say)
    n_lim = update_limits(client, con, end, symbols)
    say("Tai VN30, VN30F1M, su kien quyen...")
    n_idx = update_index_daily(client, con, end)
    n_ca = update_corp_actions(client, con, end)
    n_fred = update_fred(con, end)
    if n_fred:
        say("Da tai %d dong FRED" % n_fred)
    db.set_meta(con, "last_update", end.isoformat())
    db.set_meta(con, "is_demo", "0")
    res = {"symbols": len(symbols), "failed": failed, "market_rows": n_mkt, "limit_rows": n_lim,
           "index_rows": n_idx, "corp_actions": n_ca, "fred_rows": n_fred,
           "api_calls": client.calls, "retries": client.retries}
    db.save_result(con, "last_update", res)
    return res
