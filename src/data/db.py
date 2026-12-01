from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

import duckdb
import pandas as pd

from .. import config

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS securities (
        symbol VARCHAR PRIMARY KEY, board VARCHAR, name VARCHAR, icb_code VARCHAR, icb_name VARCHAR,
        listed_share DOUBLE, as_of DATE)""",
    """CREATE TABLE IF NOT EXISTS daily (
        symbol VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume DOUBLE, value DOUBLE, PRIMARY KEY (symbol, trade_date))""",
    """CREATE TABLE IF NOT EXISTS summary (
        symbol VARCHAR, trade_date DATE, close_raw DOUBLE, total_match DOUBLE, total_match_value DOUBLE,
        total_buy DOUBLE, total_sell DOUBLE, total_trade_buy DOUBLE, total_trade_sell DOUBLE,
        foreign_buy_vol DOUBLE, foreign_buy_val DOUBLE, foreign_sell_vol DOUBLE, foreign_sell_val DOUBLE,
        remain_room DOUBLE, total_room DOUBLE, deal_vol DOUBLE, deal_val DOUBLE,
        PRIMARY KEY (symbol, trade_date))""",
    """CREATE TABLE IF NOT EXISTS market (
        trade_date DATE PRIMARY KEY, index_value DOUBLE, index_change_pct DOUBLE, total_match_value DOUBLE,
        advance DOUBLE, decline DOUBLE, no_change DOUBLE, ceiling DOUBLE, floor DOUBLE,
        foreign_buy_val DOUBLE, foreign_sell_val DOUBLE, foreign_net_val DOUBLE,
        prop_buy_val DOUBLE, prop_sell_val DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS limits (
        symbol VARCHAR, trade_date DATE, ref_price DOUBLE, ceiling DOUBLE, floor DOUBLE,
        PRIMARY KEY (symbol, trade_date))""",
    """CREATE TABLE IF NOT EXISTS predictions (
        asof_date DATE, symbol VARCHAR, target VARCHAR, model VARCHAR, prob DOUBLE, level VARCHAR,
        model_version VARCHAR, created_at TIMESTAMP, PRIMARY KEY (asof_date, symbol, target, model))""",
    """CREATE TABLE IF NOT EXISTS index_daily (
        symbol VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume DOUBLE, value DOUBLE, PRIMARY KEY (symbol, trade_date))""",
    """CREATE TABLE IF NOT EXISTS corp_actions (
        symbol VARCHAR, event_title VARCHAR, exright_date DATE, record_date DATE, issue_date DATE,
        exchange VARCHAR, ratio DOUBLE, event_type VARCHAR, fetched_at TIMESTAMP,
        PRIMARY KEY (symbol, event_title))""",
    """CREATE TABLE IF NOT EXISTS global_daily (series VARCHAR, trade_date DATE, value DOUBLE,
        PRIMARY KEY (series, trade_date))""",
    """CREATE TABLE IF NOT EXISTS results (name VARCHAR PRIMARY KEY, payload VARCHAR, created_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS fetch_log (
        task VARCHAR, item VARCHAR, rows BIGINT, status VARCHAR, detail VARCHAR,
        logged_at TIMESTAMP DEFAULT current_timestamp)""",
]


class DBUnavailable(Exception):
    pass


def connect(path: Union[str, Path, None] = None) -> duckdb.DuckDBPyConnection:
    p = str(path if path is not None else config.DB_PATH)
    if p != ":memory:":
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    try:
        con = duckdb.connect(p)
    except Exception as e:
        raise DBUnavailable("Khong mo duoc %s de ghi (co the dashboard hoac lenh khac dang mo). Chi tiet: %s"
                            % (p, str(e)[:200]))
    for stmt in SCHEMA:
        con.execute(stmt)
    return con


def connect_ro(path: Union[str, Path, None] = None) -> duckdb.DuckDBPyConnection:
    p = Path(path if path is not None else config.DB_PATH)
    if not p.exists():
        raise DBUnavailable("Chua co file du lieu %s." % p)
    try:
        return duckdb.connect(str(p), read_only=True)
    except Exception as e:
        raise DBUnavailable("Khong mo duoc %s (co the lenh cap nhat dang ghi). Doi lenh kia xong roi thu lai. "
                            "Chi tiet: %s" % (p.name, str(e)[:200]))


def has_table(con, table: str) -> bool:
    r = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchall()
    return bool(r and r[0][0])


def upsert(con, table: str, df: Optional[pd.DataFrame]) -> int:
    if df is None or df.empty:
        return 0
    cols = ", ".join(df.columns)
    con.register("_incoming", df)
    try:
        con.execute("INSERT OR REPLACE INTO %s (%s) SELECT %s FROM _incoming" % (table, cols, cols))
    finally:
        con.unregister("_incoming")
    return len(df)


def insert_new(con, table: str, df: Optional[pd.DataFrame], key_cols) -> int:
    if df is None or df.empty:
        return 0
    cols = ", ".join(df.columns)
    on = " AND ".join("t.%s = i.%s" % (c, c) for c in key_cols)
    con.register("_incoming", df)
    try:
        n = con.execute("SELECT count(*) FROM _incoming i WHERE NOT EXISTS (SELECT 1 FROM %s t WHERE %s)"
                        % (table, on)).fetchall()[0][0]
        con.execute("INSERT INTO %s (%s) SELECT %s FROM _incoming i WHERE NOT EXISTS (SELECT 1 FROM %s t WHERE %s)"
                    % (table, cols, ", ".join("i." + c for c in df.columns), table, on))
    finally:
        con.unregister("_incoming")
    return int(n)


def replace_table(con, table: str, df: pd.DataFrame) -> int:
    con.register("_incoming", df)
    try:
        con.execute("CREATE OR REPLACE TABLE %s AS SELECT * FROM _incoming" % table)
    finally:
        con.unregister("_incoming")
    return len(df)


def query(con, sql: str, params=None) -> pd.DataFrame:
    return con.execute(sql, params or []).df()


def set_meta(con, key: str, value: Any) -> None:
    con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", [key, str(value)])


def get_meta(con, key: str, default: Optional[str] = None) -> Optional[str]:
    if not has_table(con, "meta"):
        return default
    r = con.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchall()
    return r[0][0] if r else default


def save_result(con, name: str, obj: Any) -> None:
    con.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?)",
                [name, json.dumps(obj, ensure_ascii=False, default=str), pd.Timestamp.now().to_pydatetime()])


def load_result(con, name: str) -> Any:
    if not has_table(con, "results"):
        return None
    r = con.execute("SELECT payload FROM results WHERE name = ?", [name]).fetchall()
    return json.loads(r[0][0]) if r else None


def log_fetch(con, task: str, item: str, rows: int, status: str = "ok", detail: str = "") -> None:
    con.execute("INSERT INTO fetch_log (task, item, rows, status, detail) VALUES (?, ?, ?, ?, ?)",
                [task, item, int(rows), status, detail[:500]])


def last_date(con, table: str, symbol: Optional[str] = None):
    if symbol is None:
        r = con.execute("SELECT max(trade_date) FROM %s" % table).fetchall()[0]
    else:
        r = con.execute("SELECT max(trade_date) FROM %s WHERE symbol = ?" % table, [symbol]).fetchall()[0]
    return r[0] if r and r[0] is not None else None


def is_demo(con) -> bool:
    return get_meta(con, "is_demo", "0") == "1"
