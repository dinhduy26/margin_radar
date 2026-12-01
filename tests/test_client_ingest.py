from datetime import date

import pandas as pd
import pytest

from src.data import db, ingest, transform
from src.ssi_api.client import SSIClient, SSIError
from tests.fakes import FakeMarket, FakeResp, FakeSession


def client(routes, **kw):
    sleeps = []
    c = SSIClient("k", "s", session=FakeSession(routes), pause=0, sleep=sleeps.append, **kw)
    return c, sleeps


def test_missing_keys(monkeypatch):
    monkeypatch.delenv("SSI_API_KEY", raising=False)
    monkeypatch.delenv("SSI_API_SECRET", raising=False)
    with pytest.raises(SSIError):
        SSIClient()


def test_token_reused_then_refreshed_near_expiry():
    t = {"now": 1000.0}
    c = SSIClient("k", "s", session=FakeSession({}), pause=0, sleep=lambda x: None, now=lambda: t["now"])
    c.session.post = lambda url, json=None, timeout=None: FakeResp(200, {"accessToken": "A%d" % t["now"], "expiresAt": t["now"] + 800})
    assert c.token() == "A1000"
    t["now"] = 1500
    assert c.token() == "A1000"
    t["now"] = 1750
    assert c.token() == "A1750"


def test_refuses_non_market_data_path():
    c, _ = client({})
    with pytest.raises(SSIError):
        c.get("/api/v3/account/info")


def test_429_waits_then_succeeds():
    calls = {"n": 0}

    def route(p):
        calls["n"] += 1
        return FakeResp(429, {"RetryAfterMs": 3000}) if calls["n"] == 1 else {"data": [{"symbol": "AAA"}]}

    c, sleeps = client({"/api/v3/data/securitiesByBoard": route})
    assert len(c.securities_by_board()) == 1
    assert 3.0 in sleeps and c.retries == 1


def test_401_refreshes_token():
    calls = {"n": 0}

    def route(p):
        calls["n"] += 1
        return FakeResp(401, {}) if calls["n"] == 1 else []

    c, _ = client({"/api/v3/data/securitiesByBoard": route})
    c.securities_by_board()
    assert c.session.token_calls == 2


def test_500_gives_up_with_clear_error():
    c, _ = client({"/api/v3/data/securitiesByBoard": lambda p: FakeResp(503, {})})
    with pytest.raises(SSIError, match="Het so lan thu"):
        c.securities_by_board()


def test_400_raises_with_code_and_message():
    c, _ = client({"/api/v3/data/securitiesByBoard": lambda p: FakeResp(400, {"code": 504211, "msg": "range"})})
    with pytest.raises(SSIError) as e:
        c.securities_by_board()
    assert e.value.code == 504211


def test_network_error_retried():
    import requests
    c, _ = client({})
    state = {"n": 0}

    def get(url, params=None, headers=None, timeout=None):
        state["n"] += 1
        if state["n"] < 3:
            raise requests.ConnectionError("mat mang")
        return FakeResp(200, [])

    c.session.get = get
    assert c.securities_by_board() == []
    assert c.retries == 2


def test_204_is_empty_not_error():
    c, _ = client({"/api/v3/data/indexSummary": lambda p: {"code": 204, "msg": "No Content"}})
    assert c.index_summary(date(2026, 1, 1)) == []


def test_paging_probes_extra_page_when_server_caps():
    data = [{"symbol": "AAA", "tradingDate": "2026/01/%02d" % i} for i in range(1, 26)]

    def route(p):
        s = (p["pageIndex"] - 1) * 20
        return {"data": data[s:s + 20]}

    c, _ = client({"/api/v3/data/securitiesSummary": route})
    assert len(c.securities_summary("AAA", date(2026, 1, 1), date(2026, 1, 31))) == 25


def test_ohlc_daily_uses_datetime_format():
    seen = []
    c, _ = client({"/api/v3/data/ohlc": lambda p: seen.append(p) or {"data": []}})
    c.ohlc_daily("AAA", date(2026, 1, 2), date(2026, 1, 5))
    assert seen[0]["from"] == "2026/01/02 00:00:00" and seen[0]["to"] == "2026/01/05 23:59:59"
    assert seen[0]["timeFrame"] == "1d"


def test_transform_dates_numbers_duplicates():
    rows = [{"tradingDate": "2026/01/02", "close": "10.5", "open": "", "high": "11", "low": "10", "volume": "abc"},
            {"tradingDate": "2026-01-02", "close": "10.6"},
            {"tradingDate": "xx", "close": "1"}]
    d = transform.daily(rows, "AAA")
    assert len(d) == 1 and d["close"].iloc[0] == 10.6
    assert pd.isna(transform.daily(rows[:1], "AAA")["volume"].iloc[0])


def test_securities_keeps_only_stocks():
    m = FakeMarket()
    s = transform.securities(m.board({}), date(2026, 1, 1))
    assert sorted(s["symbol"]) == ["AAA", "BBB", "CCC"]


def test_run_update_full_then_incremental(tmp_path):
    m = FakeMarket(n=40)
    c, _ = client(m.routes())
    con = db.connect(tmp_path / "t.duckdb")
    end = m.days[-1]
    res = ingest.run_update(c, con, end, start=m.days[0], say=lambda s: None)
    assert res["failed"] == []
    assert con.execute("SELECT count(*) FROM daily").fetchall()[0][0] == 3 * 40
    assert con.execute("SELECT count(*) FROM market").fetchall()[0][0] == 40
    assert con.execute("SELECT count(*) FROM limits").fetchall()[0][0] == 3
    assert con.execute("SELECT count(DISTINCT symbol) FROM index_daily").fetchall()[0][0] == 2
    assert sorted(x[0] for x in con.execute("SELECT symbol FROM corp_actions").fetchall()) == ["AAA", "BBB"]
    assert res["corp_actions"] == 2 and res["fred_rows"] == 0
    c.session.log.clear()
    ingest.run_update(c, con, end, start=m.days[0], say=lambda s: None)
    froms = [p["from"] for path, p in c.session.log if path == "/api/v3/data/ohlc"]
    assert all(f[:10] > m.days[0].strftime("%Y/%m/%d") for f in froms)
    assert con.execute("SELECT count(*) FROM daily").fetchall()[0][0] == 3 * 40
    con.close()


def test_one_symbol_failing_does_not_stop_others(tmp_path):
    m = FakeMarket(fail={"BBB"})
    c, _ = client(m.routes())
    con = db.connect(tmp_path / "t.duckdb")
    res = ingest.run_update(c, con, m.days[-1], start=m.days[0], say=lambda s: None)
    assert res["failed"] == ["BBB"]
    assert sorted(x[0] for x in con.execute("SELECT DISTINCT symbol FROM daily").fetchall()) == ["AAA", "CCC"]
    errs = con.execute("SELECT count(*) FROM fetch_log WHERE status = 'error'").fetchall()[0][0]
    assert errs == 1
    con.close()


def test_update_command_refuses_demo_database(tmp_path, monkeypatch):
    from src import run
    from src.analytics import store
    p = tmp_path / "real.duckdb"
    con = db.connect(p)
    db.set_meta(con, "is_demo", "1")
    con.close()
    monkeypatch.setitem(store.SOURCES, "real", (p, tmp_path / "m"))
    monkeypatch.setenv("SSI_API_KEY", "k")
    monkeypatch.setenv("SSI_API_SECRET", "s")
    assert run.main(["update"]) == 2


def test_board_list_paged_or_not():
    full = [{"symbol": "A%02d" % i} for i in range(30)]
    c, _ = client({"/api/v3/data/securitiesByBoard": lambda p: full})
    assert len(c.securities_by_board()) == 30

    def paged(p):
        s = (p["pageIndex"] - 1) * 10
        return {"data": full[s:s + 10]}

    c, _ = client({"/api/v3/data/securitiesByBoard": paged})
    assert len(c.securities_by_board()) == 30


def test_market_keeps_board_row_when_several_rows_per_day():
    rows = [{"tradingDate": "2026/01/05", "indexValue": "1300", "totalAdvanceStock": "20", "totalDeclineStock": "8", "totalNoChangeStock": "2"},
            {"tradingDate": "2026/01/05", "indexValue": "1250", "totalAdvanceStock": "200", "totalDeclineStock": "150", "totalNoChangeStock": "50"}]
    m = transform.market(rows)
    assert len(m) == 1 and m["advance"].iloc[0] == 200


def test_token_survives_short_network_outage():
    import requests
    c, sleeps = client({"/api/v3/data/securitiesByBoard": lambda p: []})
    state = {"n": 0}
    post = c.session.post

    def flaky(url, json=None, timeout=None):
        state["n"] += 1
        if state["n"] < 4:
            raise requests.ConnectionError("mat mang")
        return post(url, json=json, timeout=timeout)

    c.session.post = flaky
    assert c.securities_by_board() == []
    assert sleeps.count(2) >= 1 and 8 in sleeps


def test_token_gives_up_after_long_outage():
    import requests
    c, _ = client({})

    def down(url, json=None, timeout=None):
        raise requests.ConnectionError("mat mang")

    c.session.post = down
    with pytest.raises(SSIError, match="sau 6 lan thu"):
        c.token()
