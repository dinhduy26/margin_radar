from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import config
from src.analytics import conclusion as CC
from src.analytics import thermo as TH
from src.data import db, demo, ingest, transform
from src.finance import stress as STR
from src.finance.margin import Position

from .fakes import FakeResp


def test_demo_uses_real_tickers_and_many_dimensions(demo_data):
    d = demo_data
    syms = set(d["daily"]["symbol"])
    assert {"FPT", "VCB", "HPG"} <= syms
    assert set(d["dead"]) & {"FLC", "ROS", "HAI", "AMD", "HVG", "DLG", "KSA", "VHG"}
    assert not syms & set(d["dead"])
    assert d["securities"]["icb_name"].nunique() >= 5
    assert set(d["index_daily"]["symbol"]) == {"VN30"}
    ix = demo.generate(end=date(2025, 6, 30), start=date(2024, 6, 3), n_live=12, n_dead=0, seed=1)["index_daily"]
    assert {"VN30", "VN30F1M"} == set(ix["symbol"])
    assert pd.Timestamp(ix[ix["symbol"] == "VN30F1M"]["trade_date"].min()) >= pd.Timestamp(demo.FUT_FROM)
    m = d["market"].set_index("trade_date")
    early = m.index < date(2023, 6, 1)
    assert (m.loc[early, "prop_buy_val"] == 0).all() and (m.loc[~early, "prop_buy_val"] > 0).all()
    s = d["summary"]
    assert s["foreign_buy_val"].gt(0).mean() > 0.9 and s["total_buy"].ne(s["total_sell"]).mean() > 0.9
    ca = d["corp_actions"]
    assert set(ca["event_type"]) >= {"Cổ tức tiền", "Cổ phiếu thưởng / cổ tức cổ phiếu", "Đại hội / lấy ý kiến cổ đông"}
    assert pd.to_datetime(ca["exright_date"]).max() > pd.Timestamp(d["daily"]["trade_date"].max())


def test_event_type_and_corp_action_parsing():
    assert transform.event_type("Trả cổ tức năm 2025 bằng tiền, 1.000 đồng/CP") == "Cổ tức tiền"
    assert transform.event_type("Thưởng cổ phiếu tỷ lệ 10:1") == "Cổ phiếu thưởng / cổ tức cổ phiếu"
    assert transform.event_type("Phát hành thêm cổ phiếu, quyền mua 5:1") == "Quyền mua / phát hành thêm"
    assert transform.event_type("Đại hội đồng cổ đông thường niên") == "Đại hội / lấy ý kiến cổ đông"
    assert transform.event_type("Thông báo khác") == "Khác"
    df = transform.corp_actions([{"symbol": "fpt ", "eventTitle": "Trả cổ tức bằng tiền", "exrightDate": "2026/12/02",
                                  "recordDate": "", "issueDate": None, "exchange": "HOSE", "ratio": "0.97"}])
    assert df.loc[0, "symbol"] == "FPT" and df.loc[0, "ratio"] == pytest.approx(0.97)
    con = db.connect(":memory:")
    df["fetched_at"] = pd.Timestamp.now()
    assert db.upsert(con, "corp_actions", df) == 1
    assert con.execute("SELECT count(*) FROM corp_actions WHERE record_date IS NULL").fetchone()[0] == 1


class _FredSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params["series_id"])
        return FakeResp(200, {"observations": [{"date": "2026-11-27", "value": "15.2"}, {"date": "2026-11-28", "value": "."}]})


def test_fred_is_optional(monkeypatch):
    con = db.connect(":memory:")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert ingest.update_fred(con, date(2026, 11, 30), session=_FredSession()) == 0
    monkeypatch.setenv("FRED_API_KEY", "x")
    sess = _FredSession()
    assert ingest.update_fred(con, date(2026, 11, 30), session=sess) == len(config.FRED_SERIES)
    assert sorted(sess.calls) == sorted(config.FRED_SERIES)


def test_thermo_percentile_is_point_in_time():
    x = pd.Series(np.random.default_rng(1).normal(size=400), index=pd.bdate_range("2024-01-01", periods=400))
    a = TH._pit_percentile(x, 250)
    y = x.copy()
    y.iloc[300:] = 100.0
    b = TH._pit_percentile(y, 250)
    pd.testing.assert_series_equal(a.iloc[:300], b.iloc[:300])
    assert a.dropna().between(0, 1).all()
    assert TH.category(0.1) == "Tiêu cực" and TH.category(0.3) == "Thận trọng"
    assert TH.category(0.5) == "Trung tính" and TH.category(0.9) == "Tích cực" and TH.category(np.nan) is None


def test_thermo_analyze_on_demo(demo_db, tmp_path):
    import shutil
    p = tmp_path / "t.duckdb"
    shutil.copy(demo_db, p)
    con = db.connect(p)
    try:
        res = TH.analyze(con)
        t = con.execute("SELECT * FROM thermo").df()
    finally:
        con.close()
    assert res["ok"] and len(res["validation"]) == 4
    assert t["composite"].dropna().between(0, 1).all()
    assert res["signals_since"]["breadth5"] is not None and res["signals_since"]["basis"] is None
    assert t["n_signals"].max() >= 7


def test_stress_episodes_and_margin_path(demo_data):
    m = demo_data["market"]
    idx = pd.Series(m["index_value"].to_numpy(), index=pd.to_datetime(m["trade_date"]))
    eps = STR.locate(idx)
    assert len(eps) >= 3
    for e in eps:
        assert e["peak"] < e["trough"] and e["index_drop"] < 0
    d = demo_data["daily"]
    closes = d.pivot_table(index=pd.to_datetime(d["trade_date"]), columns="symbol", values="close").reindex(idx.index)
    pos = [Position("FPT", 1000), Position("HPG", 2000)]
    px = {"FPT": 50000.0, "HPG": 25000.0}
    mv = 1000 * 50000 + 2000 * 25000
    safe = STR.run(pos, px, 0.0, 0.0, closes, idx, eps[0], 0.35, 0.25)
    assert safe["call_session"] is None and safe["min_ratio"] == pytest.approx(1.0)
    worst = min(eps, key=lambda e: e["index_drop"])
    hot = STR.run(pos, px, 0.0, 0.62 * mv, closes, idx, worst, 0.35, 0.25)
    assert hot["call_session"] is not None and hot["min_ratio"] < 0.35
    assert len(hot["ratio_path"]) == hot["sessions"]


def test_conclusion_rules_are_neutral():
    mv = CC.market_view(1.8, "Tiêu cực", ["độ rộng (0,05)"], [])
    assert mv["tone"] == "Rủi ro cao"
    mixed = CC.market_view(0.6, "Thận trọng", [], [])
    assert mixed["tone"] == "Cần thận trọng" and any("chưa cùng chiều" in x for x in mixed["lines"])
    assert CC.market_view(None, None, [], [])["tone"] == "Chưa đủ dữ liệu"
    g = CC.risk_group(100, 15, 10, ["AAA (20%)"], "Ngân hàng (5%)", "tất cả", 0.08)
    assert g["tone"] == "Tập trung"
    rep = {"ratio": 0.30, "m_call": 0.35, "m_force": 0.25, "drop_to_call": 0.0, "drop_to_force": 0.1, "p_call_1": 0.5,
           "p_call_5": 0.6, "var95_5": 0.12, "mv": 1e9}
    pv = CC.portfolio_view(rep, ["AAA"], [], None)
    assert pv["tone"] == "Mong manh"
    sc = CC.scenarios([{"category": c, "days": 100, "mean_fwd": 0.0, "p_drop3": 0.1, "p_drop5": 0.02, "base_p_drop3": 0.1}
                       for c in TH.CATS], "Thận trọng", rep)
    assert [s["name"] for s in sc] == ["Thuận lợi", "Cơ sở", "Bất lợi"]
    changes = CC.what_changes(pd.Series({"breadth5": 0.05, "frgn5": 0.1, "liq": 0.15, "trend50": 0.18, "prop5": 0.95}))
    assert len(changes) == 4
    text = " ".join(" ".join(x["lines"]) for x in (mv, mixed, g, pv)) + " ".join(" ".join(s["lines"]) for s in sc)
    for bad in ("nên mua", "nên bán", "khuyến nghị mua", "khuyến nghị bán"):
        assert bad not in text.lower()


def test_parse_portfolio():
    from src.app.dashboard import parse_portfolio
    pos, bad = parse_portfolio("fpt 5000\nHPG: 10.000\nMWG\nXYZ abc\n\nVNM 0")
    assert [(p.symbol, p.qty) for p in pos] == [("FPT", 5000), ("HPG", 10000)]
    assert bad == ["MWG", "XYZ abc"]
