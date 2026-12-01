import numpy as np
import pandas as pd
import pytest

from src import config
from src.analytics import coverage as COV
from src.analytics import forward as FWD
from src.analytics import model as M
from src.data import db


def test_prep_learns_only_from_training_data():
    tr = pd.DataFrame({"a": [0.0, 1, 2, 3, 4], "b": [0, 0, 1, 0, 0.0]})
    te = pd.DataFrame({"a": [100.0, np.nan], "b": [1.0, 0]})
    p = M.Prep(["a", "b"]).fit(tr)
    x = p.transform(te)
    assert x[0, 0] == pytest.approx((p.hi["a"] - p.mu["a"]) / p.sd["a"])
    assert x[1, 0] == pytest.approx((2 - p.mu["a"]) / p.sd["a"])
    assert p.lo["b"] == 0 and p.hi["b"] == 1


def test_metrics_and_choose_k():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.03).astype(float)
    p = np.clip(0.03 + 0.05 * y + rng.normal(0, 0.01, len(y)), 1e-4, 1)
    m = M.metrics(y, p)
    assert m["auc"] > 0.9 and m["lift10"] > 3
    k, tab = M.choose_k(y, p, 0.03)
    assert k in config.ALERT_MULTIPLES and tab["f1"].max() > 0
    nan = M.metrics(np.zeros(10), np.ones(10) * .1)
    assert np.isnan(nan["auc"])


def test_levels():
    lv = M.levels(np.array([0.01, 0.05, 0.2]), 0.02, 4.0)
    assert list(lv) == ["Bình thường", "Theo dõi", "Cảnh báo"]


def test_walk_forward_is_out_of_sample_and_recovers_planted_signal(demo_feat):
    wf = M.walk_forward(demo_feat, "y1", 2016, ("baseline", "logit"), say=lambda s: None)
    P = wf["predictions"]
    assert P["trade_date"].dt.year.min() == 2016 + config.MIN_TRAIN_YEARS
    pooled = {r["model"]: r for r in wf["pooled"]}
    assert pooled["logit"]["auc"] > 0.6
    assert pooled["logit"]["auc"] > pooled["baseline"]["auc"]
    yr = pd.DataFrame(wf["per_year"])
    assert (yr["train_rows"] > 0).all()


def test_embargo_removes_last_days_before_cutoff(demo_feat):
    d = M.labeled(demo_feat, "y5", 2016)
    tr = M._train_until(d, pd.Timestamp(2020, 1, 1))
    last_days = np.sort(d[d["trade_date"] < pd.Timestamp(2020, 1, 1)]["trade_date"].unique())[-config.EMBARGO_DAYS:]
    assert not tr["trade_date"].isin(last_days).any()


def test_final_fit_and_bias_correction(demo_feat):
    b0 = M.final_fit(demo_feat, "y1", 2016, multiplier=1.0, kinds=("logit",))
    b1 = M.final_fit(demo_feat, "y1", 2016, multiplier=1.3, kinds=("logit",))
    m0, m1 = b0["models"]["logit"]["model"], b1["models"]["logit"]["model"]
    assert m0.shift == 0 and m1.shift > 0
    rows = demo_feat[demo_feat["eligible"]].tail(2000)
    assert m1.adjusted(rows).mean() > m0.adjusted(rows).mean()
    assert np.allclose(m0.raw(rows), m1.raw(rows))
    coef = m0.coefficients()
    assert coef["imb"] < 0 and coef["log_vol_ewma"] > 0


def test_coverage_detects_survivorship(demo_db):
    con = db.connect_ro(demo_db)
    try:
        y = COV.yearly_table(con)
    finally:
        con.close()
    assert y["coverage_rel"].iloc[0] < 0.9 and y["coverage_rel"].iloc[-1] == pytest.approx(1.0)
    s = COV.choose_start_year(y)
    assert (y[y["year"] >= s]["coverage_rel"] >= config.COVERAGE_MIN).all()
    m, note = COV.multiplier(y, s)
    assert m >= 1.0 and note


def test_choose_start_year_requires_all_later_years():
    y = pd.DataFrame({"year": [2010, 2011, 2012, 2013, 2014], "coverage_rel": [0.9, 0.7, 0.88, 0.95, 1.0]})
    assert COV.choose_start_year(y) == 2012
    y2 = pd.DataFrame({"year": [2015, 2016, 2017, 2018], "coverage_rel": [np.nan, np.nan, 0.95, 1.0]})
    assert COV.choose_start_year(y2) == 2017


def test_multiplier_not_estimated_without_credible_floor_data():
    y = pd.DataFrame({"year": [2021, 2022, 2023, 2024], "floor_credible": [False, False, True, True],
                      "floor_rate_ours": [.02, .02, .02, .02], "floor_rate_mkt": [None, None, .03, .03],
                      "our_traded": [1, 1, 1, 1]})
    m, note = COV.multiplier(y, 2021)
    assert m == 1.0 and "khong uoc luong" in note


def test_coverage_excludes_pre_hose_history_and_missing_breadth(tmp_path):
    from datetime import date
    days = pd.bdate_range("2020-01-01", periods=300)
    rows = []
    for s in ("AAA", "BBB"):
        px = 10.0
        for i, d in enumerate(days):
            r = 0.0
            if s == "BBB" and i < 150:
                r = 0.09 if i % 20 == 10 else (-0.09 if i % 20 == 11 else 0.0)
            px *= 1 + r
            rows.append((s, d.date(), px, px, px, px, 1000.0, 1.0))
    con = db.connect(tmp_path / "c.duckdb")
    db.upsert(con, "daily", pd.DataFrame(rows, columns=["symbol", "trade_date", "open", "high", "low", "close", "volume", "value"]))
    mk = pd.DataFrame({"trade_date": [d.date() for d in days], "advance": 1.0, "decline": 0.0, "no_change": 1.0, "floor": 0.0})
    mk.loc[:99, "no_change"] = np.nan
    db.upsert(con, "market", mk)
    y = COV.yearly_table(con)
    con.close()
    tot = y.set_index("year")
    assert tot.loc[2021, "coverage"] == pytest.approx(1.0)
    assert pd.isna(tot.loc[2020, "coverage"])


def test_forward_record_is_immutable_and_refuses_stale(tmp_path, demo_feat):
    b = M.final_fit(demo_feat, "y1", 2016, kinds=("logit",))
    bundles = {"y1": dict(b, version="t1")}
    con = db.connect(tmp_path / "f.duckdb")
    last = demo_feat["trade_date"].max().to_pydatetime().replace(hour=16)
    r1 = FWD.record(con, demo_feat, bundles, now=last)
    assert r1["ok"] and r1["inserted"] > 0
    before = db.query(con, "SELECT symbol, prob FROM predictions ORDER BY symbol")
    bundles["y1"]["models"]["logit"]["model"].shift += 2.0
    r2 = FWD.record(con, demo_feat, bundles, now=last)
    assert r2["inserted"] == 0
    pd.testing.assert_frame_equal(before, db.query(con, "SELECT symbol, prob FROM predictions ORDER BY symbol"))
    r3 = FWD.record(con, demo_feat, bundles, now=last + pd.Timedelta(days=30))
    assert not r3["ok"] and "cu" in r3["reason"]
    con.close()


def test_forward_evaluate_uses_only_resolved_predictions(tmp_path, demo_feat):
    b = M.final_fit(demo_feat[demo_feat["trade_date"] < "2024-11-01"], "y1", 2016, kinds=("logit",))
    bundles = {"y1": b}
    con = db.connect(tmp_path / "f.duckdb")
    for d in np.sort(demo_feat["trade_date"].unique())[-25:]:
        FWD.record(con, demo_feat[demo_feat["trade_date"] <= d], bundles, now=pd.Timestamp(d).to_pydatetime().replace(hour=16))
    ev = FWD.evaluate(con, demo_feat)
    row = [r for r in ev["rows"] if r["model"] == "logit"][0]
    assert row["days"] == 24
    assert ev["n_pred"] > ev["n_done"]
    con.close()


def test_decide_start_ignores_implausible_coverage_and_keeps_test_years():
    y = pd.DataFrame({"year": list(range(2015, 2027)),
                      "coverage": [np.nan, np.nan] + [1.3] * 8 + [0.9, 1.0],
                      "coverage_rel": [np.nan, np.nan] + [1.3] * 8 + [0.9, 1.0]})
    start, note = COV.decide_start(y)
    assert start == 2017 and "khong dung do phu" in note
    y2 = pd.DataFrame({"year": list(range(2015, 2027)), "coverage": [1.0] * 12,
                       "coverage_rel": [0.5] * 10 + [1.0, 1.0]})
    start2, note2 = COV.decide_start(y2)
    assert start2 == 2026 - config.MIN_TRAIN_YEARS - 2 and "kiem dinh" in note2
