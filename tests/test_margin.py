import numpy as np
import pandas as pd
import pytest

from src.finance import margin as MG


def test_margin_ratio_definition():
    assert MG.margin_ratio(100, 0, 50) == pytest.approx(0.5)
    assert MG.margin_ratio(100, 20, 50) == pytest.approx(70 / 120)


@pytest.mark.parametrize("mv,cash,loan,m", [(100, 0, 50, 0.35), (100, 10, 60, 0.30), (250, 5, 80, 0.25)])
def test_allowable_drop_hits_threshold_exactly(mv, cash, loan, m):
    d = MG.allowable_drop(mv, cash, loan, m)
    assert MG.margin_ratio(mv * (1 - d), cash, loan) == pytest.approx(m)


def test_no_loan_never_called_and_already_below():
    assert MG.allowable_drop(100, 0, 0, 0.35) == 1.0
    assert MG.allowable_drop(100, 0, 90, 0.35) == 0.0


@pytest.mark.parametrize("ref,floor", [(10000, 9300), (9990, 9300), (25000, 23250), (52300, 48650), (100000, 93000), (10750, 10000)])
def test_floor_price_rounds_up_to_tick(ref, floor):
    assert float(MG.floor_price(ref)) == floor


def test_tick_sizes():
    assert list(MG.tick_size([9990, 10000, 49950, 50000])) == [10, 50, 50, 100]


def test_simulation_respects_band_and_correlation():
    z = pd.DataFrame({"A": np.r_[np.full(50, 3.0), np.full(50, -3.0)], "B": np.r_[np.full(50, 3.0), np.full(50, -3.0)]})
    r = MG.simulate(z, np.array([0.05, 0.05]), horizon=1, paths=2000)
    assert r.max() <= 0.07 + 1e-12 and r.min() >= -0.07 - 1e-12
    assert np.corrcoef(r[:, 0], r[:, 1])[0, 1] > 0.99


def _feat(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s, vol in (("AAA", 0.02), ("BBB", 0.035)):
        r = rng.normal(0, vol, n)
        px = 20000 * np.exp(np.cumsum(r))
        d = pd.DataFrame({"symbol": s, "trade_date": pd.bdate_range("2023-01-02", periods=n), "ret1": r,
                          "vol_ewma": vol, "price_vnd": px, "adv20": 5e10, "value_vnd": 5e10,
                          "near_floor_today": 0.0})
        d.loc[d.index[::40], ["near_floor_today", "value_vnd"]] = [1.0, 1e10]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_risk_report_consistency():
    f = _feat()
    pos = [MG.Position("AAA", 10000), MG.Position("BBB", 5000)]
    rep = MG.risk_report(pos, cash=0, loan=0.5 * (10000 * f[f.symbol == "AAA"].price_vnd.iloc[-1] + 5000 * f[f.symbol == "BBB"].price_vnd.iloc[-1]),
                         feat=f, paths=5000)
    assert rep["ratio"] == pytest.approx(0.5)
    assert 0 <= rep["p_force_1"] <= rep["p_call_1"] <= rep["p_call_5"] <= 1
    assert rep["var95_5"] > rep["var95_1"] > 0
    t = pd.DataFrame(rep["positions"])
    assert (t["days_stress"] > t["days_normal"]).all()
    assert t.loc[0, "days_stress"] == pytest.approx(5 * t.loc[0, "days_normal"])
    assert t.loc[0, "stress_ratio"] == pytest.approx(0.2)


def test_risk_report_unknown_symbol():
    with pytest.raises(ValueError):
        MG.risk_report([MG.Position("ZZZ", 1)], 0, 0, _feat())
