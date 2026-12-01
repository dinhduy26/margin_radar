import numpy as np
import pandas as pd
import pytest

from src import config
from src.finance import features as F


def panel_from(closes, symbol="AAA", start="2020-01-01", unit=1.0, drop_days=()):
    days = pd.bdate_range(start, periods=len(closes))
    df = pd.DataFrame({"symbol": symbol, "trade_date": days, "close": np.array(closes, float) * unit})
    df["open"] = df["high"] = df["close"] * 1.0
    df["high"] = df["close"] * 1.01
    df["low"] = df["close"] * 0.99
    df["volume"] = 1e6
    df["value"] = df["volume"] * df["close"]
    df["close_raw"] = df["close"]
    df["total_match"] = 1e6
    df["total_match_value"] = df["volume"] * df["close"] * (1000 if unit == 1.0 else 1.0)
    df["total_buy"], df["total_sell"] = 300.0, 100.0
    df["foreign_buy_val"], df["foreign_sell_val"] = 10.0, 5.0
    df["remain_room"], df["total_room"] = 400.0, 1000.0
    market = pd.DataFrame({"trade_date": days, "index_value": np.linspace(1000, 1100, len(days)), "index_change_pct": 0.1,
                           "total_match_value": 1e13, "advance": 200, "decline": 100, "no_change": 50, "ceiling": 1, "floor": 2,
                           "foreign_buy_val": 1e10, "foreign_sell_val": 5e9, "foreign_net_val": 5e9, "prop_buy_val": 0, "prop_sell_val": 0})
    if drop_days:
        df = df.drop(index=list(drop_days)).reset_index(drop=True)
    return df, market


def test_targets_exact():
    closes = [10.0] * 30
    closes[20] = 9.4
    closes[21:] = [9.4] * 9
    p, m = panel_from(closes)
    f = F.build(p, m)
    assert f.loc[19, "y1"] == 1.0 and f.loc[18, "y1"] == 0.0
    assert f.loc[19, "r_next"] == pytest.approx(-0.06)
    assert np.isnan(f.loc[29, "y1"])
    assert f.loc[15, "y5"] == 0.0


def test_imbalance_and_room_formulas():
    p, m = panel_from([10.0] * 30)
    f = F.build(p, m)
    assert f["imb"].iloc[-1] == pytest.approx((300 - 100) / 400)
    assert f["room_used"].iloc[-1] == pytest.approx(0.6)
    assert f["breadth"].iloc[-1] == pytest.approx((200 - 100) / 350)


def test_no_look_ahead_features_unchanged_when_future_changes():
    rng = np.random.default_rng(0)
    closes = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    p, m = panel_from(closes)
    f1 = F.build(p, m)
    p2, m2 = p.copy(), m.copy()
    cut = 200
    p2.loc[cut:, "close"] *= rng.uniform(0.5, 1.5, len(p2) - cut)
    p2.loc[cut:, ["total_buy", "total_sell", "total_match"]] *= 7
    m2.loc[cut:, ["index_value", "advance", "floor"]] *= 3
    f2 = F.build(p2, m2)
    feats = F.FEATURES
    pd.testing.assert_frame_equal(f1.loc[:cut - 1, feats], f2.loc[:cut - 1, feats])
    assert f1.loc[cut - 2, "y1"] == f2.loc[cut - 2, "y1"]


def test_suspension_gap_breaks_target_and_return():
    p, m = panel_from([10.0] * 40, drop_days=(25, 26, 27))
    f = F.build(p, m)
    i = f.index[f["trade_date"] == pd.bdate_range("2020-01-01", periods=40)[24]][0]
    assert np.isnan(f.loc[i, "y1"])
    assert f.loc[i + 1, "suspect"] and np.isnan(f.loc[i + 1, "ret1"])


def test_suspect_jump_excluded_from_labels():
    closes = [10.0] * 30
    closes[15:] = [5.0] * 15
    p, m = panel_from(closes)
    f = F.build(p, m)
    assert np.isnan(f.loc[14, "y1"])
    assert not f.loc[15, "eligible"]


def test_units_thousand_vs_vnd_same_features():
    rng = np.random.default_rng(1)
    closes = 25 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    pa, m = panel_from(closes, unit=1.0)
    pb, _ = panel_from(closes, unit=1000.0)
    fa, fb = F.build(pa, m), F.build(pb, m)
    for c in ("log_amihud", "log_adv", "frgn_flow5", "log_vol_ewma"):
        np.testing.assert_allclose(fa[c].to_numpy(), fb[c].to_numpy(), rtol=1e-9, equal_nan=True)
    assert fa["price_vnd"].iloc[-1] == pytest.approx(fb["price_vnd"].iloc[-1])


def test_eligibility_requires_history_and_liquidity():
    p, m = panel_from([10.0] * 150)
    f = F.build(p, m)
    assert not f.loc[config.MIN_HISTORY - 2, "eligible"]
    assert f.loc[config.MIN_HISTORY + 5, "eligible"]
    p2 = p.copy()
    p2["total_match"] = 100.0
    p2["volume"] = 100.0
    p2["total_match_value"] = 100.0 * p2["close"] * 1000
    assert not F.build(p2, m)["eligible"].any()


def test_demo_features_have_no_infinite_values(demo_feat):
    assert np.isfinite(demo_feat[F.FEATURES].to_numpy(dtype=float)[~np.isnan(demo_feat[F.FEATURES].to_numpy(dtype=float))]).all()
    assert demo_feat["eligible"].mean() > 0.5
    assert 0.005 < demo_feat["y1"].mean() < 0.08


def test_pre_hose_history_of_transferred_stock_excluded():
    closes = [10.0] * 200
    for i in range(20, 120, 10):
        closes[i] = closes[i - 1] * 1.09
        for j in range(i + 1, i + 10):
            closes[j] = closes[i]
    closes[120:] = [closes[119]] * 80
    p, m = panel_from(closes)
    f = F.build(p, m)
    last = max(i for i in range(20, 120, 10))
    assert f.loc[:last, "off_hose"].all() and not f.loc[last + 1:, "off_hose"].any()
    assert not f.loc[:last, "eligible"].any()


def test_isolated_jumps_do_not_remove_history():
    closes = [10.0] * 600
    for i in (100, 400):
        closes[i:] = [x * 0.91 for x in closes[i:]]
    p, m = panel_from(closes)
    f = F.build(p, m)
    assert not f["off_hose"].any()
    assert np.isnan(f.loc[99, "y1"]) and np.isnan(f.loc[399, "y1"])
    assert f.loc[300, "eligible"]


def test_small_overshoot_is_not_a_regime_change():
    closes = [10.0] * 300
    closes[150:] = [9.2] * 150
    closes[160:] = [9.2 * 0.92] * 140
    p, m = panel_from(closes)
    assert not F.build(p, m)["off_hose"].any()
