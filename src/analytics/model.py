from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .. import config
from ..finance.features import BASELINE, FEATURES

log = logging.getLogger("margin_radar.model")
TARGETS = {"y1": "Giảm ≥ 5% phiên kế tiếp", "y5": "Giảm lũy kế ≥ 10% trong 5 phiên"}
MODEL_NAMES = {"baseline": "Chuẩn (chỉ biến động)", "logit": "Logistic đầy đủ", "hgb": "Gradient boosting"}


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


@dataclass
class Prep:
    cols: List[str]
    med: Dict[str, float] = field(default_factory=dict)
    lo: Dict[str, float] = field(default_factory=dict)
    hi: Dict[str, float] = field(default_factory=dict)
    mu: Dict[str, float] = field(default_factory=dict)
    sd: Dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "Prep":
        for c in self.cols:
            x = pd.to_numeric(df[c], errors="coerce")
            med = x.median()
            self.med[c] = float(med) if pd.notna(med) else 0.0
            qs = [0.0, 1.0] if x.dropna().nunique() <= 2 else [0.01, 0.99]
            self.lo[c], self.hi[c] = (float(v) if pd.notna(v) else 0.0 for v in x.quantile(qs))
            xc = x.fillna(self.med[c]).clip(self.lo[c], self.hi[c])
            self.mu[c] = float(xc.mean())
            s = float(xc.std())
            self.sd[c] = s if s > 1e-12 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(self.cols)))
        for j, c in enumerate(self.cols):
            x = pd.to_numeric(df[c], errors="coerce").fillna(self.med[c]).clip(self.lo[c], self.hi[c])
            out[:, j] = (x.to_numpy(dtype=float) - self.mu[c]) / self.sd[c]
        return out


class Model:

    def __init__(self, kind: str):
        self.kind = kind
        self.cols = BASELINE if kind == "baseline" else FEATURES
        self.prep: Optional[Prep] = None
        self.est = None
        self.base_rate = float("nan")
        self.shift = 0.0

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "Model":
        self.base_rate = float(np.mean(y))
        if self.kind == "hgb":
            self.est = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=31,
                                                      min_samples_leaf=500, l2_regularization=1.0,
                                                      random_state=config.RANDOM_STATE)
            self.est.fit(df[self.cols].to_numpy(dtype=float), y)
        else:
            self.prep = Prep(list(self.cols)).fit(df)
            self.est = LogisticRegression(C=1.0, max_iter=2000)
            self.est.fit(self.prep.transform(df), y)
        return self

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "hgb":
            return self.est.predict_proba(df[self.cols].to_numpy(dtype=float))[:, 1]
        return self.est.predict_proba(self.prep.transform(df))[:, 1]

    def adjusted(self, df: pd.DataFrame) -> np.ndarray:
        return expit(logit(self.raw(df)) + self.shift)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.kind == "hgb":
            raise ValueError("Chi giai thich duoc mo hinh tuyen tinh")
        x = self.prep.transform(df)
        return pd.DataFrame(x * self.est.coef_[0][None, :], columns=self.cols, index=df.index)

    def coefficients(self) -> pd.Series:
        if self.kind == "hgb":
            return pd.Series(dtype=float)
        return pd.Series(self.est.coef_[0], index=self.cols)


def labeled(feat: pd.DataFrame, target: str, start_year: int) -> pd.DataFrame:
    d = feat[feat["eligible"] & feat[target].notna() & (feat["trade_date"].dt.year >= start_year)]
    return d.sort_values(["trade_date", "symbol"])


def _sample(df: pd.DataFrame, cap: int = config.TRAIN_MAX_ROWS) -> pd.DataFrame:
    return df.sample(cap, random_state=config.RANDOM_STATE) if len(df) > cap else df


def _fit(kind: str, df: pd.DataFrame, target: str) -> "Model":
    s = _sample(df)
    return Model(kind).fit(s, s[target].to_numpy())


def _train_until(d: pd.DataFrame, cutoff: pd.Timestamp, embargo: int = config.EMBARGO_DAYS) -> pd.DataFrame:
    tr = d[d["trade_date"] < cutoff]
    if tr.empty:
        return tr
    dates = np.sort(tr["trade_date"].unique())
    if len(dates) > embargo:
        tr = tr[tr["trade_date"] < dates[-embargo]]
    return tr


def metrics(y: np.ndarray, p: np.ndarray, dates: Optional[pd.Series] = None) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "events": int(y.sum()), "base_rate": float(y.mean()) if len(y) else float("nan")}
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        out.update(auc=float("nan"), ap=float("nan"), brier=float("nan"), lift10=float("nan"))
        return out
    out["auc"] = float(roc_auc_score(y, p))
    out["ap"] = float(average_precision_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    ref = float(np.mean((y.mean() - y) ** 2))
    out["brier_skill"] = float(1 - out["brier"] / ref) if ref > 0 else float("nan")
    if dates is not None:
        df = pd.DataFrame({"d": np.asarray(dates), "y": y, "p": p})
        df["rk"] = df.groupby("d")["p"].rank(pct=True, method="first")
        top = df[df["rk"] > 0.9]
        out["lift10"] = float(top["y"].mean() / y.mean()) if len(top) else float("nan")
    else:
        thr = np.quantile(p, 0.9)
        out["lift10"] = float(y[p >= thr].mean() / y.mean())
    return out


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size")).reset_index()


def choose_k(y: np.ndarray, p: np.ndarray, base: float) -> tuple:
    rows = []
    for k in config.ALERT_MULTIPLES:
        a = p >= k * base
        tp = float((a & (y == 1)).sum())
        prec = tp / a.sum() if a.sum() else 0.0
        rec = tp / (y == 1).sum() if (y == 1).sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        rows.append({"k": k, "alert_share": float(a.mean()), "precision": prec, "recall": rec, "f1": f1})
    t = pd.DataFrame(rows)
    best = float(t.loc[t["f1"].idxmax(), "k"]) if t["f1"].max() > 0 else max(config.ALERT_MULTIPLES)
    return best, t


def alert_stats(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    a = p >= thr
    tp = float((a & (y == 1)).sum())
    return {"alert_share": float(a.mean()), "precision": tp / a.sum() if a.sum() else float("nan"),
            "recall": tp / (y == 1).sum() if (y == 1).sum() else float("nan")}


def walk_forward(feat: pd.DataFrame, target: str, start_year: int, kinds=("baseline", "logit", "hgb"),
                 say: Callable[[str], None] = print) -> dict:
    d = labeled(feat, target, start_year)
    if d.empty:
        raise ValueError("Khong co du lieu co nhan cho %s tu nam %d" % (target, start_year))
    years = sorted(d["trade_date"].dt.year.unique())
    first_test = start_year + config.MIN_TRAIN_YEARS
    test_years = [y for y in years if y >= first_test]
    if not test_years:
        raise ValueError("Can it nhat %d nam du lieu truoc nam kiem tra dau tien (bat dau %d, co %s)"
                         % (config.MIN_TRAIN_YEARS, start_year, years))
    preds, per_year, thresholds = [], [], []
    for Y in test_years:
        cut = pd.Timestamp(Y, 1, 1)
        tr = _train_until(d, cut)
        te = d[d["trade_date"].dt.year == Y]
        tr_in = _train_until(d, pd.Timestamp(Y - 1, 1, 1))
        va = d[(d["trade_date"].dt.year == Y - 1)]
        out = te[["trade_date", "symbol", target]].rename(columns={target: "y"}).copy()
        for kind in kinds:
            k = max(config.ALERT_MULTIPLES)
            if len(tr_in) and len(va) and tr_in[target].nunique() == 2:
                m_in = _fit(kind, tr_in, target)
                k, _ = choose_k(va[target].to_numpy(), m_in.raw(va), m_in.base_rate)
            m = _fit(kind, tr, target)
            p = m.raw(te)
            out["p_" + kind] = p
            out["thr_" + kind] = k * m.base_rate
            met = metrics(te[target].to_numpy(), p, te["trade_date"])
            met.update(alert_stats(te[target].to_numpy(), p, k * m.base_rate))
            per_year.append(dict(year=int(Y), model=kind, k=k, train_rows=len(tr), train_base=m.base_rate, **met))
            thresholds.append({"year": int(Y), "model": kind, "k": k})
        preds.append(out)
        say("  %s nam %d: %s" % (target, Y, ", ".join("%s AUC=%.3f" % (r["model"], r["auc"])
                                                    for r in per_year if r["year"] == Y)))
    P = pd.concat(preds, ignore_index=True)
    pooled = []
    for kind in kinds:
        met = metrics(P["y"].to_numpy(), P["p_" + kind].to_numpy(), P["trade_date"])
        met.update(alert_stats(P["y"].to_numpy(), P["p_" + kind].to_numpy(), P["thr_" + kind].to_numpy()))
        pooled.append(dict(model=kind, **met))
    yr = pd.DataFrame(per_year)
    wins = {}
    for kind in kinds:
        if kind == "baseline" or "baseline" not in kinds:
            continue
        a = yr[yr["model"] == kind].set_index("year")["auc"]
        b = yr[yr["model"] == "baseline"].set_index("year")["auc"]
        wins[kind] = {"years_better": int((a > b).sum()), "years": int(a.notna().sum()),
                      "mean_auc_gain": float((a - b).mean())}
    calib = {kind: calibration(P["y"].to_numpy(), P["p_" + kind].to_numpy()).to_dict("records") for kind in kinds}
    return {"target": target, "start_year": start_year, "test_years": test_years, "per_year": yr.to_dict("records"),
            "pooled": pooled, "vs_baseline": wins, "calibration": calib, "predictions": P}


def final_fit(feat: pd.DataFrame, target: str, start_year: int, multiplier: float = 1.0,
              kinds=("baseline", "logit", "hgb")) -> dict:
    d = labeled(feat, target, start_year)
    last_year = int(d["trade_date"].dt.year.max())
    yrs = d.groupby(d["trade_date"].dt.year).size()
    full = [int(y) for y, n in yrs.items() if n >= 0.5 * yrs.median()]
    val_year = max([y for y in full if y < last_year] or [last_year])
    out = {"target": target, "start_year": start_year, "multiplier": multiplier, "val_year": val_year,
           "train_end": str(d["trade_date"].max().date()), "rows": len(d), "models": {}}
    for kind in kinds:
        tr_in = _train_until(d, pd.Timestamp(val_year, 1, 1))
        va = d[d["trade_date"].dt.year == val_year]
        k = max(config.ALERT_MULTIPLES)
        ktab = None
        if len(tr_in) and len(va) and tr_in[target].nunique() == 2:
            m_in = _fit(kind, tr_in, target)
            k, ktab = choose_k(va[target].to_numpy(), m_in.raw(va), m_in.base_rate)
        m = _fit(kind, d, target)
        tau = min(m.base_rate * multiplier, 0.5)
        m.shift = float(logit(tau) - logit(m.base_rate)) if multiplier > 1 else 0.0
        out["models"][kind] = {"model": m, "k": k, "k_table": ktab.to_dict("records") if ktab is not None else None}
    return out


def levels(p_raw: np.ndarray, base: float, k: float) -> np.ndarray:
    watch = config.WATCH_MULTIPLE if k > config.WATCH_MULTIPLE else k / 1.5
    return np.where(p_raw >= k * base, "Cảnh báo", np.where(p_raw >= watch * base, "Theo dõi", "Bình thường"))
