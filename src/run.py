from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import date, timedelta
from typing import List, Optional

import numpy as np
import pandas as pd

from . import config
from .analytics import backtest as BT
from .analytics import coverage as COV
from .analytics import forward as FWD
from .analytics import model as M
from .analytics import store
from .analytics import thermo as TH
from .data import db, ingest, quality
from .finance import features as F
from .timeutil import now_vn, session_closed

log = logging.getLogger("margin_radar")


def setup_logging() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("margin_radar")
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(config.LOG_DIR / "margin_radar.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(fh)


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


def last_closed_session(now=None) -> date:
    now = now or now_vn()
    d = now.date() if session_closed(now) else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def open_db(source: str, write: bool = True):
    path, _ = store.paths(source)
    if write:
        return db.connect(path)
    return db.connect_ro(path)


def cmd_update(a) -> int:
    if a.db != "real":
        say("Lenh update chi dung cho du lieu that (--db real).")
        return 2
    from .ssi_api.client import SSIClient, SSIError
    con = open_db("real")
    if db.is_demo(con):
        say("File %s dang danh dau la du lieu MO PHONG, khong cap nhat de tranh tron du lieu." % config.DB_PATH)
        return 2
    try:
        client = SSIClient()
        client.token()
    except SSIError as e:
        say("Khong ket noi duoc SSI: %s" % e)
        return 1
    end = last_closed_session()
    start = date.fromisoformat(a.start) if a.start else config.HISTORY_START
    syms = [s.strip().upper() for s in a.symbols.split(",")] if a.symbols else None
    say("Cap nhat du lieu den phien %s (bat dau %s)" % (end, start))
    try:
        res = ingest.run_update(client, con, end, start, syms, say)
    except SSIError as e:
        say("Loi SSI: %s" % e)
        return 1
    except KeyboardInterrupt:
        say("Da dung. Chay lai lenh nay de tiep tuc tu cho dung.")
        return 130
    finally:
        con.close()
    say("Xong: %d ma, %d loi %s, %d luot goi API, %d lan thu lai" % (
        res["symbols"], len(res["failed"]), res["failed"][:10], res["api_calls"], res["retries"]))
    return 0 if not res["failed"] else 3


def cmd_quality(a) -> int:
    con = open_db(a.db)
    try:
        t = quality.run_checks(con)
        db.save_result(con, "quality", t.to_dict("records"))
    finally:
        con.close()
    with pd.option_context("display.width", 220, "display.max_colwidth", 90):
        say(t.to_string(index=False))
    n_fail = int((t["trang_thai"] == "FAIL").sum())
    say("Kiem tra chat luong: %d PASS, %d WARN, %d FAIL" % ((t["trang_thai"] == "PASS").sum(),
                                                            (t["trang_thai"] == "WARN").sum(), n_fail))
    return 1 if n_fail else 0


def cmd_coverage(a) -> int:
    con = open_db(a.db)
    try:
        res = COV.analyze(con)
    finally:
        con.close()
    if not res["ok"]:
        say(res["reason"])
        return 1
    t = pd.DataFrame(res["table"])[["year", "days", "breadth_days", "our_traded", "mkt_total", "coverage", "coverage_rel",
                                    "floor_rate_ours", "floor_rate_mkt", "floor_credible"]]
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        say(t.to_string(index=False))
    say("Nam do duoc do phu: %s" % res["measured_years"])
    say("Nam bat dau huan luyen: %d. %s" % (res["start_year"], res["start_note"]))
    say("He so thien lech su kien m = %.3f. %s" % (res["multiplier"], res["multiplier_note"]))
    return 0


def _features(con) -> pd.DataFrame:
    say("Tinh bien du bao...")
    feat = F.from_db(con)
    say("  %d dong, %d ma, %d dong hop le" % (len(feat), feat["symbol"].nunique(), int(feat["eligible"].sum())))
    return feat


def cmd_train(a) -> int:
    con = open_db(a.db)
    try:
        cov = db.load_result(con, "coverage") or COV.analyze(con)
        if not cov.get("ok"):
            say("Chua do duoc do phu: %s" % cov.get("reason"))
            return 1
        start_year = a.start_year or cov["start_year"]
        feat = _features(con)
        if a.holdout_days:
            dates = np.sort(feat["trade_date"].unique())
            cut = dates[-a.holdout_days]
            train_feat = feat[feat["trade_date"] < cut]
            say("Giu lai %d phien cuoi (tu %s) lam kiem dinh tien toi mo phong" % (a.holdout_days, pd.Timestamp(cut).date()))
        else:
            train_feat = feat
        kinds = [k.strip() for k in a.models.split(",")]
        for target in [t.strip() for t in a.targets.split(",")]:
            say("Kiem dinh walk-forward cho %s (%s) tu nam %d..." % (target, M.TARGETS[target], start_year))
            wf = M.walk_forward(train_feat, target, start_year, kinds, say)
            preds = wf.pop("predictions")
            db.save_result(con, "wf_" + target, wf)
            db.replace_table(con, "wf_pred_" + target, preds)
            for r in wf["pooled"]:
                say("  Gop ngoai mau %-8s AUC=%.3f PR-AUC=%.3f Brier-skill=%.3f lift10=%.2f (ty le nen %.3f)"
                    % (r["model"], r["auc"], r["ap"], r.get("brier_skill", float("nan")), r["lift10"], r["base_rate"]))
            for k, v in wf["vs_baseline"].items():
                say("  %s hon mo hinh chuan %d/%d nam, AUC tang trung binh %+.3f" % (k, v["years_better"], v["years"], v["mean_auc_gain"]))
            say("Huan luyen mo hinh dung hang ngay cho %s..." % target)
            b = M.final_fit(train_feat, target, start_year, cov["multiplier"], kinds)
            p = store.save(b, a.db)
            db.save_result(con, "model_" + target, {
                "target": target, "start_year": start_year, "train_end": b["train_end"], "rows": b["rows"],
                "multiplier": b["multiplier"], "val_year": b["val_year"],
                "models": {k: {"k": v["k"], "base_rate": v["model"].base_rate, "shift": v["model"].shift,
                               "k_table": v["k_table"],
                               "coef": v["model"].coefficients().to_dict()} for k, v in b["models"].items()}})
            say("  Da luu %s" % p)
        for target in [t.strip() for t in a.targets.split(",")]:
            if "logit" in kinds:
                bt = BT.run(con, target, "logit")
                if bt.get("ok"):
                    say("  Gia tri kinh te (%s): sut giam lon nhat giu nguyen %.1f%%, ha don bay %.1f%%, ngau nhien %.1f%%"
                        % (target, 100 * bt["hold"]["max_drawdown"], 100 * bt["deleverage"]["max_drawdown"],
                           100 * bt["placebo"]["max_drawdown"]))
        db.set_meta(con, "last_train", now_vn().isoformat(timespec="seconds"))
    finally:
        con.close()
    return 0


def _bundles(source: str) -> dict:
    out = {}
    for t in M.TARGETS:
        b = store.load(source, t)
        if b is not None:
            out[t] = b
    return out


def cmd_predict(a) -> int:
    bundles = _bundles(a.db)
    if not bundles:
        say("Chua co mo hinh dung duoc (chua train, hoac tao bang phien ban scikit-learn khac). Chay `python -m src.run train%s`." % ("" if a.db == "real" else " --db " + a.db))
        return 1
    con = open_db(a.db)
    try:
        feat = _features(con)
        if a.replay_days:
            if not db.is_demo(con):
                say("--replay-days chi danh cho du lieu mo phong.")
                return 2
            dates = np.sort(feat["trade_date"].unique())[-a.replay_days:]
            for d in dates:
                ts = pd.Timestamp(d).to_pydatetime().replace(hour=16)
                r = FWD.record(con, feat[feat["trade_date"] <= d], bundles, now=ts)
            say("Da tai hien %d ngay du bao (mo phong)" % len(dates))
        else:
            r = FWD.record(con, feat, bundles)
            if r["ok"]:
                nxt = np.busday_offset(date.fromisoformat(r["asof"]), 1, roll="forward")
                say("Du bao cho phien %s (phien giao dich ke tiep; du lieu den het phien %s): ghi %d dong moi (%d ma)"
                    % (nxt, r["asof"], r["inserted"], r["symbols"]))
            else:
                say("Khong ghi du bao: %s" % r["reason"])
        snap = FWD.snapshot(con, feat, bundles)
        if snap.get("ok"):
            say("Da cap nhat anh chup cho dashboard (%d ma)" % snap["symbols"])
        th = TH.analyze(con)
        if th.get("ok"):
            last = db.query(con, "SELECT category, composite FROM thermo ORDER BY trade_date DESC LIMIT 1")
            say("Nhiet ke thi truong: %.2f" % last["composite"].iloc[0] if len(last) and last["composite"].notna().iloc[0] else "Nhiet ke: chua du du lieu")
        ev = FWD.evaluate(con, feat)
        for row in ev.get("rows", []):
            if row["model"] == config.PRIMARY_MODEL:
                say("  Tien toi %s: %d ngay, %d du bao co ket qua, %d su kien, AUC=%s, canh bao dung %d/%d"
                    % (row["target"], row["days"], row["n"], row["events"],
                       "%.3f" % row["auc"] if row["auc"] == row["auc"] else "chua tinh duoc", row["alert_hits"], row["alerts"]))
    finally:
        con.close()
    return 0


def cmd_daily(a) -> int:
    rc = cmd_update(a)
    if rc not in (0, 3):
        return rc
    cmd_quality(a)
    return cmd_predict(a)


def cmd_status(a) -> int:
    try:
        con = open_db(a.db, write=False)
    except db.DBUnavailable as e:
        say(str(e))
        return 1
    try:
        n = con.execute("SELECT count(*), count(DISTINCT symbol), min(trade_date), max(trade_date) FROM daily").fetchall()[0]
        say("Nguon: %s%s" % (a.db, " (MO PHONG)" if db.is_demo(con) else ""))
        say("  daily: %d dong, %d ma, %s -> %s" % n)
        say("  market: %d ngay" % con.execute("SELECT count(*) FROM market").fetchall()[0][0])
        say("  predictions: %d dong" % con.execute("SELECT count(*) FROM predictions").fetchall()[0][0])
        say("  cap nhat lan cuoi: %s; huan luyen lan cuoi: %s" % (db.get_meta(con, "last_update"), db.get_meta(con, "last_train")))
    finally:
        con.close()
    for t in M.TARGETS:
        b = store.load(a.db, t)
        say("  mo hinh %s: %s" % (t, ("phien ban %s, du lieu den %s" % (b["version"], b["train_end"])) if b else "chua co"))
    return 0


def cmd_demo(a) -> int:
    say("Tao du lieu MO PHONG tai %s ..." % config.DEMO_DB_PATH)
    info = __import__("src.data.demo", fromlist=["build"]).build(config.DEMO_DB_PATH, end=last_closed_session())
    say("  %s" % {k: v for k, v in info.items() if k != "dead"})
    ns = argparse.Namespace(db="demo", start_year=None, holdout_days=30, models=a.models, targets="y1,y5", replay_days=30)
    for f in (cmd_quality, cmd_coverage, cmd_train, cmd_predict):
        rc = f(ns)
        if rc not in (0,):
            say("Buoc %s tra ve %d" % (f.__name__, rc))
    from . import report
    report.export(ns.db, say)
    say("Xong. Mo dashboard: streamlit run app.py  (chon nguon 'Mô phỏng')")
    return 0


def cmd_sample(a) -> int:
    if a.db != "real":
        say("Lenh sample tao mau tu du lieu that.")
        return 2
    src = open_db("real", write=False)
    try:
        top = db.query(src, """SELECT symbol FROM summary WHERE trade_date >= (SELECT max(trade_date) - INTERVAL 365 DAY FROM summary)
                               GROUP BY symbol ORDER BY avg(total_match_value) DESC LIMIT ?""", [a.n])["symbol"].tolist()
        if config.SAMPLE_DB_PATH.exists():
            config.SAMPLE_DB_PATH.unlink()
        dst = db.connect(config.SAMPLE_DB_PATH)
        try:
            ph = ",".join(["?"] * len(top))
            for t in ("daily", "summary", "limits", "securities"):
                db.upsert(dst, t, db.query(src, "SELECT * FROM %s WHERE symbol IN (%s)" % (t, ph), top))
            db.upsert(dst, "market", db.query(src, "SELECT * FROM market"))
            db.upsert(dst, "predictions", db.query(src, "SELECT * FROM predictions WHERE symbol IN (%s)" % ph, top))
            for name in ("coverage", "quality", "wf_y1", "wf_y5", "model_y1", "model_y5", "forward", "last_update"):
                obj = db.load_result(src, name)
                if obj is not None:
                    db.save_result(dst, name, obj)
            for t in ("wf_pred_y1", "wf_pred_y5"):
                if db.has_table(src, t):
                    db.replace_table(dst, t, db.query(src, "SELECT * FROM %s WHERE symbol IN (%s)" % (t, ph), top))
            db.set_meta(dst, "is_demo", "0")
            db.set_meta(dst, "is_sample", "1")
            for k in ("last_update", "last_train"):
                db.set_meta(dst, k, db.get_meta(src, k, ""))
        finally:
            dst.close()
    finally:
        src.close()
    _, mreal = store.paths("real")
    _, msample = store.paths("sample")
    msample.mkdir(parents=True, exist_ok=True)
    for f in mreal.glob("*.joblib"):
        shutil.copy2(f, msample / f.name)
    say("Da tao %s voi %d ma: %s" % (config.SAMPLE_DB_PATH, len(top), ", ".join(top)))
    return 0


def cmd_report(a) -> int:
    from . import report
    report.export(a.db, say)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    setup_logging()
    ap = argparse.ArgumentParser(prog="python -m src.run", description="Margin Radar")
    ap.add_argument("command", choices=["update", "quality", "coverage", "train", "predict", "daily", "status",
                                        "demo", "sample", "report"])
    ap.add_argument("--db", default="real", choices=["real", "sample", "demo"])
    ap.add_argument("--symbols", help="chi cap nhat cac ma nay (cach nhau dau phay)")
    ap.add_argument("--start", help="ngay bat dau tai du lieu YYYY-MM-DD (mac dinh %s)" % config.HISTORY_START)
    ap.add_argument("--start-year", type=int, help="ep nam bat dau huan luyen (mac dinh: tu do do phu)")
    ap.add_argument("--targets", default="y1,y5")
    ap.add_argument("--models", default="baseline,logit,hgb")
    ap.add_argument("--holdout-days", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--replay-days", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--n", type=int, default=30, help="so ma trong bo mau (lenh sample)")
    a = ap.parse_args(argv)
    fn = {"update": cmd_update, "quality": cmd_quality, "coverage": cmd_coverage, "train": cmd_train,
          "predict": cmd_predict, "daily": cmd_daily, "status": cmd_status, "demo": cmd_demo,
          "sample": cmd_sample, "report": cmd_report}[a.command]
    try:
        return fn(a)
    except db.DBUnavailable as e:
        say(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
