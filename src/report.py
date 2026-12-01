from __future__ import annotations

from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .analytics import model as M
from .analytics import store
from .data import db

COLORS = {"baseline": "#9aa5b1", "logit": "#2a78d6", "hgb": "#e07b39"}


def export(source: str, say: Callable[[str], None] = print) -> None:
    path, _ = store.paths(source)
    out = config.OUT_DIR / source
    out.mkdir(parents=True, exist_ok=True)
    con = db.connect_ro(path)
    try:
        q = db.load_result(con, "quality")
        if q:
            pd.DataFrame(q).to_csv(out / "chat_luong_du_lieu.csv", index=False, encoding="utf-8-sig")
        cov = db.load_result(con, "coverage")
        if cov and cov.get("ok"):
            t = pd.DataFrame(cov["table"])
            t.to_csv(out / "do_phu_theo_nam.csv", index=False, encoding="utf-8-sig")
            fig, ax = plt.subplots(figsize=(8, 3.6))
            ax.plot(t["year"], t["coverage_rel"], marker="o", color="#2a78d6", lw=2)
            ax.axhline(config.COVERAGE_MIN, color="#c0392b", ls="--", lw=1)
            ax.axvline(cov["start_year"] - 0.5, color="#555", ls=":", lw=1)
            ax.set_title("Độ phủ tương đối theo năm (nét đứt: ngưỡng %.0f%%)" % (100 * config.COVERAGE_MIN))
            ax.set_ylabel("Độ phủ / độ phủ năm gần nhất")
            ax.grid(alpha=.3)
            fig.tight_layout()
            fig.savefig(out / "hinh_do_phu.png", dpi=150)
            plt.close(fig)
        for target in M.TARGETS:
            wf = db.load_result(con, "wf_" + target)
            if not wf:
                continue
            yr = pd.DataFrame(wf["per_year"])
            yr.to_csv(out / ("kiem_dinh_%s_theo_nam.csv" % target), index=False, encoding="utf-8-sig")
            pd.DataFrame(wf["pooled"]).to_csv(out / ("kiem_dinh_%s_gop.csv" % target), index=False, encoding="utf-8-sig")
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
            for kind, g in yr.groupby("model"):
                axes[0].plot(g["year"], g["auc"], marker="o", lw=2, color=COLORS.get(kind), label=M.MODEL_NAMES.get(kind, kind))
            axes[0].axhline(0.5, color="#999", lw=1, ls=":")
            axes[0].set_title("AUC ngoài mẫu theo năm - %s" % M.TARGETS[target])
            axes[0].legend(fontsize=8)
            axes[0].grid(alpha=.3)
            for kind, rows in wf["calibration"].items():
                c = pd.DataFrame(rows)
                axes[1].plot(c["p_mean"], c["y_rate"], marker="o", lw=2, color=COLORS.get(kind), label=M.MODEL_NAMES.get(kind, kind))
            mx = max(pd.DataFrame(r)["p_mean"].max() for r in wf["calibration"].values())
            axes[1].plot([0, mx], [0, mx], color="#999", ls=":", lw=1)
            axes[1].set_title("Hiệu chỉnh xác suất (10 nhóm)")
            axes[1].set_xlabel("Xác suất dự báo trung bình")
            axes[1].set_ylabel("Tần suất thực tế")
            axes[1].grid(alpha=.3)
            fig.tight_layout()
            fig.savefig(out / ("hinh_kiem_dinh_%s.png" % target), dpi=150)
            plt.close(fig)
            mi = db.load_result(con, "model_" + target)
            if mi and mi["models"].get("logit", {}).get("coef"):
                pd.Series(mi["models"]["logit"]["coef"]).sort_values().to_csv(
                    out / ("he_so_logit_%s.csv" % target), header=["he_so"], encoding="utf-8-sig")
        th = db.load_result(con, "thermo")
        if th and th.get("ok"):
            pd.DataFrame(th["validation"]).to_csv(out / "nhiet_ke_kiem_chung.csv", index=False, encoding="utf-8-sig")
        for target in M.TARGETS:
            bt = db.load_result(con, "backtest_%s_logit" % target)
            if bt and bt.get("ok"):
                rows = [dict(chien_luoc=k, **bt[k]) for k in ("hold", "deleverage", "placebo")]
                pd.DataFrame(rows).to_csv(out / ("gia_tri_kinh_te_%s.csv" % target), index=False, encoding="utf-8-sig")
        if db.has_table(con, "backtest_equity_y1"):
            eq = db.query(con, "SELECT * FROM backtest_equity_y1 ORDER BY trade_date")
            if len(eq):
                fig, ax = plt.subplots(figsize=(9, 3.8))
                for col, lab, colr in (("giu_nguyen", "Giữ nguyên đòn bẩy 2 lần", "#9aa5b1"),
                                       ("ngau_nhien", "Loại ngẫu nhiên cùng số mã", "#e07b39"),
                                       ("ha_don_bay", "Hạ đòn bẩy ở mã Cảnh báo", "#2a78d6")):
                    ax.plot(pd.to_datetime(eq["trade_date"]), eq[col], lw=2, label=lab, color=colr)
                ax.set_title("Giá trị danh mục vay ký quỹ (ngoài mẫu)")
                ax.legend(fontsize=8)
                ax.grid(alpha=.3)
                fig.tight_layout()
                fig.savefig(out / "hinh_gia_tri_kinh_te.png", dpi=150)
                plt.close(fig)
        fw = db.load_result(con, "forward")
        if fw and fw.get("rows"):
            pd.DataFrame(fw["rows"]).to_csv(out / "kiem_dinh_tien_toi.csv", index=False, encoding="utf-8-sig")
    finally:
        con.close()
    say("Da xuat ket qua vao %s" % out)
