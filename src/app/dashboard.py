from __future__ import annotations

import html as _html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import config
from ..analytics import conclusion as CC
from ..analytics import model as M
from ..analytics import store
from ..analytics.thermo import CATS, SIGNALS, category
from ..data import db
from ..data.transform import PRICE_ADJUSTING
from ..finance import margin as MG
from ..finance import stress as STR
from ..finance.features import LABELS
from . import ui

SOURCES = {"Dữ liệu SSI": "real", "Mẫu nộp bài (SSI)": "sample", "Mô phỏng": "demo"}
NAV = [("Mở đầu", ["Giới thiệu"]),
       ("Thị trường", ["Nhịp rủi ro thị trường", "Nhiệt kế thị trường"]),
       ("Cảnh báo", ["Bảng xếp hạng rủi ro", "Chi tiết mã", "Lịch sự kiện quyền"]),
       ("Danh mục", ["Danh mục margin", "Kiểm tra sức chịu đựng"]),
       ("Độ tin cậy", ["Kiểm chứng mô hình", "Chất lượng dữ liệu"]),
       ("Tổng hợp", ["Kết luận"]),
       ("Tham khảo", ["Phương pháp và giới hạn"])]
PAGES = [p for _, ps in NAV for p in ps]
CAT_COLOR = {"Tiêu cực": ui.RED, "Thận trọng": ui.AMBER, "Trung tính": ui.BLUE, "Tích cực": ui.GREEN}
DEFAULT_PORT = "FPT 5000\nHPG 10000\nMWG 3000"


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _query(path: str, mtime: float, sql: str, params: tuple = ()) -> pd.DataFrame:
    con = db.connect_ro(path)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def _result(path: str, mtime: float, name: str):
    con = db.connect_ro(path)
    try:
        return db.load_result(con, name)
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def _info(path: str, mtime: float) -> dict:
    con = db.connect_ro(path)
    try:
        names = ("scores_latest", "contrib_latest", "prob_hist", "feat_recent", "predictions", "market", "fetch_log",
                 "thermo", "corp_actions", "index_daily", "daily")
        return {"has": {t: db.has_table(con, t) for t in names}, "is_demo": db.is_demo(con),
                "last_update": db.get_meta(con, "last_update"), "last_train": db.get_meta(con, "last_train")}
    finally:
        con.close()


class Data:
    def __init__(self, source: str):
        self.source = source
        self.path, _ = store.paths(source)

    def q(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return _query(str(self.path), _mtime(self.path), sql, params)

    def r(self, name: str):
        return _result(str(self.path), _mtime(self.path), name)

    def info(self) -> dict:
        return _info(str(self.path), _mtime(self.path))

    def has(self, table: str) -> bool:
        return bool(self.info()["has"].get(table))


def next_session(d) -> str:
    return str(np.busday_offset(pd.Timestamp(d).date(), 1, roll="forward"))


def keep(name: str, default):
    return st.session_state.setdefault("k_" + name, default)


def put(name: str, value) -> None:
    st.session_state["k_" + name] = value


def parse_portfolio(text: str):
    pos, bad = [], []
    for line in str(text or "").replace(",", "\n").replace(";", "\n").splitlines():
        parts = line.replace(":", " ").split()
        if not parts:
            continue
        if len(parts) != 2:
            bad.append(line.strip())
            continue
        try:
            q = float(parts[1].replace(".", ""))
        except ValueError:
            bad.append(line.strip())
            continue
        if q > 0:
            pos.append(MG.Position(parts[0].upper(), q))
    return pos, bad


class Ctx:
    pass


def status(D: Data, info: dict) -> dict:
    snap = D.r("snapshot") or {}
    upd = D.r("last_update") or {}
    asof = snap.get("asof")
    lag = int(np.busday_count(pd.Timestamp(asof).date(), pd.Timestamp.now().date())) if asof else None
    if D.source == "demo":
        s, color = "Mô phỏng (không kết nối)", ui.MUTE
    elif D.source == "sample":
        s, color = "Mẫu tĩnh (không kết nối)", ui.MUTE
    elif upd.get("failed"):
        s, color = "Lỗi một phần (%d mã)" % len(upd["failed"]), ui.AMBER
    elif lag is not None and lag > 2:
        s, color = "Dữ liệu cũ (%d ngày)" % lag, ui.AMBER
    else:
        s, color = "Đã đồng bộ", ui.GREEN
    return {"text": s, "color": color, "asof": asof, "lag": lag, "snap": snap, "update": upd}


def strip(C) -> None:
    st_ = C.status
    items = [("Nguồn", C.source_label), ("Dữ liệu đến phiên", ui.dmy(st_["asof"]) if st_["asof"] else "-"),
             ("Dự báo cho phiên", ui.dmy(next_session(st_["asof"])) if st_["asof"] else "-"),
             ("Mục tiêu", "≥5%/1 phiên" if C.target == "y1" else "≥10%/5 phiên"),
             ("Mô hình", M.MODEL_NAMES[C.model])]
    html = '<div class="strip"><span class="brand">MARGIN RADAR</span>%s<span class="it">Kết nối%s</span></div>' % (
        "".join('<span class="it">%s<b>%s</b></span>' % (k, v) for k, v in items),
        '<b>' + ui.tag(st_["text"], "#ffffff") + '</b>')
    st.markdown(html, unsafe_allow_html=True)
    if C.is_demo:
        st.warning("Đang xem DỮ LIỆU MÔ PHỎNG do chương trình tự sinh để chạy thử. Tên mã là mã thật nhưng giá và khối lượng "
                   "không phải số liệu thị trường, không được dùng cho báo cáo.", icon="⚠️")
    elif st_["lag"] is not None and st_["lag"] > 2 and C.source == "real":
        st.warning("Dữ liệu chưa được cập nhật %d ngày làm việc. Chạy `python -m src.run daily` để cập nhật." % st_["lag"])
    ui.disclaimer(config.DISCLAIMER)


def _base(C, target=None, model=None) -> float:
    b = C.status["snap"].get("bundles", {}).get(target or C.target, {}).get("models", {}).get(model or C.model, {})
    return float(b.get("base_rate") or np.nan) if b else np.nan


def _k(C) -> float:
    b = C.status["snap"].get("bundles", {}).get(C.target, {}).get("models", {}).get(C.model, {})
    return float(b.get("k") or np.nan)


def _watch_mult(k: float) -> float:
    return config.WATCH_MULTIPLE if k > config.WATCH_MULTIPLE else k / 1.5


def _scores(C) -> pd.DataFrame:
    sc = C.D.q("SELECT * FROM scores_latest")
    t, m = C.target, C.model
    sc["prob"] = sc.get("%s_p_%s" % (t, m))
    sc["level"] = sc.get("%s_level_%s" % (t, m))
    other = "y5" if t == "y1" else "y1"
    sc["prob_other"] = sc.get("%s_p_%s" % (other, m))
    return sc


def _filtered(C, sc: pd.DataFrame) -> pd.DataFrame:
    lv = [x for x in ("Cảnh báo", "Theo dõi", "Bình thường") if keep("rk_lv_" + x, True)]
    d = sc[(sc["adv20"] >= keep("rk_adv", 1.0) * 1e9) & sc["level"].isin(lv)]
    if keep("rk_sector", []):
        d = d[d["sector"].isin(keep("rk_sector", []))]
    if keep("rk_search", ""):
        d = d[d["symbol"].str.contains(keep("rk_search", "").upper())]
    return d.sort_values("prob", ascending=False)


def _upcoming(C, symbols=None, adjusting_only=True) -> pd.DataFrame:
    if not C.D.has("corp_actions"):
        return pd.DataFrame()
    asof = pd.Timestamp(C.status["asof"] or pd.Timestamp.now().date())
    ca = C.D.q("SELECT * FROM corp_actions")
    if ca.empty:
        return ca
    ca["exright_date"] = pd.to_datetime(ca["exright_date"])
    ca = ca[ca["exright_date"] > asof]
    if adjusting_only:
        ca = ca[ca["event_type"].isin(PRICE_ADJUSTING)]
    if symbols is not None:
        ca = ca[ca["symbol"].isin(list(symbols))]
    return ca.sort_values("exright_date")


def _event_text(r) -> str:
    ratio = "" if pd.isna(r.get("ratio")) else ", hệ số điều chỉnh giá %s" % ui.num(r["ratio"], 4)
    return "%s ngày %s (%s%s)" % (r["symbol"], ui.dmy(r["exright_date"]), r["event_type"].lower(), ratio)


def _thermo_last(C):
    if not C.D.has("thermo"):
        return None
    t = C.D.q("SELECT * FROM thermo ORDER BY trade_date DESC LIMIT 1")
    return t.iloc[0] if len(t) else None


def page_intro(C) -> None:
    st.title("Margin Radar - Cảnh báo sớm rủi ro giảm mạnh và gọi ký quỹ")
    st.markdown('<div class="note">Sản phẩm phân tích dữ liệu SSI FastConnect cho cổ phiếu sàn HOSE. Mỗi tối sau phiên, hệ thống '
                'ước lượng xác suất từng mã giảm mạnh ở phiên kế tiếp, đo nhiệt độ thị trường và mức độ an toàn của danh mục '
                'vay ký quỹ.</div>', unsafe_allow_html=True)
    ui.guide(["Ba thẻ đầu trả lời: vấn đề gì, cho ai, sản phẩm làm gì.", "Các chỉ số tóm tắt trạng thái mới nhất."],
             ["Bấm 'Mở trang' ở từng câu hỏi, hoặc chọn trang ở thanh bên trái."],
             ["Nhận định tổng hợp theo đúng các lựa chọn của bạn nằm ở trang Kết luận."])
    c1, c2, c3 = st.columns(3)
    c1.markdown(ui.card("Vấn đề", "Giảm sàn và bán giải chấp dây chuyền", [
        "Nhà đầu tư vay ký quỹ có thể bị gọi bổ sung tài sản và bán giải chấp chỉ sau vài phiên giảm mạnh.",
        "Khi cổ phiếu giảm sàn, bên mua cạn kiệt nên lệnh bán khó khớp, thiệt hại lớn hơn dự tính."], ui.RED, 205), unsafe_allow_html=True)
    c2.markdown(ui.card("Người dùng", "Nhà đầu tư margin và quản trị rủi ro", [
        "Nhà đầu tư cá nhân đang vay ký quỹ muốn biết danh mục còn cách ngưỡng gọi ký quỹ bao xa.",
        "Chuyên viên quản trị rủi ro cho vay ký quỹ muốn xếp hạng mã cần theo dõi trước phiên."], ui.BLUE, 205), unsafe_allow_html=True)
    c3.markdown(ui.card("Giải pháp", "Xác suất giảm mạnh có kiểm chứng", [
        "Ước lượng xác suất giảm ≥ 5% phiên kế tiếp và giảm ≥ 10% trong 5 phiên cho từng mã.",
        "Mô phỏng tỷ lệ ký quỹ, kiểm tra theo các đợt khủng hoảng thật và lịch sự kiện quyền của danh mục."], ui.GREEN, 205),
                unsafe_allow_html=True)
    sc = _scores(C)
    base = _base(C)
    asof = C.status["asof"]
    th = _thermo_last(C)
    k = st.columns(5)
    k[0].markdown(ui.kpi("Số mã được chấm điểm", ui.num(len(sc), 0)), unsafe_allow_html=True)
    n_al = int((sc["level"] == "Cảnh báo").sum()) if "level" in sc else 0
    n_w = int((sc["level"] == "Theo dõi").sum()) if "level" in sc else 0
    k[1].markdown(ui.kpi("Mã mức Cảnh báo / Theo dõi", "%d / %d" % (n_al, n_w)), unsafe_allow_html=True)
    if len(sc) and base == base:
        ratio = sc["prob"].mean() / base
        k[2].markdown(ui.kpi("Xác suất trung bình", ui.pct(sc["prob"].mean(), 2), "bằng %s lần mức bình thường" % ui.num(ratio, 2),
                             ui.ratio_color(ratio)), unsafe_allow_html=True)
    else:
        k[2].markdown(ui.kpi("Xác suất trung bình", "-"), unsafe_allow_html=True)
    if th is not None and th.get("category"):
        k[3].markdown(ui.kpi("Nhiệt kế thị trường", th["category"], "điểm %s / 1" % ui.num(th["composite"], 2),
                             CAT_COLOR.get(th["category"], ui.MUTE)), unsafe_allow_html=True)
    else:
        k[3].markdown(ui.kpi("Nhiệt kế thị trường", "-"), unsafe_allow_html=True)
    k[4].markdown(ui.kpi("Dự báo cho phiên", ui.dmy(next_session(asof)) if asof else "-",
                         "dữ liệu đến %s" % ui.dmy(asof) if asof else ""), unsafe_allow_html=True)
    st.write("")
    with ui.panel("Sản phẩm trả lời sáu câu hỏi"):
        qs = [("Q1", "Hôm nay thị trường có rủi ro hơn bình thường không?", "Nhiệt kế thị trường"),
              ("Q2", "Mã nào có xác suất giảm mạnh cao nhất ở phiên tới?", "Bảng xếp hạng rủi ro"),
              ("Q3", "Vì sao mã đó bị đánh giá rủi ro cao?", "Chi tiết mã"),
              ("Q4", "Danh mục vay ký quỹ của tôi còn cách ngưỡng gọi ký quỹ bao xa?", "Danh mục margin"),
              ("Q5", "Danh mục sẽ ra sao nếu khủng hoảng cũ lặp lại?", "Kiểm tra sức chịu đựng"),
              ("Q6", "Các xác suất này đáng tin đến mức nào?", "Kiểm chứng mô hình")]
        for row in (qs[:3], qs[3:]):
            cols = st.columns(3)
            for c, (code, q, pg) in zip(cols, row):
                c.markdown(ui.card(code, q, ["Trang: <b>%s</b>" % pg], ui.BLUE, 130), unsafe_allow_html=True)
                c.button("Mở trang " + pg, key="go_" + code, on_click=_go, args=(pg,), **ui.WIDE)
    with ui.panel("Dữ liệu và cách sản phẩm hoạt động"):
        st.markdown(
            "- **Nguồn cốt lõi:** SSI FastConnect API V3, bảy nhóm dữ liệu: danh mục mã (`securitiesByBoard`), nến ngày cổ phiếu, "
            "chỉ số VN30 và hợp đồng VN30F1M (`ohlc`), tổng hợp giao dịch có lệnh mua/bán, khối ngoại và room (`securitiesSummary`), "
            "độ rộng thị trường, tự doanh và số mã giảm sàn (`indexSummary`), giá trần/sàn chính thức (`masterdata`), "
            "sự kiện quyền (`corporateActions`).\n"
            "- **Nguồn bổ trợ tùy chọn:** FRED (Cục Dự trữ Liên bang St. Louis) cho VIX và chỉ số USD; không có khóa thì sản phẩm vẫn chạy.\n"
            "- **Quy trình mỗi ngày:** tải dữ liệu sau 15:05 → kiểm tra chất lượng → tính 24 biến → mô hình xác suất → "
            "ghi dự báo kèm thời điểm (không bao giờ sửa) → nhiệt kế thị trường → đối chiếu dự báo cũ với kết quả thực tế.\n"
            "- **Kiểm chứng:** kiểm định ngoài mẫu theo từng năm, đo giá trị kinh tế so với cách loại ngẫu nhiên, và kiểm định tiến tới.")


def page_market(C) -> None:
    st.title("Nhịp rủi ro thị trường")
    ui.guide(["Chỉ số rủi ro thị trường = xác suất trung bình của mọi mã được chấm điểm trong ngày.",
              "Đường nét đứt là tỷ lệ nền (tần suất sự kiện trung bình trong lịch sử)."],
             ["Chọn khoảng thời gian.", "Đổi sự kiện cần dự báo và mô hình ở thanh bên trái."],
             ["Chỉ số cao hơn nhiều lần tỷ lệ nền: rủi ro hệ thống đang tăng so với bình thường.",
              "Độ rộng âm kéo dài và số mã giảm sàn tăng thường đi trước các nhịp bán giải chấp."])
    span = st.radio("Khoảng thời gian", ["3 tháng", "6 tháng", "1 năm"], index=2, horizontal=True, key="mk_span")
    days = {"3 tháng": 63, "6 tháng": 126, "1 năm": 260}[span]
    put("mk_days", days)
    ph = C.D.q("""SELECT trade_date, avg(prob) AS prob, avg(alert) AS alert_share, count(*) AS n FROM prob_hist
                  WHERE target = ? AND model = ? GROUP BY trade_date ORDER BY trade_date""", (C.target, C.model)).tail(days)
    mk = C.D.q("SELECT * FROM market ORDER BY trade_date").tail(days)
    base = _base(C)
    if ph.empty or mk.empty:
        st.info("Chưa có dữ liệu xác suất lịch sử. Chạy `python -m src.run predict`.")
        return
    tot = mk["advance"] + mk["decline"] + mk["no_change"]
    breadth = (mk["advance"] - mk["decline"]) / tot
    r = mk["index_value"].pct_change()
    vol_ann = np.sqrt((r ** 2).ewm(alpha=1 - config.EWMA_LAMBDA).mean() * 252)
    k = st.columns(5)
    ratio = ph["prob"].iloc[-1] / base if base == base else np.nan
    k[0].markdown(ui.kpi("Chỉ số rủi ro", ui.pct(ph["prob"].iloc[-1], 2), "bằng %s lần tỷ lệ nền" % ui.num(ratio, 2),
                         ui.ratio_color(ratio)), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Tỷ lệ mã mức Cảnh báo", ui.pct(ph["alert_share"].iloc[-1], 1)), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("VN-Index", ui.num(mk["index_value"].iloc[-1], 2), "%s so với phiên trước" % ui.pct(r.iloc[-1], 2),
                         ui.GREEN if r.iloc[-1] >= 0 else ui.RED), unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Độ rộng thị trường", ui.num(breadth.iloc[-1], 2), "(tăng - giảm) / tổng số mã"), unsafe_allow_html=True)
    k[4].markdown(ui.kpi("Biến động VN-Index (năm)", ui.pct(vol_ann.iloc[-1], 1), "EWMA, quy đổi theo năm"), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        with ui.panel("Chỉ số rủi ro thị trường", "xác suất trung bình các mã, %s" % M.TARGETS[C.target].lower(), height=380):
            fig = go.Figure(go.Scatter(x=ph["trade_date"], y=ph["prob"], mode="lines", line=dict(color=ui.BLUE, width=2),
                                       name="Xác suất trung bình", hovertemplate="%{y:.2%}<extra></extra>"))
            if base == base:
                fig.add_hline(y=base, line=dict(color=ui.MUTE, dash="dash", width=1.5),
                              annotation_text="tỷ lệ nền %s" % ui.pct(base, 2), annotation_position="top left")
            fig.update_yaxes(tickformat=".1%")
            ui.show(ui.layout(fig, 300))
    with right:
        with ui.panel("VN-Index", height=380):
            fig = go.Figure(go.Scatter(x=mk["trade_date"], y=mk["index_value"], mode="lines", line=dict(color=ui.INK, width=2),
                                       name="VN-Index", hovertemplate="%{y:,.2f}<extra></extra>"))
            ui.show(ui.layout(fig, 300))
    left, right = st.columns(2)
    with left:
        with ui.panel("Độ rộng thị trường", "dương: nhiều mã tăng hơn giảm", height=330):
            fig = go.Figure(go.Bar(x=mk["trade_date"], y=breadth, marker_color=np.where(breadth >= 0, ui.GREEN, ui.RED),
                                   name="Độ rộng", hovertemplate="%{y:.2f}<extra></extra>"))
            ui.show(ui.layout(fig, 250))
    with right:
        with ui.panel("Số mã giảm sàn toàn sàn HOSE", height=330):
            fig = go.Figure(go.Bar(x=mk["trade_date"], y=mk["floor"], marker_color=ui.RED, name="Số mã sàn",
                                   hovertemplate="%{y:.0f} mã<extra></extra>"))
            ui.show(ui.layout(fig, 220))
            st.markdown('<div class="note">SSI chỉ có số mã giảm sàn đáng tin từ năm 2025; trước đó trường này gần như luôn bằng 0.</div>',
                        unsafe_allow_html=True)
    last, prev = ph["prob"].iloc[-1], ph["prob"].iloc[-21:-1].mean() if len(ph) > 21 else np.nan
    lines = []
    if ratio == ratio:
        lines.append("Chỉ số rủi ro bằng %s lần tỷ lệ nền: %s." % (ui.num(ratio, 2),
                     "rủi ro hệ thống cao hơn đáng kể so với bình thường" if ratio >= 1.5 else
                     "rủi ro gần mức bình thường" if ratio >= 0.8 else "rủi ro thấp hơn bình thường"))
    if prev == prev:
        lines.append("So với trung bình 20 phiên trước (%s), chỉ số %s." % (ui.pct(prev, 2), "tăng" if last > prev else "giảm"))
    lines.append("Độ rộng âm ở %d/10 phiên gần nhất; %s mã giảm sàn ở phiên gần nhất." % (int((breadth.tail(10) < 0).sum()),
                                                                                       ui.num(mk["floor"].iloc[-1], 0)))
    ui.insight(lines, "Nhận định từ dữ liệu đang chọn")


def page_thermo(C) -> None:
    st.title("Nhiệt kế thị trường")
    ui.guide(["Mỗi tín hiệu được so với chính lịch sử 1 năm của nó (phân vị, chỉ dùng dữ liệu đến ngày đó).",
              "Điểm 0 là xấu nhất, 1 là tốt nhất trong 1 năm. Dưới 0,2: Tiêu cực; 0,2 - 0,4: Thận trọng; 0,4 - 0,8: Trung tính; từ 0,8: Tích cực.",
              "Điểm tổng hợp là trung bình các tín hiệu có dữ liệu."],
             ["Xem tín hiệu nào đang kéo điểm xuống.", "Đối chiếu bảng kiểm chứng: mỗi mức nhiệt kế đi kèm diễn biến VN-Index sau đó."],
             ["Nhiệt kế không dự báo chắc chắn; nó cho biết bối cảnh hiện tại giống những giai đoạn nào trong quá khứ."])
    th = C.D.q("SELECT * FROM thermo ORDER BY trade_date") if C.D.has("thermo") else pd.DataFrame()
    res = C.D.r("thermo") or {}
    if th.empty:
        st.info("Chưa có nhiệt kế. Chạy `python -m src.run predict`.")
        return
    last = th.iloc[-1]
    k = st.columns(4)
    k[0].markdown(ui.kpi("Mức nhiệt kế", last["category"] or "-", "điểm %s / 1" % ui.num(last["composite"], 2),
                         CAT_COLOR.get(last["category"], ui.MUTE), CAT_COLOR.get(last["category"], ui.BLUE)), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Số tín hiệu có dữ liệu", "%d / %d" % (int(last["n_signals"]), len(SIGNALS))), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Ngày dữ liệu", ui.dmy(last["trade_date"])), unsafe_allow_html=True)
    prev = th["composite"].iloc[-6] if len(th) > 6 else np.nan
    k[3].markdown(ui.kpi("Thay đổi 5 phiên", ui.num(last["composite"] - prev, 2) if prev == prev else "-",
                         "điểm tổng hợp", ui.GREEN if prev == prev and last["composite"] >= prev else ui.RED), unsafe_allow_html=True)
    st.write("")
    rows = []
    since = res.get("signals_since", {})
    for key, (label, direction, src) in SIGNALS.items():
        sc = last.get(key + "_score") if (key + "_score") in last else np.nan
        raw = last.get(key) if key in last else np.nan
        rows.append({"Tín hiệu": label, "Giá trị": raw, "Điểm (0-1)": sc, "Mức": category(sc) or "Không có dữ liệu",
                     "Chiều tốt": "cao là tốt" if direction > 0 else "thấp là tốt", "Nguồn": src,
                     "Có dữ liệu từ": ui.dmy(since.get(key)) if since.get(key) else "-"})
    t = pd.DataFrame(rows)
    t["Giá trị"] = pd.to_numeric(t["Giá trị"], errors="coerce")
    t["Điểm (0-1)"] = pd.to_numeric(t["Điểm (0-1)"], errors="coerce")
    with ui.panel("Các tín hiệu", "phiên %s" % ui.dmy(last["trade_date"])):
        ui.frame(t, column_config={
            "Giá trị": st.column_config.NumberColumn(format="%.4f"),
            "Điểm (0-1)": st.column_config.ProgressColumn("Điểm (0-1)", format="%.2f", min_value=0.0, max_value=1.0)})
    with ui.panel("Điểm tổng hợp 1 năm", "nền màu là bốn mức của nhiệt kế"):
        h = th.tail(260)
        fig = go.Figure()
        for lo, hi, cat_ in ((0, .2, "Tiêu cực"), (.2, .4, "Thận trọng"), (.4, .8, "Trung tính"), (.8, 1, "Tích cực")):
            fig.add_hrect(y0=lo, y1=hi, fillcolor=CAT_COLOR[cat_], opacity=0.09, line_width=0)
            fig.add_annotation(xref="paper", x=1.005, y=(lo + hi) / 2, text=cat_, showarrow=False, xanchor="left",
                               font=dict(size=11, color=CAT_COLOR[cat_]))
        fig.add_trace(go.Scatter(x=h["trade_date"], y=h["composite"], mode="lines", line=dict(color=ui.INK, width=2),
                                 name="Điểm tổng hợp", hovertemplate="%{y:.2f}<extra></extra>"))
        fig.update_yaxes(range=[0, 1])
        fig = ui.layout(fig, 300)
        fig.update_layout(margin=dict(l=8, r=80, t=10, b=8), showlegend=False)
        ui.show(fig)
    val = pd.DataFrame(res.get("validation", []))
    with ui.panel("Kiểm chứng nhiệt kế trên lịch sử", "VN-Index 5 phiên sau theo từng mức, từ 2018"):
        if val.empty:
            st.info("Chưa đủ lịch sử để kiểm chứng.")
        else:
            v = pd.DataFrame({"Mức": val["category"], "Số phiên": val["days"],
                              "VN-Index 5 phiên sau, trung bình (%)": 100 * pd.to_numeric(val["mean_fwd"], errors="coerce"),
                              "Xác suất giảm ≥ 3% (%)": 100 * pd.to_numeric(val["p_drop3"], errors="coerce"),
                              "Xác suất giảm ≥ 5% (%)": 100 * pd.to_numeric(val["p_drop5"], errors="coerce"),
                              "Xác suất giảm ≥ 3%, mọi phiên (%)": 100 * pd.to_numeric(val["base_p_drop3"], errors="coerce")})
            ui.frame(v, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in v.columns if c not in ("Mức", "Số phiên")})
            st.markdown('<div class="note">Ngưỡng các mức (phân vị 20/40/80) đặt trước, không tối ưu theo kết quả. Điểm mỗi ngày chỉ dùng dữ liệu '
                        'đến ngày đó nên bảng này là kiểm chứng ngoài mẫu.</div>', unsafe_allow_html=True)
    weak = t.dropna(subset=["Điểm (0-1)"]).sort_values("Điểm (0-1)").head(3)
    lines = ["Nhiệt kế ở mức %s với điểm %s; %d tín hiệu có dữ liệu." % (last["category"], ui.num(last["composite"], 2), int(last["n_signals"]))]
    if len(weak):
        lines.append("Tín hiệu yếu nhất: %s." % ", ".join("%s (%s)" % (r["Tín hiệu"].lower(), ui.num(r["Điểm (0-1)"], 2)) for _, r in weak.iterrows()))
    if not val.empty and last["category"] in set(val["category"]):
        rr = val.set_index("category").loc[last["category"]]
        lines.append("Trong lịch sử, ở mức này VN-Index giảm từ 3%% trở lên trong 5 phiên với xác suất %s (mọi phiên: %s)."
                     % (ui.pct(rr["p_drop3"]), ui.pct(rr["base_p_drop3"])))
    if not since.get("vix") and not since.get("usd20"):
        lines.append("Chưa có dữ liệu FRED (VIX, chỉ số USD): thêm FRED_API_KEY vào tệp .env nếu muốn bổ sung bối cảnh quốc tế.")
    ui.insight(lines, "Nhận định từ dữ liệu đang chọn")


def _has_table(C, name: str) -> bool:
    con = db.connect_ro(C.D.path)
    try:
        return db.has_table(con, name)
    finally:
        con.close()


def page_ranking(C) -> None:
    st.title("Bảng xếp hạng rủi ro")
    ui.guide(["Mỗi dòng là một mã, xếp theo xác suất giảm mạnh ở phiên kế tiếp (hoặc 5 phiên).",
              "Mức Cảnh báo: xác suất ≥ k lần tỷ lệ nền; k được chọn trên dữ liệu kiểm định, không chọn tùy ý."],
             ["Lọc theo ngành, thanh khoản tối thiểu, mức cảnh báo.", "Bấm tiêu đề cột để sắp xếp. Tải CSV ở cuối trang."],
             ["Tập trung vào các mã mức Cảnh báo mà bạn đang nắm giữ hoặc đang cho vay ký quỹ.",
              "Xác suất là ước lượng thống kê: phần lớn mã mức Cảnh báo vẫn không giảm mạnh (xem trang Kiểm chứng)."])
    sc = _scores(C)
    if sc["prob"].isna().all():
        st.info("Chưa có điểm cho mô hình và mục tiêu này.")
        return
    base, k = _base(C), _k(C)
    thr, wthr = k * base, _watch_mult(k) * base
    f1, f2, f3, f4 = st.columns([3, 2, 4, 2])
    sectors = sorted(sc["sector"].dropna().unique())
    put("rk_sector", f1.multiselect("Ngành", sectors, default=[s for s in keep("rk_sector", []) if s in sectors],
                                    placeholder="Tất cả ngành", key="rk_sector_w"))
    put("rk_adv", f2.number_input("Thanh khoản tối thiểu (tỷ đ)", 0.0, 1000.0, float(keep("rk_adv", 1.0)), 1.0, key="rk_adv_w"))
    with f3:
        st.markdown('<div style="font-size:.875rem;margin-bottom:.35rem">Mức</div>', unsafe_allow_html=True)
        cc = st.columns(3)
        for col, lv in zip(cc, ("Cảnh báo", "Theo dõi", "Bình thường")):
            put("rk_lv_" + lv, col.checkbox(lv, value=keep("rk_lv_" + lv, True), key="rk_lv_w_" + lv))
    put("rk_search", f4.text_input("Tìm mã", value=keep("rk_search", ""), key="rk_search_w").strip().upper())
    d = _filtered(C, sc)
    if d.empty:
        st.info("Không có mã nào thỏa bộ lọc.")
        return
    left, right = st.columns([3, 2])
    with left:
        with ui.panel("15 mã rủi ro cao nhất", M.TARGETS[C.target], height=450):
            top = d.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=top["prob"], y=top["symbol"], orientation="h",
                                   marker_color=[ui.LEVEL_COLOR.get(x, ui.BLUE) for x in top["level"]],
                                   customdata=np.stack([top["level"], top["sector"]], axis=1),
                                   hovertemplate="%{y}: %{x:.2%}<br>%{customdata[0]} - %{customdata[1]}<extra></extra>"))
            if thr == thr:
                fig.add_vline(x=thr, line=dict(color="#8b1e1e", dash="dash", width=3), layer="above")
                fig.add_annotation(x=thr, y=1.06, yref="paper", text="<b>Ngưỡng Cảnh báo %s</b>" % ui.pct(thr, 1), showarrow=False,
                                   font=dict(color="#8b1e1e", size=12), bgcolor="#ffffff", bordercolor="#8b1e1e", borderwidth=1)
            fig.update_xaxes(tickformat=".1%")
            fig = ui.layout(fig, 380, hover="closest")
            fig.update_layout(margin=dict(l=8, r=8, t=40, b=8))
            ui.show(fig)
    with right:
        with ui.panel("Phân phối xác suất các mã", "%d mã sau lọc" % len(d), height=450):
            xmax = float(max(d["prob"].max(), thr if thr == thr else 0) * 1.08)
            fig = go.Figure()
            if thr == thr:
                st.markdown('<div class="zones">%s</div>' % "".join(
                    '<span><i style="background:%s"></i>%s %s</span>' % (c_, lab, rng_) for c_, lab, rng_ in (
                        (ui.BLUE, "Bình thường", "< %s" % ui.pct(wthr, 1)), (ui.AMBER, "Theo dõi", "%s - %s" % (ui.pct(wthr, 1), ui.pct(thr, 1))),
                        (ui.RED, "Cảnh báo", "≥ %s" % ui.pct(thr, 1)))), unsafe_allow_html=True)
                for x0, x1, colr in ((0, wthr, ui.BLUE), (wthr, thr, ui.AMBER), (thr, xmax, ui.RED)):
                    fig.add_vrect(x0=x0, x1=x1, fillcolor=colr, opacity=0.12, line_width=0, layer="below")
            fig.add_trace(go.Histogram(x=d["prob"], nbinsx=30, marker_color=ui.INK, opacity=0.75,
                                       marker_line=dict(color="#ffffff", width=1), hovertemplate="%{x}<br>%{y} mã<extra></extra>"))
            if base == base:
                fig.add_vline(x=base, line=dict(color=ui.MUTE, dash="dot", width=2))
                fig.add_annotation(x=base, y=-0.16, yref="paper", text="tỷ lệ nền %s" % ui.pct(base, 1), showarrow=False,
                                   font=dict(size=11, color=ui.MUTE))
            fig.update_xaxes(tickformat=".1%", range=[0, xmax])
            fig = ui.layout(fig, 350, "Số mã", hover="closest")
            fig.update_layout(margin=dict(l=8, r=8, t=10, b=36))
            ui.show(fig)
    ev = _upcoming(C, d["symbol"])
    evmap = ev.groupby("symbol").apply(lambda g: "%s %s" % (ui.dmy(g["exright_date"].iloc[0]), g["event_type"].iloc[0])) if len(ev) else pd.Series(dtype=str)
    with ui.panel("Bảng xếp hạng"):
        other = "Xác suất 5 phiên (%)" if C.target == "y1" else "Xác suất 1 phiên (%)"
        t = pd.DataFrame({"Mã": d["symbol"], "Ngành": d["sector"], "Giá (đồng)": d["price_vnd"].round(0),
                          "Xác suất (%)": 100 * d["prob"], "Mức": d["level"], other: 100 * d["prob_other"],
                          "GTGD BQ 20 phiên (tỷ)": (d["adv20"] / 1e9).round(1), "Biến động ngày (%)": 100 * d["vol_ewma"],
                          "Sự kiện quyền sắp tới": d["symbol"].map(evmap).fillna("")})
        mx = float(max(t["Xác suất (%)"].max(), 1e-6))
        ui.frame(t, height=420, column_config={
            "Xác suất (%)": st.column_config.ProgressColumn("Xác suất (%)", format="%.2f%%", min_value=0.0, max_value=mx),
            "Biến động ngày (%)": st.column_config.NumberColumn(format="%.2f"), other: st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Tải bảng (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "xep_hang_rui_ro.csv", "text/csv")
    n_al = int((d["level"] == "Cảnh báo").sum())
    sec = d.groupby("sector")["prob"].mean().sort_values(ascending=False)
    lines = ["%d/%d mã sau lọc ở mức Cảnh báo (xác suất ≥ %s)." % (n_al, len(d), ui.pct(thr, 2) if thr == thr else "-"),
             "Mã rủi ro cao nhất: %s (%s), gấp %s lần tỷ lệ nền." % (d.iloc[0]["symbol"], ui.pct(d.iloc[0]["prob"], 2),
                                                                  ui.num(d.iloc[0]["prob"] / base, 1) if base == base else "-")]
    if len(sec) > 1:
        lines.append("Ngành có xác suất trung bình cao nhất: %s (%s)." % (sec.index[0], ui.pct(sec.iloc[0], 2)))
    if len(ev):
        lines.append("%d mã trong danh sách có sự kiện điều chỉnh giá trong 3 tuần tới (xem Lịch sự kiện quyền)." % ev["symbol"].nunique())
    ui.insight(lines, "Nhận định từ dữ liệu đang chọn")


def page_symbol(C) -> None:
    st.title("Chi tiết mã")
    ui.guide(["Biểu đồ trên: giá đã điều chỉnh. Biểu đồ dưới: xác suất theo mô hình hiện tại qua các phiên.",
              "Cột 'đóng góp' cho biết mỗi yếu tố đẩy rủi ro lên (dương) hay kéo xuống (âm) so với mã điển hình."],
             ["Chọn mã. Mặc định là mã rủi ro cao nhất hôm nay."],
             ["Rủi ro cao do biến động và thanh khoản thường kéo dài; do một phiên giảm sâu thì có thể qua nhanh.",
              "Xác suất lịch sử dùng mô hình hiện tại cho các ngày cũ (trong mẫu), chỉ để xem xu hướng."])
    sc = _scores(C).sort_values("prob", ascending=False)
    syms = sc["symbol"].tolist()
    if not syms:
        st.info("Chưa có dữ liệu.")
        return
    cur = keep("sym", syms[0])
    sym = st.selectbox("Mã cổ phiếu", syms, index=syms.index(cur) if cur in syms else 0, key="sym_w")
    put("sym", sym)
    row = sc[sc["symbol"] == sym].iloc[0]
    base = _base(C)
    k = st.columns(5)
    k[0].markdown(ui.kpi("Giá đóng cửa", ui.num(row["price_vnd"], 0) + " đ", row["sector"]), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Giá sàn phiên sau", ui.num(float(MG.floor_price(row["price_vnd"])), 0) + " đ", "biên độ ±7%"), unsafe_allow_html=True)
    ratio = row["prob"] / base if base == base else np.nan
    k[2].markdown(ui.kpi("Xác suất " + ("1 phiên" if C.target == "y1" else "5 phiên"), ui.pct(row["prob"], 2),
                         "bằng %s lần tỷ lệ nền" % ui.num(ratio, 1), ui.ratio_color(ratio)), unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Mức", row["level"], "", ui.LEVEL_COLOR.get(row["level"], ui.MUTE), ui.LEVEL_COLOR.get(row["level"], ui.BLUE)),
                  unsafe_allow_html=True)
    k[4].markdown(ui.kpi("GTGD bình quân 20 phiên", ui.num(row["adv20"] / 1e9, 1) + " tỷ"), unsafe_allow_html=True)
    st.write("")
    ev = _upcoming(C, [sym], adjusting_only=False)
    if len(ev):
        st.info("Sự kiện quyền sắp tới: " + "; ".join(_event_text(r) for _, r in ev.iterrows()))
    fr = C.D.q("SELECT trade_date, close FROM feat_recent WHERE symbol = ? ORDER BY trade_date", (sym,)).tail(260)
    ph = C.D.q("SELECT trade_date, prob, alert FROM prob_hist WHERE symbol = ? AND target = ? AND model = ? ORDER BY trade_date",
               (sym, C.target, C.model))
    left, right = st.columns([3, 2])
    with left:
        with ui.panel("Giá đã điều chỉnh và xác suất theo thời gian", "1 năm gần nhất", height=560):
            fig = go.Figure(go.Scatter(x=fr["trade_date"], y=fr["close"], mode="lines", line=dict(color=ui.INK, width=2), name="Giá",
                                       hovertemplate="%{y:,.2f}<extra></extra>"))
            ui.show(ui.layout(fig, 220))
            fig = go.Figure(go.Scatter(x=ph["trade_date"], y=ph["prob"], mode="lines", line=dict(color=ui.BLUE, width=2),
                                       name="Xác suất", hovertemplate="%{y:.2%}<extra></extra>"))
            al = ph[ph["alert"] == 1]
            fig.add_trace(go.Scatter(x=al["trade_date"], y=al["prob"], mode="markers", marker=dict(color=ui.RED, size=8),
                                     name="Ngày ở mức Cảnh báo", hovertemplate="%{y:.2%}<extra></extra>"))
            if base == base:
                fig.add_hline(y=base, line=dict(color=ui.MUTE, dash="dash", width=1))
            fig.update_yaxes(tickformat=".1%")
            ui.show(ui.layout(fig, 230))
    cb = C.D.q("SELECT feature, contribution, value FROM contrib_latest WHERE symbol = ? AND target = ?", (sym, C.target))
    with right:
        with ui.panel("Vì sao mức rủi ro như vậy?", "mô hình logistic, đóng góp log-odds", height=560):
            if cb.empty:
                st.info("Chỉ mô hình logistic giải thích được từng yếu tố.")
            else:
                cb["label"] = cb["feature"].map(LABELS).fillna(cb["feature"])
                cb = cb.reindex(cb["contribution"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
                fig = go.Figure(go.Bar(x=cb["contribution"], y=cb["label"], orientation="h",
                                       marker_color=np.where(cb["contribution"] > 0, ui.RED, ui.GREEN), customdata=cb["value"],
                                       hovertemplate="%{y}<br>đóng góp %{x:+.3f}<br>giá trị %{customdata:.4f}<extra></extra>"))
                ui.show(ui.layout(fig, 470, "", "Đóng góp vào log-odds", hover="closest"))
    if not cb.empty:
        up = cb[cb["contribution"] > 0].sort_values("contribution", ascending=False)["label"].head(3).tolist()
        down = cb[cb["contribution"] < 0].sort_values("contribution")["label"].head(2).tolist()
        put("sym_up", up)
        put("sym_down", down)
        ui.insight(["%s: xác suất %s, mức %s." % (sym, ui.pct(row["prob"], 2), row["level"]),
                    ("Yếu tố đẩy rủi ro lên nhiều nhất: %s." % ", ".join(up)) if up else "",
                    ("Yếu tố kéo rủi ro xuống: %s." % ", ".join(down)) if down else ""], "Nhận định từ dữ liệu đang chọn")


def page_events(C) -> None:
    st.title("Lịch sự kiện quyền")
    ui.guide(["Dữ liệu từ `corporateActions` của SSI, cập nhật mỗi lần chạy update (10 ngày trước đến 20 ngày sau).",
              "Hệ số điều chỉnh giá: giá tham chiếu ngày giao dịch không hưởng quyền = giá đóng cửa trước đó × hệ số."],
             ["Bật 'Chỉ sự kiện làm điều chỉnh giá' để bỏ các tin họp cổ đông, giao dịch nội bộ."],
             ["Với cổ phiếu thưởng và cổ tức, giá giảm ngay ngày không hưởng quyền nhưng cổ phiếu/tiền về tài khoản sau vài tuần: "
              "tỷ lệ ký quỹ tạm thời giảm dù giá trị thực không đổi."])
    if not C.D.has("corp_actions"):
        st.info("Chưa có dữ liệu sự kiện quyền. Chạy `python -m src.run update` để tải.")
        return
    only = st.checkbox("Chỉ sự kiện làm điều chỉnh giá", value=keep("ev_only", True), key="ev_only_w")
    put("ev_only", only)
    ev = _upcoming(C, adjusting_only=only)
    pos, _ = parse_portfolio(keep("port_text", DEFAULT_PORT))
    mine = {p.symbol for p in pos}
    sc = _scores(C).set_index("symbol")
    if ev.empty:
        st.info("Không có sự kiện nào sắp tới trong dữ liệu đã tải.")
        return
    t = pd.DataFrame({"Ngày không hưởng quyền": ev["exright_date"].dt.strftime("%d/%m/%Y"), "Mã": ev["symbol"],
                      "Sự kiện": ev["event_title"], "Loại": ev["event_type"], "Hệ số giá": ev["ratio"],
                      "Mức rủi ro": ev["symbol"].map(sc["level"]).fillna("Không chấm điểm"),
                      "Danh mục của bạn": ev["symbol"].isin(mine).map({True: "Có", False: ""})})
    k = st.columns(3)
    k[0].markdown(ui.kpi("Số sự kiện sắp tới", ui.num(len(t), 0)), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Trong danh mục của bạn", ui.num(int(ev["symbol"].isin(mine).sum()), 0)), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Mã đang ở mức Cảnh báo", ui.num(int((t["Mức rủi ro"] == "Cảnh báo").sum()), 0)), unsafe_allow_html=True)
    st.write("")
    with ui.panel("Sự kiện sắp tới", "sắp theo ngày"):
        ui.frame(t, height=min(460, 36 * (len(t) + 1) + 4), column_config={"Hệ số giá": st.column_config.NumberColumn(format="%.4f")})


def _margin_inputs(C):
    with ui.panel("Danh mục của bạn", "mỗi dòng: MÃ SỐ_LƯỢNG; dữ liệu tự nhập, không đọc tài khoản"):
        txt = st.text_area("Danh mục", value=keep("port_text", DEFAULT_PORT), height=120, key="port_w", label_visibility="collapsed")
        put("port_text", txt)
        c1, c2 = st.columns(2)
        cash = c1.number_input("Tiền mặt (đồng)", 0.0, 1e13, float(keep("cash", 0.0)), 1e6, key="cash_w", format="%.0f")
        loan = c2.number_input("Dư nợ ký quỹ (đồng)", 0.0, 1e13, float(keep("loan", 350e6)), 1e6, key="loan_w", format="%.0f")
        c3, c4 = st.columns(2)
        m_call = c3.number_input("Tỷ lệ duy trì (%)", 10.0, 90.0, float(keep("m_call", 100 * config.MARGIN_MAINT)), 1.0, key="m_call_w")
        m_force = c4.number_input("Tỷ lệ xử lý (%)", 5.0, 89.0, float(keep("m_force", 100 * config.MARGIN_FORCE)), 1.0, key="m_force_w")
        st.markdown('<div class="note">Mặc định: duy trì 35%, xử lý 25%. QĐ 87/QĐ-UBCK quy định tỷ lệ ký quỹ duy trì tối thiểu 30%; '
                    'mỗi công ty chứng khoán đặt mức riêng trong hợp đồng.</div>', unsafe_allow_html=True)
    for k_, v in (("cash", cash), ("loan", loan), ("m_call", m_call), ("m_force", m_force)):
        put(k_, v)
    return txt, cash, loan, m_call / 100, m_force / 100


def _feat_recent(C) -> pd.DataFrame:
    fr = C.D.q("SELECT * FROM feat_recent ORDER BY symbol, trade_date")
    if len(fr):
        fr["trade_date"] = pd.to_datetime(fr["trade_date"])
    return fr


def _portfolio_report(C, fr, txt, cash, loan, m_call, m_force):
    pos, bad = parse_portfolio(txt)
    known = set(fr["symbol"])
    missing = [p.symbol for p in pos if p.symbol not in known]
    pos = [p for p in pos if p.symbol in known]
    if not pos or m_force >= m_call:
        return None, pos, bad, missing
    return MG.risk_report(pos, cash, loan, fr, m_call=m_call, m_force=m_force), pos, bad, missing


def page_margin(C) -> None:
    st.title("Danh mục margin")
    ui.guide(["Tỷ lệ ký quỹ R = (giá trị chứng khoán + tiền - dư nợ) / (giá trị chứng khoán + tiền), theo Quyết định 87/QĐ-UBCK.",
              "Mức giảm cho phép: danh mục giảm đều bao nhiêu % thì R chạm ngưỡng gọi ký quỹ / bán giải chấp.",
              "Xác suất bị gọi ký quỹ lấy từ mô phỏng lịch sử có lọc 20.000 kịch bản, giữ tương quan giữa các mã."],
             ["Nhập mỗi dòng một mã và số lượng, ví dụ 'FPT 5000'. Nhập tiền mặt, dư nợ.",
              "Sửa tỷ lệ duy trì và tỷ lệ xử lý đúng theo hợp đồng ký quỹ của bạn."],
             ["Xác suất gọi ký quỹ trong 5 phiên > 10% là mức rủi ro cao theo ngưỡng của sản phẩm.",
              "Số phiên bán hết khi giảm sàn lớn: vị thế quá lớn so với thanh khoản, rủi ro kẹt hàng."])
    fr = _feat_recent(C)
    if fr.empty:
        st.info("Chưa có dữ liệu.")
        return
    left, right = st.columns([2, 3])
    with left:
        txt, cash, loan, m_call, m_force = _margin_inputs(C)
    rep, pos, bad, missing = _portfolio_report(C, fr, txt, cash, loan, m_call, m_force)
    if bad:
        st.error("Không đọc được các dòng: %s (mỗi dòng phải là MÃ SỐ_LƯỢNG)." % "; ".join(bad))
    if missing:
        st.error("Không có dữ liệu cho mã: %s (chỉ hỗ trợ cổ phiếu HOSE đủ thanh khoản trong 3 năm gần nhất)." % ", ".join(missing))
    if m_force >= m_call:
        st.error("Tỷ lệ xử lý phải thấp hơn tỷ lệ duy trì.")
        return
    if rep is None:
        st.info("Nhập ít nhất một mã có số lượng lớn hơn 0.")
        return
    with right:
        with ui.panel("Tình trạng ký quỹ", "mô phỏng %s kịch bản từ %d phiên lịch sử" % (ui.num(config.SIM_PATHS, 0), rep["sim_days"])):
            k = st.columns(3)
            k[0].markdown(ui.kpi("Giá trị chứng khoán", ui.num(rep["mv"] / 1e6, 1) + " triệu"), unsafe_allow_html=True)
            below = rep["ratio"] < m_call
            k[1].markdown(ui.kpi("Tỷ lệ ký quỹ hiện tại", ui.pct(rep["ratio"], 1),
                                 "dưới ngưỡng duy trì" if below else "trên ngưỡng duy trì", ui.RED if below else ui.GREEN), unsafe_allow_html=True)
            k[2].markdown(ui.kpi("Mức giảm đến gọi ký quỹ", ui.pct(rep["drop_to_call"], 1)), unsafe_allow_html=True)
            st.write("")
            k = st.columns(3)
            k[0].markdown(ui.kpi("Mức giảm đến bán giải chấp", ui.pct(rep["drop_to_force"], 1)), unsafe_allow_html=True)
            k[1].markdown(ui.kpi("P(gọi ký quỹ) 1 phiên", ui.pct(rep["p_call_1"], 2)), unsafe_allow_html=True)
            k[2].markdown(ui.kpi("P(gọi ký quỹ) 5 phiên", ui.pct(rep["p_call_5"], 2), "",
                                 ui.RED if rep["p_call_5"] > 0.1 else ui.MUTE), unsafe_allow_html=True)
            if rep.get("dist_5"):
                qs = np.array(rep["dist_5"])
                fig = go.Figure(go.Scatter(x=qs, y=np.linspace(0.01, 0.99, len(qs)), mode="lines", line=dict(color=ui.BLUE, width=2),
                                           name="Phân phối lợi suất 5 phiên",
                                           hovertemplate="lợi suất %{x:.1%}<br>xác suất thấp hơn %{y:.0%}<extra></extra>"))
                lo = float(qs.min()) - 0.04
                outside = []
                for x, name, col, where in ((-rep["drop_to_call"], "gọi ký quỹ", ui.AMBER, "top right"),
                                          (-rep["drop_to_force"], "bán giải chấp", ui.RED, "bottom left")):
                    if x >= lo:
                        fig.add_vline(x=x, line=dict(color=col, dash="dash", width=2), annotation_text=name, annotation_position=where)
                    else:
                        outside.append("%s ở %s" % (name, ui.pct(x, 1)))
                fig.update_xaxes(tickformat=".0%", range=[min(lo, -0.05), float(qs.max()) + 0.02])
                fig.update_yaxes(tickformat=".0%")
                ui.show(ui.layout(fig, 240, "Xác suất tích lũy", "Lợi suất danh mục sau 5 phiên", hover="closest"))
                if outside:
                    st.markdown('<div class="note">Ngưỡng %s, nằm ngoài khung phân phối 5 phiên.</div>' % "; ".join(outside),
                                unsafe_allow_html=True)
    sc = _scores(C).set_index("symbol")
    pt = pd.DataFrame(rep["positions"])
    with ui.panel("Từng vị thế", "thanh khoản khi bán tháo: bán tối đa %d%% khối lượng mỗi phiên" % round(100 * config.PARTICIPATION)):
        t = pd.DataFrame({"Mã": pt["symbol"], "Số lượng": pt["qty"], "Giá (đ)": pt["price"].round(0),
                          "Giá trị (triệu)": (pt["value"] / 1e6).round(1), "Giá sàn phiên sau": pt["floor_next"].round(0),
                          "Xác suất (%)": 100 * pt["symbol"].map(sc["prob"]), "Mức": pt["symbol"].map(sc["level"]),
                          "Bán hết, thường (phiên)": pt["days_normal"].round(2),
                          "Bán hết, giảm sàn (phiên)": pt["days_stress"].round(2)})
        ui.frame(t, column_config={"Xác suất (%)": st.column_config.NumberColumn(format="%.2f")})
    ev = _upcoming(C, [p.symbol for p in pos])
    if len(ev):
        with ui.panel("Sự kiện quyền ảnh hưởng tỷ lệ ký quỹ", "giả định cổ phiếu thưởng / cổ tức chưa về tài khoản"):
            val = pt.set_index("symbol")["value"]
            rows = []
            for _, r in ev.iterrows():
                if pd.isna(r["ratio"]) or r["symbol"] not in val:
                    continue
                loss = val[r["symbol"]] * (1 - r["ratio"])
                rows.append({"Mã": r["symbol"], "Ngày": ui.dmy(r["exright_date"]), "Sự kiện": r["event_title"],
                             "Hệ số": r["ratio"], "Giá trị tạm giảm (triệu)": round(loss / 1e6, 1),
                             "Tỷ lệ ký quỹ sau sự kiện (%)": 100 * MG.margin_ratio(rep["mv"] - loss, cash, loan)})
            if rows:
                ui.frame(pd.DataFrame(rows), column_config={"Hệ số": st.column_config.NumberColumn(format="%.4f"),
                                                            "Tỷ lệ ký quỹ sau sự kiện (%)": st.column_config.NumberColumn(format="%.1f")})
            else:
                st.markdown("Có sự kiện nhưng SSI chưa công bố hệ số điều chỉnh.")
    lines = ["Tỷ lệ ký quỹ hiện tại %s; danh mục chịu được mức giảm đều %s trước khi bị gọi ký quỹ và %s trước khi bị bán giải chấp."
             % (ui.pct(rep["ratio"], 1), ui.pct(rep["drop_to_call"], 1), ui.pct(rep["drop_to_force"], 1)),
             "Xác suất bị gọi ký quỹ: %s trong 1 phiên, %s trong 5 phiên; VaR 95%% 5 phiên = %s giá trị danh mục."
             % (ui.pct(rep["p_call_1"], 2), ui.pct(rep["p_call_5"], 2), ui.pct(rep["var95_5"], 1))]
    hi = t[t["Mức"] == "Cảnh báo"]["Mã"].tolist()
    if hi:
        lines.append("Mã đang ở mức Cảnh báo trong danh mục: %s." % ", ".join(hi))
    slow = t[t["Bán hết, giảm sàn (phiên)"] > 3]["Mã"].tolist()
    if slow:
        lines.append("Cần hơn 3 phiên để bán hết khi giảm sàn: %s - vị thế lớn so với thanh khoản." % ", ".join(slow))
    if rep["p_call_5"] > 0.10:
        lines.append("Xác suất gọi ký quỹ trong 5 phiên vượt ngưỡng 10%: danh mục ở vùng rủi ro cao theo tiêu chí của sản phẩm.")
    ui.insight(lines, "Nhận định từ dữ liệu đang chọn")


@st.cache_data(show_spinner=False)
def _episode_data(path: str, mtime: float, symbols: tuple):
    con = db.connect_ro(path)
    try:
        mk = con.execute("SELECT trade_date, index_value FROM market ORDER BY trade_date").df()
        ph = ",".join(["?"] * len(symbols)) or "''"
        cl = con.execute("SELECT symbol, trade_date, close FROM daily WHERE symbol IN (%s)" % ph, list(symbols)).df()
    finally:
        con.close()
    mk["trade_date"] = pd.to_datetime(mk["trade_date"])
    cl["trade_date"] = pd.to_datetime(cl["trade_date"])
    return mk.set_index("trade_date")["index_value"], cl.pivot_table(index="trade_date", columns="symbol", values="close")


def stress_all(C, fr, pos, cash, loan, m_call, m_force):
    idx, closes = _episode_data(str(C.D.path), _mtime(C.D.path), tuple(sorted(p.symbol for p in pos)))
    last = fr.sort_values("trade_date").groupby("symbol").tail(1).set_index("symbol")
    prices = {p.symbol: float(last.loc[p.symbol, "price_vnd"]) for p in pos}
    closes = closes.reindex(idx.index)
    return [STR.run(pos, prices, cash, loan, closes, idx, ep, m_call, m_force) for ep in STR.locate(idx)]


def page_stress(C) -> None:
    st.title("Kiểm tra sức chịu đựng")
    ui.guide(["Áp đúng diễn biến giá thật của từng mã trong danh mục qua các đợt sụt giảm lớn của VN-Index, từ đỉnh đến đáy.",
              "Đỉnh và đáy của mỗi đợt được xác định từ dữ liệu, không nhập tay.",
              "Mã chưa niêm yết HOSE ở đợt đó được thay bằng diễn biến VN-Index và được ghi rõ."],
             ["Danh mục, tiền mặt, dư nợ và các tỷ lệ lấy từ trang Danh mục margin."],
             ["Đợt làm danh mục bị gọi ký quỹ sớm nhất cho biết quy mô cú sốc mà danh mục hiện tại khó chịu được."])
    fr = _feat_recent(C)
    pos, _ = parse_portfolio(keep("port_text", DEFAULT_PORT))
    pos = [p for p in pos if p.symbol in set(fr["symbol"])]
    cash, loan = keep("cash", 0.0), keep("loan", 350e6)
    m_call, m_force = keep("m_call", 100 * config.MARGIN_MAINT) / 100, keep("m_force", 100 * config.MARGIN_FORCE) / 100
    if not pos:
        st.info("Nhập danh mục ở trang Danh mục margin trước.")
        return
    st.markdown("Danh mục: **%s**; dư nợ **%s triệu**; tiền mặt **%s triệu**; ngưỡng gọi ký quỹ **%s**, xử lý **%s**." % (
        ", ".join("%s %s" % (p.symbol, ui.num(p.qty, 0)) for p in pos), ui.num(loan / 1e6, 0), ui.num(cash / 1e6, 0),
        ui.pct(m_call, 0), ui.pct(m_force, 0)))
    res = stress_all(C, fr, pos, cash, loan, m_call, m_force)
    if not res:
        st.info("Dữ liệu chưa bao phủ các đợt sụt giảm lớn.")
        return
    t = pd.DataFrame([{"Đợt": r["name"], "Từ đỉnh": ui.dmy(r["peak"]), "Đến đáy": ui.dmy(r["trough"]), "Số phiên": r["sessions"],
                       "VN-Index (%)": 100 * r["index_drop"], "Danh mục (%)": 100 * r["portfolio_drop"],
                       "R thấp nhất (%)": 100 * r["min_ratio"],
                       "Gọi KQ sau (phiên)": str(r["call_session"]) if r["call_session"] is not None else "Không",
                       "Giải chấp sau (phiên)": str(r["force_session"]) if r["force_session"] is not None else "Không",
                       "Thay bằng VN-Index": ", ".join(r["proxies"])} for r in res])
    with ui.panel("Kết quả theo từng đợt"):
        ui.frame(t, column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("VN-Index (%)", "Danh mục (%)", "R thấp nhất (%)")})
    with ui.panel("Đường đi của tỷ lệ ký quỹ", "theo số phiên kể từ đỉnh"):
        fig = go.Figure()
        colors = [ui.BLUE, ui.ORANGE, ui.RED, ui.GREEN]
        for r, colr in zip(res, colors):
            fig.add_trace(go.Scatter(x=list(range(len(r["ratio_path"]))), y=r["ratio_path"], mode="lines", name=r["name"],
                                     line=dict(color=colr, width=2), hovertemplate="phiên %{x}: %{y:.1%}<extra></extra>"))
        fig.add_hline(y=m_call, line=dict(color=ui.AMBER, dash="dash", width=2), annotation_text="ngưỡng gọi ký quỹ")
        fig.add_hline(y=m_force, line=dict(color=ui.RED, dash="dash", width=2), annotation_text="ngưỡng xử lý")
        fig.update_yaxes(tickformat=".0%")
        ui.show(ui.layout(fig, 340, "Tỷ lệ ký quỹ", "Số phiên từ đỉnh"))
    worst = min(res, key=lambda r: r["min_ratio"])
    put("stress_worst", worst)
    lines = ["Đợt bất lợi nhất cho danh mục: %s, tỷ lệ ký quỹ xuống thấp nhất %s." % (worst["name"], ui.pct(worst["min_ratio"]))]
    for r in res:
        if r["force_session"] is not None:
            lines.append("%s: bị bán giải chấp sau %d phiên (danh mục giảm %s)." % (r["name"], r["force_session"], ui.pct(r["portfolio_drop"])))
        elif r["call_session"] is not None:
            lines.append("%s: bị gọi ký quỹ sau %d phiên." % (r["name"], r["call_session"]))
    ui.insight(lines, "Nhận định từ dữ liệu đang chọn")


def page_validation(C) -> None:
    st.title("Kiểm chứng mô hình")
    ui.guide(["AUC: xác suất mô hình xếp một ca giảm mạnh cao hơn một ca bình thường (0,5 = đoán ngẫu nhiên).",
              "PR-AUC và độ nâng nhóm 10%: hữu ích khi sự kiện hiếm.",
              "Mọi số liệu ở đây là NGOÀI MẪU: năm kiểm tra không được dùng để huấn luyện hay chọn ngưỡng."],
             ["Đổi mục tiêu và mô hình ở thanh bên trái."],
             ["Mô hình chỉ có giá trị gia tăng nếu hơn mô hình chuẩn (chỉ dùng biến động) ở phần lớn các năm.",
              "Giá trị kinh tế phải hơn cách loại ngẫu nhiên cùng số mã, nếu không thì chỉ là giảm vị thế đơn thuần."])
    wf = C.D.r("wf_" + C.target)
    if not wf:
        st.info("Chưa có kết quả kiểm định. Chạy `python -m src.run train`.")
        return
    yr = pd.DataFrame(wf["per_year"])
    pooled = pd.DataFrame(wf["pooled"])
    pr = pooled.set_index("model")
    vb = wf.get("vs_baseline", {}).get(C.model)
    k = st.columns(4)
    if C.model in pr.index:
        k[0].markdown(ui.kpi("AUC ngoài mẫu (gộp)", ui.num(pr.loc[C.model, "auc"], 3)), unsafe_allow_html=True)
        k[1].markdown(ui.kpi("Độ nâng nhóm 10% rủi ro nhất", ui.num(pr.loc[C.model, "lift10"], 2) + " lần"), unsafe_allow_html=True)
        k[2].markdown(ui.kpi("Độ chính xác của Cảnh báo", ui.pct(pr.loc[C.model, "precision"], 1),
                             "tỷ lệ nền %s" % ui.pct(pr.loc[C.model, "base_rate"], 2)), unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Số năm hơn mô hình chuẩn", "%d/%d" % (vb["years_better"], vb["years"]) if vb else "-"), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    with left:
        with ui.panel("AUC ngoài mẫu theo năm", "kiểm định walk-forward", height=380):
            fig = go.Figure()
            for kind, g in yr.groupby("model"):
                fig.add_trace(go.Scatter(x=g["year"], y=g["auc"], mode="lines+markers", name=M.MODEL_NAMES.get(kind, kind),
                                         line=dict(color=ui.MODEL_COLOR.get(kind), width=3 if kind == C.model else 2),
                                         marker=dict(size=8), hovertemplate="%{y:.3f}<extra></extra>"))
            fig.add_hline(y=0.5, line=dict(color=ui.MUTE, dash="dot", width=1))
            ui.show(ui.layout(fig, 300))
    with right:
        with ui.panel("Hiệu chỉnh xác suất", "dự báo trung bình so với tần suất thực tế, 10 nhóm", height=380):
            fig = go.Figure()
            mx = 0
            for kind, rows in wf["calibration"].items():
                c = pd.DataFrame(rows)
                mx = max(mx, c["p_mean"].max(), c["y_rate"].max())
                fig.add_trace(go.Scatter(x=c["p_mean"], y=c["y_rate"], mode="lines+markers", name=M.MODEL_NAMES.get(kind, kind),
                                         line=dict(color=ui.MODEL_COLOR.get(kind), width=2),
                                         hovertemplate="dự báo %{x:.2%}<br>thực tế %{y:.2%}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=ui.MUTE, dash="dot", width=1), name="Hoàn hảo", hoverinfo="skip"))
            fig.update_xaxes(tickformat=".1%")
            fig.update_yaxes(tickformat=".1%")
            ui.show(ui.layout(fig, 300, "Tần suất thực tế", "Xác suất dự báo", hover="closest"))
    with ui.panel("Kết quả gộp ngoài mẫu", "%s, các năm %s" % (M.TARGETS[C.target], ", ".join(str(y) for y in wf["test_years"]))):
        t = pooled.rename(columns={"model": "Mô hình", "n": "Số quan sát", "events": "Số sự kiện", "base_rate": "Tỷ lệ nền",
                                   "auc": "AUC", "ap": "PR-AUC", "brier_skill": "Brier skill", "lift10": "Độ nâng 10%",
                                   "precision": "Độ chính xác Cảnh báo", "recall": "Độ phủ Cảnh báo", "alert_share": "Tỷ lệ bị Cảnh báo"})
        t["Mô hình"] = t["Mô hình"].map(M.MODEL_NAMES)
        for c in ("Tỷ lệ nền", "Độ chính xác Cảnh báo", "Độ phủ Cảnh báo", "Tỷ lệ bị Cảnh báo"):
            if c in t:
                t[c] = 100 * pd.to_numeric(t[c], errors="coerce")
        t = t.rename(columns={c: c + " (%)" for c in ("Tỷ lệ nền", "Độ chính xác Cảnh báo", "Độ phủ Cảnh báo", "Tỷ lệ bị Cảnh báo")})
        ui.frame(t.drop(columns=[c for c in ("brier",) if c in t]).round(3),
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in t.columns if c.endswith("(%)")})
        if vb:
            st.markdown("Mô hình **%s** hơn mô hình chuẩn ở **%d/%d** năm, AUC tăng trung bình **%+.3f**. %s" % (
                M.MODEL_NAMES[C.model], vb["years_better"], vb["years"], vb["mean_auc_gain"],
                "Các biến ngoài biến động có giá trị gia tăng." if vb["mean_auc_gain"] > 0 and vb["years_better"] > vb["years"] / 2
                else "Các biến ngoài biến động CHƯA cho thấy giá trị gia tăng rõ ràng so với mô hình chuẩn."))
    bt = C.D.r("backtest_%s_logit" % C.target)
    if bt and bt.get("ok"):
        with ui.panel("Giá trị kinh tế của cảnh báo", "danh mục đồng tỷ trọng vay 2 lần, bán ở giá mở cửa phiên sau, ngoài mẫu %s - %s, đã trừ phí, thuế và lãi vay %s/năm"
                      % (ui.dmy(bt["from"]), ui.dmy(bt["to"]), ui.pct(bt["margin_rate"], 0))):
            if _has_table(C, "backtest_equity_" + C.target):
                eq = C.D.q("SELECT * FROM backtest_equity_%s ORDER BY trade_date" % C.target)
                fig = go.Figure()
                for col, lab, colr in (("giu_nguyen", "Giữ nguyên", ui.GREY), ("ngau_nhien", "Loại ngẫu nhiên cùng số mã", ui.ORANGE),
                                       ("ha_don_bay", "Hạ đòn bẩy ở mã Cảnh báo", ui.BLUE)):
                    fig.add_trace(go.Scatter(x=eq["trade_date"], y=eq[col], mode="lines", name=lab, line=dict(color=colr, width=2),
                                             hovertemplate="%{y:.3f}<extra></extra>"))
                ui.show(ui.layout(fig, 300, "Giá trị (ban đầu = 1)"))
            rows = []
            for key, lab in (("hold", "Giữ nguyên"), ("deleverage", "Hạ đòn bẩy ở mã Cảnh báo"), ("placebo", "Loại ngẫu nhiên (20 lần)")):
                s = bt[key]
                rows.append({"Cách xử lý": lab, "Tổng lợi suất (%)": 100 * s["total_return"], "Sụt giảm lớn nhất (%)": 100 * s["max_drawdown"],
                             "Biến động năm (%)": 100 * s["ann_vol"], "TB 5% ngày xấu nhất (%)": 100 * s["es5"], "Số ngày lỗ ≥ 3%": s["days_loss_3"]})
            ui.frame(pd.DataFrame(rows), column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                                                        ("Tổng lợi suất (%)", "Sụt giảm lớn nhất (%)", "Biến động năm (%)", "TB 5% ngày xấu nhất (%)")})
            lv = pd.DataFrame(bt["by_level"])
            if len(lv) == 2:
                a, b = lv.set_index("alert").loc[True], lv.set_index("alert").loc[False]
                rows = [{"Nhóm": "Mức Cảnh báo", "Số quan sát": int(a["n"]), "Lợi suất phiên sau (%)": 100 * a["mean_next"],
                         "Qua đêm, đến giá mở cửa (%)": 100 * a.get("mean_gap", np.nan), "Trong phiên (%)": 100 * a.get("mean_intra", np.nan),
                         "P(giảm ≥ 5%) cả phiên": 100 * a["p_drop5"], "P(mở cửa giảm ≥ 5%)": 100 * a.get("p_gap5", np.nan)},
                        {"Nhóm": "Các mức khác", "Số quan sát": int(b["n"]), "Lợi suất phiên sau (%)": 100 * b["mean_next"],
                         "Qua đêm, đến giá mở cửa (%)": 100 * b.get("mean_gap", np.nan), "Trong phiên (%)": 100 * b.get("mean_intra", np.nan),
                         "P(giảm ≥ 5%) cả phiên": 100 * b["p_drop5"], "P(mở cửa giảm ≥ 5%)": 100 * b.get("p_gap5", np.nan)}]
                ui.frame(pd.DataFrame(rows), column_config={c: st.column_config.NumberColumn(format="%.2f") for c in rows[0] if c not in ("Nhóm", "Số quan sát")})
                st.markdown("Cách tính: cảnh báo có sau khi đóng cửa phiên t, nên mã bị Cảnh báo chỉ bán được ở phiên mở cửa t+1 (ATO) và vẫn chịu "
                            "chênh lệch giá qua đêm. Mức giảm của mã Cảnh báo tập trung ở giá mở cửa (%s so với %s trong phiên). "
                            "So với loại ngẫu nhiên cùng số mã (trước phí, để loại chênh lệch do tần suất đổi mã), cách hạ đòn bẩy theo cảnh báo "
                            "có sụt giảm lớn nhất nhỏ hơn ở **%s** số lần mô phỏng. Giá trị của cảnh báo vì vậy nằm ở việc chuẩn bị tài sản đảm bảo "
                            "và hạn mức cho vay trước phiên, không nằm ở giao dịch sau khi có tín hiệu."
                            % (ui.pct(a.get("mean_gap"), 2), ui.pct(a.get("mean_intra"), 2), ui.pct(bt["placebo_beaten_share"], 0)))
    fw = C.D.r("forward") or {}
    with ui.panel("Kiểm định tiến tới", "dự báo được ghi trước khi biết kết quả, không bao giờ sửa"):
        rows = pd.DataFrame(fw.get("rows", []))
        if rows.empty:
            st.info("Chưa có dự báo nào có kết quả. Chạy `python -m src.run daily` mỗi ngày giao dịch sau 15:30.")
        else:
            rows = rows[rows["target"] == C.target]
            st.markdown("Từ **%s** đến **%s**: %s ngày dự báo, %s dự báo đã có kết quả." % (
                ui.dmy(fw.get("first")), ui.dmy(fw.get("last")), fw.get("n_days"), ui.num(fw.get("n_done"), 0)))
            t = rows[["model", "days", "n", "events", "base_rate", "auc", "alerts", "alert_hits", "alert_precision"]].rename(columns={
                "model": "Mô hình", "days": "Số ngày", "n": "Số dự báo", "events": "Số sự kiện", "base_rate": "Tần suất thực tế",
                "auc": "AUC", "alerts": "Số Cảnh báo", "alert_hits": "Cảnh báo đúng", "alert_precision": "Độ chính xác"})
            t["Mô hình"] = t["Mô hình"].map(M.MODEL_NAMES)
            ui.frame(t.round(4))
    if _has_table(C, "predictions"):
        lg = C.D.q("""SELECT p.asof_date, p.symbol, p.prob, p.created_at, f.r_next, f.y1, f.r_5, f.y5
                      FROM predictions p LEFT JOIN feat_recent f ON f.symbol = p.symbol AND f.trade_date = p.asof_date
                      WHERE p.level = 'Cảnh báo' AND p.target = ? AND p.model = ? ORDER BY p.asof_date DESC, p.prob DESC LIMIT 300""",
                   (C.target, C.model))
        with ui.panel("Nhật ký cảnh báo", "các lần Cảnh báo đã ghi và kết quả thực tế"):
            if lg.empty:
                st.info("Chưa có cảnh báo nào được ghi.")
            else:
                r_col, y_col = ("r_next", "y1") if C.target == "y1" else ("r_5", "y5")
                t = pd.DataFrame({"Dữ liệu đến": pd.to_datetime(lg["asof_date"]).dt.strftime("%d/%m/%Y"), "Mã": lg["symbol"],
                                  "Xác suất (%)": 100 * lg["prob"], "Ghi lúc": pd.to_datetime(lg["created_at"]).dt.strftime("%d/%m %H:%M"),
                                  "Lợi suất thực tế (%)": 100 * pd.to_numeric(lg[r_col], errors="coerce"),
                                  "Kết quả": pd.to_numeric(lg[y_col], errors="coerce").map({1.0: "Đã xảy ra", 0.0: "Không xảy ra"}).fillna("Chưa có kết quả")})
                ui.frame(t, height=320, column_config={"Xác suất (%)": st.column_config.NumberColumn(format="%.2f"),
                                                       "Lợi suất thực tế (%)": st.column_config.NumberColumn(format="%.2f")})
    cov = C.D.r("coverage") or {}
    if cov.get("ok"):
        with ui.panel("Độ phủ dữ liệu và thiên lệch sống sót", "SSI không trả lịch sử mã đã hủy niêm yết"):
            ct = pd.DataFrame(cov["table"])
            fig = go.Figure(go.Scatter(x=ct["year"], y=ct["coverage_rel"], mode="lines+markers", line=dict(color=ui.BLUE, width=2),
                                       name="Độ phủ tương đối", hovertemplate="%{y:.1%}<extra></extra>"))
            fig.add_hline(y=config.COVERAGE_MIN, line=dict(color=ui.RED, dash="dash", width=1), annotation_text="ngưỡng 85%")
            fig.update_yaxes(tickformat=".0%")
            ui.show(ui.layout(fig, 240))
            plaus = "khong dung do phu" not in cov.get("start_note", "")
            msg = ("Huấn luyện từ năm **%d**: năm sớm nhất mà từ đó mọi năm đều đủ dữ liệu độ rộng thị trường%s. "
                   "Độ phủ chỉ tính các phiên thuộc giai đoạn niêm yết HOSE. "
                   % (cov["start_year"], (" và độ phủ tương đối ≥ %d%%" % round(100 * config.COVERAGE_MIN)) if plaus else ""))
            if not plaus:
                msg += "Cách SSI đếm tổng số mã trong indexSummary thay đổi giữa các năm nên độ phủ chỉ mang tính tham khảo. "
            if cov["multiplier"] > 1:
                msg += "Hệ số thiên lệch sự kiện **m = %s**: xác suất hiển thị đã được hiệu chỉnh hệ số chặn." % ui.num(cov["multiplier"], 3)
            else:
                msg += ("**Chưa hiệu chỉnh thiên lệch sống sót (m = 1):** số mã giảm sàn của SSI không đủ năm đáng tin. "
                        "Xác suất có thể thấp hơn thực tế; thứ hạng giữa các mã không bị ảnh hưởng.")
            st.markdown(msg)


def page_quality(C) -> None:
    st.title("Chất lượng dữ liệu")
    ui.guide(["PASS: đạt. WARN: có vấn đề nhưng đã được xử lý theo cột 'Cách xử lý'. FAIL: dừng phân tích.",
              "Cột 'Ảnh hưởng đến kết quả' cho biết mức độ ảnh hưởng còn lại sau khi xử lý."],
             ["Bấm 'Kiểm tra kết nối SSI' để thử lấy token (chỉ khi máy có tệp .env)."],
             ["Khi dữ liệu cũ hoặc có nhiều lỗi tải, xác suất của ngày đó kém tin cậy."])
    st_ = C.status
    c1, c2, c3 = st.columns(3)
    c1.markdown(ui.card("Trạng thái kết nối", st_["text"], ["Dữ liệu đến phiên %s." % ui.dmy(st_["asof"]),
                                                          "Lần cập nhật gần nhất: %s." % (ui.dmy(C.info.get("last_update")) if C.info.get("last_update") else "-")],
                        st_["color"], 140), unsafe_allow_html=True)
    upd = st_["update"]
    c2.markdown(ui.card("Lần tải gần nhất", "%s mã, %s lỗi" % (upd.get("symbols", "-"), len(upd.get("failed", [])) if upd else "-"),
                        ["%s lượt gọi API, %s lần thử lại." % (upd.get("api_calls", "-"), upd.get("retries", "-")),
                         ("Mã lỗi: " + ", ".join(upd.get("failed", [])[:10])) if upd.get("failed") else "Không có mã lỗi."],
                        ui.BLUE, 140), unsafe_allow_html=True)
    with c3:
        st.markdown(ui.card("Kiểm tra ngay", "Kết nối SSI FastConnect", ["Chỉ lấy token, không tải dữ liệu."], ui.MUTE, 80),
                    unsafe_allow_html=True)
        if st.button("Kiểm tra kết nối SSI", key="ping", **ui.WIDE):
            try:
                from ..ssi_api.client import SSIClient
                SSIClient().token()
                st.success("Kết nối thành công, lấy được token.")
            except Exception as e:
                st.error("Không kết nối được: %s" % str(e)[:200])
    q = C.D.r("quality")
    with ui.panel("Kết quả kiểm tra chất lượng"):
        if not q:
            st.info("Chưa chạy kiểm tra. Chạy `python -m src.run quality`.")
        else:
            t = pd.DataFrame(q)
            if "anh_huong" not in t:
                t["anh_huong"] = ""
            t = t[["ma", "kiem_tra", "trang_thai", "so_lieu", "xu_ly", "anh_huong"]].rename(columns={
                "ma": "Mã", "kiem_tra": "Kiểm tra", "trang_thai": "Trạng thái", "so_lieu": "Số liệu", "xu_ly": "Cách xử lý",
                "anh_huong": "Ảnh hưởng đến kết quả"})
            t["_o"] = t["Mã"].str[1:].astype(int)
            ui.frame(t.sort_values("_o").drop(columns="_o"), height=500)
    if C.info["has"].get("fetch_log"):
        lg = C.D.q("SELECT logged_at, task, item, rows, status, detail FROM fetch_log ORDER BY logged_at DESC LIMIT 200")
        with ui.panel("Nhật ký tải dữ liệu", "200 dòng gần nhất"):
            if lg.empty:
                st.info("Nguồn này không có nhật ký tải (mô phỏng hoặc mẫu).")
            else:
                st.markdown("%d dòng lỗi trong 200 dòng gần nhất." % int((lg["status"] != "ok").sum()))
                ui.frame(lg.rename(columns={"logged_at": "Thời điểm", "task": "Tác vụ", "item": "Đối tượng", "rows": "Số dòng",
                                            "status": "Trạng thái", "detail": "Chi tiết"}), height=320)
    parts = ["SELECT 'daily' AS bang, count(*) AS so_dong, min(trade_date) AS tu, max(trade_date) AS den FROM daily",
             "SELECT 'summary', count(*), min(trade_date), max(trade_date) FROM summary",
             "SELECT 'market', count(*), min(trade_date), max(trade_date) FROM market",
             "SELECT 'predictions', count(*), min(asof_date), max(asof_date) FROM predictions"]
    if C.D.has("index_daily"):
        parts.append("SELECT 'index_daily (VN30, VN30F1M)', count(*), min(trade_date), max(trade_date) FROM index_daily")
    if C.D.has("corp_actions"):
        parts.append("SELECT 'corp_actions', count(*), min(exright_date), max(exright_date) FROM corp_actions")
    cnt = C.D.q(" UNION ALL ".join(parts))
    with ui.panel("Quy mô dữ liệu đã lưu"):
        ui.frame(cnt.rename(columns={"bang": "Bảng", "so_dong": "Số dòng", "tu": "Từ", "den": "Đến"}))


def _conclusion_data(C) -> dict:
    sc = _scores(C)
    base, k = _base(C), _k(C)
    out = {"asof": C.status["asof"], "base": base}
    th = _thermo_last(C)
    weak, strong, sig = [], [], pd.Series(dtype=float)
    if th is not None:
        sig = pd.Series({key: th.get(key + "_score") for key in SIGNALS if (key + "_score") in th})
        ok = sig.dropna().sort_values()
        weak = ["%s (%s)" % (SIGNALS[x][0].split(":")[0].lower(), ui.num(v, 2)) for x, v in ok.head(2).items() if v < 0.4]
        strong = ["%s (%s)" % (SIGNALS[x][0].split(":")[0].lower(), ui.num(v, 2)) for x, v in ok.tail(2).items() if v >= 0.6]
    ratio = sc["prob"].mean() / base if len(sc) and base == base else None
    out["market"] = CC.market_view(ratio, th["category"] if th is not None else None, weak, strong)
    d = _filtered(C, sc)
    sectors = keep("rk_sector", [])
    filt = "ngành: %s; thanh khoản ≥ %s tỷ" % (", ".join(sectors) if sectors else "tất cả", ui.num(keep("rk_adv", 1.0), 1))
    sec = d.groupby("sector")["prob"].mean().sort_values(ascending=False) if len(d) else pd.Series(dtype=float)
    out["group"] = CC.risk_group(len(d), int((d["level"] == "Cảnh báo").sum()), int((d["level"] == "Theo dõi").sum()),
                                 ["%s (%s)" % (r["symbol"], ui.pct(r["prob"], 1)) for _, r in d.head(5).iterrows()],
                                 ("%s (%s)" % (sec.index[0], ui.pct(sec.iloc[0], 2))) if len(sec) else None, filt, k * base)
    sym = st.session_state.get("k_sym")
    chosen = bool(sym and sym in set(sc["symbol"]))
    if not chosen and len(sc):
        sym = sc.sort_values("prob", ascending=False)["symbol"].iloc[0]
    if sym:
        row = sc[sc["symbol"] == sym].iloc[0]
        ev = _upcoming(C, [sym])
        up, down = (keep("sym_up", []), keep("sym_down", [])) if chosen else _drivers(C, sym)
        out["symbol"] = CC.symbol_view(sym, row["prob"], row["level"], base, up, down, [_event_text(r) for _, r in ev.iterrows()])
        if not chosen:
            out["symbol"]["lines"].append("Chưa chọn mã ở trang Chi tiết mã nên đang hiển thị mã có xác suất cao nhất.")
    else:
        out["symbol"] = CC.symbol_view(None, None, None, None, [], [], [])
    fr = _feat_recent(C)
    rep, pos, _, _ = _portfolio_report(C, fr, keep("port_text", DEFAULT_PORT), keep("cash", 0.0), keep("loan", 350e6),
                                       keep("m_call", 100 * config.MARGIN_MAINT) / 100, keep("m_force", 100 * config.MARGIN_FORCE) / 100)
    worst = None
    if rep:
        try:
            res = stress_all(C, fr, pos, keep("cash", 0.0), keep("loan", 350e6), rep["m_call"], rep["m_force"])
            worst = min(res, key=lambda r: r["min_ratio"]) if res else None
        except Exception:
            worst = None
    lv = sc.set_index("symbol")["level"]
    alerts = [p.symbol for p in pos if lv.get(p.symbol) == "Cảnh báo"]
    evp = _upcoming(C, [p.symbol for p in pos]) if pos else pd.DataFrame()
    out["portfolio"] = CC.portfolio_view(rep, alerts, [_event_text(r) for _, r in evp.iterrows()], worst)
    out["rep"] = rep
    thr = C.D.r("thermo") or {}
    out["scenarios"] = CC.scenarios(thr.get("validation", []), th["category"] if th is not None else None, rep)
    out["changes"] = CC.what_changes(sig)
    wf = C.D.r("wf_" + C.target) or {}
    pooled = {r["model"]: r for r in wf.get("pooled", [])}.get(C.model)
    vb = wf.get("vs_baseline", {}).get(C.model)
    fw = C.D.r("forward") or {}
    frow = next((r for r in fw.get("rows", []) if r["target"] == C.target and r["model"] == C.model), None)
    out["reliability"] = CC.reliability(pooled, "%d/%d" % (vb["years_better"], vb["years"]) if vb else None, frow,
                                        M.TARGETS[C.target], M.MODEL_NAMES[C.model], C.D.r("backtest_%s_logit" % C.target))
    out["top"] = d.head(15)
    return out


def _drivers(C, sym: str):
    cb = C.D.q("SELECT feature, contribution FROM contrib_latest WHERE symbol = ? AND target = ?", (sym, C.target))
    if cb.empty:
        return [], []
    cb["label"] = cb["feature"].map(LABELS).fillna(cb["feature"])
    up = cb[cb["contribution"] > 0].sort_values("contribution", ascending=False)["label"].head(3).tolist()
    down = cb[cb["contribution"] < 0].sort_values("contribution")["label"].head(2).tolist()
    return up, down


def _brief_html(C, data: dict) -> str:
    def sec(s):
        return "<h3>%s <small>(%s)</small></h3><ul>%s</ul>" % (_html.escape(s["title"]), _html.escape(s["tone"]),
                                                              "".join("<li>%s</li>" % _html.escape(x.replace("**", "")) for x in s["lines"]))
    rows = "".join("<tr><td>%s</td><td>%s</td><td>%.2f%%</td><td>%s</td></tr>" % (r["symbol"], _html.escape(str(r["sector"])), 100 * r["prob"], r["level"])
                   for _, r in data["top"].iterrows())
    sc = "".join("<h4>%s</h4><p><i>%s</i></p><p>%s</p>" % (s["name"], _html.escape(s["condition"]), " ".join(_html.escape(x) for x in s["lines"]))
                 for s in data["scenarios"])
    return ("<html><head><meta charset='utf-8'><title>Margin Radar - Bản tin</title><style>body{font-family:Georgia,serif;max-width:900px;"
            "margin:24px auto;color:#14213d}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:4px 8px}</style></head><body>"
            "<h1>Margin Radar - Bản tin rủi ro</h1><p>Dữ liệu đến phiên %s; dự báo cho phiên %s; nguồn: %s; mục tiêu: %s; mô hình: %s.</p>"
            "%s%s%s%s<h3>Kịch bản</h3>%s%s<h3>15 mã rủi ro cao nhất theo bộ lọc</h3><table><tr><th>Mã</th><th>Ngành</th><th>Xác suất</th>"
            "<th>Mức</th></tr>%s</table><p><i>%s</i></p></body></html>") % (
        ui.dmy(data["asof"]), ui.dmy(next_session(data["asof"])) if data["asof"] else "-", C.source_label, M.TARGETS[C.target],
        M.MODEL_NAMES[C.model], sec(data["market"]), sec(data["group"]), sec(data["symbol"]), sec(data["portfolio"]), sc,
        sec(data["reliability"]), rows, _html.escape(config.DISCLAIMER))


def page_conclusion(C) -> None:
    st.title("Kết luận")
    ui.guide(["Trang này tổng hợp theo đúng các lựa chọn ở các trang khác: nguồn dữ liệu, sự kiện cần dự báo, mô hình, bộ lọc ở "
              "Bảng xếp hạng, mã đang xem ở Chi tiết mã và danh mục ở Danh mục margin.",
              "Mọi câu được sinh từ quy tắc có ngưỡng rõ ràng và truy được về con số, không dùng AI viết."],
             ["Đổi lựa chọn ở các trang khác rồi quay lại đây.", "Tải bản tin để lưu hoặc gửi."],
             ["Đây là nhận định trung lập dựa trên dữ liệu, không phải khuyến nghị mua bán."])
    data = _conclusion_data(C)
    tones = [("Thị trường", data["market"]["tone"]), ("Nhóm rủi ro", data["group"]["tone"]),
             ("Danh mục", data["portfolio"]["tone"]), ("Độ tin cậy", data["reliability"]["tone"])]
    k = st.columns(4)
    for col, (lab, tone) in zip(k, tones):
        colr = ui.RED if tone in ("Rủi ro cao", "Mong manh", "Tập trung", "Yếu") else ui.AMBER if tone in (
            "Cần thận trọng", "Cần theo dõi", "Phân tán", "Trung bình", "Hạn chế") else ui.GREEN if tone in (
            "Bình thường", "Có vùng đệm", "Khá", "Tốt", "Không có mã Cảnh báo") else ui.MUTE
        col.markdown(ui.kpi(lab, tone, "", colr, colr), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    for col, key in ((left, "market"), (right, "group"), (left, "symbol"), (right, "portfolio")):
        with col:
            s = data[key]
            with ui.panel(s["title"], s["tone"]):
                st.markdown("\n".join("- " + x for x in s["lines"]))
    with ui.panel("Ba kịch bản", "xác suất lấy từ lịch sử nhiệt kế thị trường từ 2018"):
        cols = st.columns(3)
        for c, s, colr in zip(cols, data["scenarios"], (ui.GREEN, ui.BLUE, ui.RED)):
            c.markdown('<div class="scen" style="border-top:3px solid %s"><h4>%s</h4><div class="c">%s</div>%s</div>' % (
                colr, s["name"], s["condition"], "".join("<p>%s</p>" % x for x in s["lines"])), unsafe_allow_html=True)
    if data["changes"]:
        with ui.panel("Điều gì sẽ làm thay đổi nhận định này"):
            st.markdown("\n".join("- " + x for x in data["changes"]))
    s = data["reliability"]
    with ui.panel(s["title"], s["tone"]):
        st.markdown("\n".join("- " + x for x in s["lines"]))
    st.download_button("Tải bản tin (HTML)", _brief_html(C, data).encode("utf-8"),
                       "ban_tin_margin_radar_%s.html" % (data["asof"] or "na"), "text/html")
    st.download_button("Tải danh sách rủi ro (CSV)", data["top"][["symbol", "sector", "prob", "level"]].to_csv(index=False).encode("utf-8-sig"),
                       "rui_ro_%s.csv" % (data["asof"] or "na"), "text/csv")


def page_method(C) -> None:
    st.title("Phương pháp và giới hạn")
    with ui.panel("Kiến trúc xử lý"):
        st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fb", color="#2a78d6", fontname="Helvetica"];
            A [label="SSI FastConnect\\n7 nhóm API dữ liệu"]; B [label="Thu thập\\n(tăng dần, thử lại, nhật ký)"];
            C [label="Chuẩn hóa + DuckDB\\n(kiểm tra chất lượng)"]; D [label="Biến tài chính\\n(24 biến, không nhìn trước)"];
            E [label="Mô hình xác suất\\n(walk-forward)"]; F [label="Dự báo hằng ngày\\n(nhật ký bất biến)"];
            T [label="Nhiệt kế thị trường\\n(phân vị lịch sử)"]; G [label="Dashboard\\n(xếp hạng, ký quỹ, kết luận)"];
            A->B->C->D->E->F->G; C->T->G; }""")
    with ui.panel("Công thức chính"):
        st.markdown("**Biến mục tiêu** (tính trên giá đã điều chỉnh của SSI):")
        st.latex(r"y^{(1)}_{i,t} = \mathbf{1}\left[\frac{P_{i,t+1}}{P_{i,t}} - 1 \le -5\%\right], \qquad "
                 r"y^{(5)}_{i,t} = \mathbf{1}\left[\frac{P_{i,t+5}}{P_{i,t}} - 1 \le -10\%\right]")
        st.markdown("**Biến động EWMA** (RiskMetrics, λ = 0,94) và **mất cân bằng lệnh**:")
        st.latex(r"\sigma^2_{i,t} = \lambda\,\sigma^2_{i,t-1} + (1-\lambda)\,r^2_{i,t}, \qquad "
                 r"\mathrm{IMB}_{i,t} = \frac{\mathrm{totalBuy}_{i,t} - \mathrm{totalSell}_{i,t}}{\mathrm{totalBuy}_{i,t} + \mathrm{totalSell}_{i,t}}")
        st.markdown("**Mô hình logistic** và **hiệu chỉnh thiên lệch sống sót**:")
        st.latex(r"P(y_{i,t}=1) = \frac{1}{1+e^{-(\beta_0 + \boldsymbol\beta^\top \mathbf{x}_{i,t})}}, \qquad "
                 r"\hat\beta_0^{*} = \hat\beta_0 + \ln\frac{\tau}{1-\tau} - \ln\frac{\bar y}{1-\bar y}, \quad \tau = m\,\bar y")
        st.markdown("**Tỷ lệ ký quỹ** (QĐ 87/QĐ-UBCK) và **mức giảm cho phép** đến ngưỡng $m$:")
        st.latex(r"R = \frac{MV + C - L}{MV + C}, \qquad d^{*} = 1 - \frac{L/(1-m) - C}{MV}")
        st.markdown("**Điểm nhiệt kế** của tín hiệu $j$ ngày $t$ (phân vị trong 250 phiên trước, $s_j = \\pm 1$ là chiều tốt):")
        st.latex(r"q_{j,t} = \frac{1}{W}\sum_{k=1}^{W}\mathbf{1}\left[x_{j,t-k} < x_{j,t}\right], \qquad "
                 r"S_t = \frac{1}{J}\sum_{j} \left( q_{j,t}\ \text{nếu}\ s_j = 1,\ 1 - q_{j,t}\ \text{nếu}\ s_j = -1 \right)")
    coef = ((C.D.r("model_" + C.target) or {}).get("models", {}).get("logit", {}) or {}).get("coef", {})
    with ui.panel("Các biến dự báo", "hệ số logistic trên biến đã chuẩn hóa: dương = làm tăng rủi ro"):
        t = pd.DataFrame({"Biến": list(LABELS.keys()), "Ý nghĩa": list(LABELS.values())})
        t["Hệ số (%s)" % C.target] = t["Biến"].map(coef).round(3)
        ui.frame(t, height=420)
    bundle = (C.status["snap"].get("bundles") or {}).get(C.target, {})
    with ui.panel("Ngưỡng và tham số", "mọi ngưỡng đều có căn cứ"):
        b = bundle.get("models", {}).get(C.model, {})
        rows = [("Sự kiện mục tiêu 1 phiên", "≤ -5%", "Không phụ thuộc biên độ từng thời kỳ (biên độ HOSE từng là ±5%, nay ±7%)"),
                ("Sự kiện mục tiêu 5 phiên", "≤ -10%", "Tương ứng mức giảm làm tỷ lệ ký quỹ 50% giảm về khoảng 44%"),
                ("Mức Cảnh báo", "xác suất ≥ %s × tỷ lệ nền" % ui.num(b.get("k"), 1), "k tối đa hóa F1 trên năm kiểm định trước năm áp dụng"),
                ("Mức Theo dõi", "xác suất ≥ 2 × tỷ lệ nền", "Rủi ro gấp đôi bình thường"),
                ("Lọc thanh khoản", "≥ 1 tỷ đồng/phiên, ≥ 120 phiên lịch sử, giá ≥ 1.000 đ", "Loại mã mà lợi suất chủ yếu là nhiễu"),
                ("Giai đoạn trước khi lên HOSE", "cụm ≥ 2 phiên > 8,5% trong 365 ngày", "Biên độ HOSE ±7% nên phiên như vậy chỉ có ở sàn khác"),
                ("Mức nhiệt kế", "phân vị 20 / 40 / 80", "Ngũ phân vị dưới cùng là Tiêu cực, trên cùng là Tích cực; đặt trước, không tối ưu"),
                ("Tỷ lệ duy trì / xử lý mặc định", "35% / 25%", "QĐ 87/QĐ-UBCK: duy trì tối thiểu 30%; mức phổ biến của các công ty chứng khoán"),
                ("Giá trị kinh tế", "vay 2 lần, phí 0,15%, thuế bán 0,1%, lãi vay 13%/năm", "Mức phí và lãi vay phổ biến trên thị trường"),
                ("Tỷ lệ tham gia khi bán", "10% khối lượng phiên", "Hạn chế tác động giá khi thanh lý")]
        ui.frame(pd.DataFrame(rows, columns=["Tham số", "Giá trị", "Căn cứ"]))
    with ui.panel("Giới hạn và sử dụng có trách nhiệm"):
        st.markdown(
            "- **Không phải khuyến nghị đầu tư.** Xác suất là ước lượng thống kê; phần lớn mã ở mức Cảnh báo vẫn không giảm mạnh.\n"
            "- **Thiên lệch sống sót:** SSI không trả lịch sử mã đã hủy niêm yết; số mã sàn của SSI chỉ đáng tin từ 2025 nên chưa hiệu chỉnh được.\n"
            "- **Lịch sử ngoài HOSE:** nhận diện bằng quy tắc biên độ, có thể sót mã chuyển từ HNX ít biến động mạnh.\n"
            "- **Phái sinh:** SSI chỉ có VN30F1M từ 3/2025 và không có khối lượng mở; tín hiệu này không đưa vào mô hình.\n"
            "- **Khối ngoại toàn sàn** được cộng dồn từ dữ liệu từng mã vì trường tương ứng của indexSummary bằng 0 trước 2023.\n"
            "- **Mô phỏng ký quỹ** giả định danh mục và dư nợ không đổi, không tính lãi vay; tỷ lệ cho vay riêng từng mã không có trong dữ liệu.\n"
            "- **Kiểm tra sức chịu đựng** chỉ phản ánh các đợt đã xảy ra; khủng hoảng tương lai có thể khác.\n"
            "- Sản phẩm **không đặt lệnh**, không đọc tài khoản, không gọi bất kỳ endpoint giao dịch nào của SSI.")


def _go(name: str) -> None:
    st.session_state["page"] = name


def main() -> None:
    st.set_page_config(page_title="Margin Radar", layout="wide", initial_sidebar_state="expanded")
    ui.inject_css()
    st.sidebar.markdown('<div class="nav-brand">Margin Radar</div>', unsafe_allow_html=True)
    avail = [lbl for lbl, s in SOURCES.items() if store.paths(s)[0].exists()]
    if not avail:
        st.title("Margin Radar - chưa có dữ liệu")
        st.info("Chạy một trong các lệnh sau trong terminal rồi tải lại trang:\n\n"
                "- `python -m src.run demo` - tạo dữ liệu mô phỏng để xem thử (không cần khóa API)\n"
                "- `python -m src.run update` rồi `train` và `predict` - dữ liệu thật từ SSI (cần tệp .env)")
        return

    def ready(lbl):
        try:
            return Data(SOURCES[lbl]).info()["has"]["scores_latest"]
        except db.DBUnavailable:
            return False

    ready_list = [l for l in avail if ready(l)]
    default = ready_list[0] if ready_list else avail[0]
    cur = keep("source", default)
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGES[0]
    for group, pages in NAV:
        st.sidebar.markdown('<div class="nav-group">%s</div>' % group, unsafe_allow_html=True)
        for p in pages:
            st.sidebar.button(p, key="nav_" + p, on_click=_go, args=(p,),
                              type="primary" if st.session_state["page"] == p else "secondary", **ui.WIDE)
    st.sidebar.markdown('<div class="nav-group">Tùy chọn phân tích</div>', unsafe_allow_html=True)
    lbl = st.sidebar.radio("Nguồn dữ liệu", avail, index=avail.index(cur) if cur in avail else 0, key="source_w")
    put("source", lbl)
    tgt_lbl = st.sidebar.radio("Sự kiện cần dự báo", list(M.TARGETS.values()),
                               index=list(M.TARGETS).index(keep("target", "y1")), key="target_w")
    target = list(M.TARGETS)[list(M.TARGETS.values()).index(tgt_lbl)]
    put("target", target)
    mdl_lbl = st.sidebar.selectbox("Mô hình", list(M.MODEL_NAMES.values()),
                                   index=list(M.MODEL_NAMES).index(keep("model", config.PRIMARY_MODEL)), key="model_w",
                                   help="Mô hình chính là Logistic đầy đủ (giải thích được từng yếu tố).")
    model = list(M.MODEL_NAMES)[list(M.MODEL_NAMES.values()).index(mdl_lbl)]
    put("model", model)
    st.sidebar.markdown('<div class="nav-note">%s</div>' % config.DISCLAIMER, unsafe_allow_html=True)

    C = Ctx()
    C.source_label, C.source = lbl, SOURCES[lbl]
    C.D = Data(C.source)
    C.target, C.model = target, model
    try:
        C.info = C.D.info()
    except db.DBUnavailable as e:
        st.error(str(e))
        return
    C.is_demo = C.info["is_demo"] or C.source == "demo"
    C.status = status(C.D, C.info)
    strip(C)
    if not C.info["has"]["scores_latest"]:
        st.title("Chưa có kết quả phân tích")
        st.info("Cơ sở dữ liệu đã có nhưng chưa có điểm rủi ro. Chạy lần lượt: `python -m src.run quality%s`, "
                "`python -m src.run coverage%s`, `python -m src.run train%s`, `python -m src.run predict%s` rồi tải lại trang."
                % ((" --db " + C.source,) * 4 if C.source != "real" else ("",) * 4))
        if st.session_state["page"] == "Chất lượng dữ liệu":
            page_quality(C)
        return
    {"Giới thiệu": page_intro, "Nhịp rủi ro thị trường": page_market, "Nhiệt kế thị trường": page_thermo,
     "Bảng xếp hạng rủi ro": page_ranking, "Chi tiết mã": page_symbol, "Lịch sự kiện quyền": page_events,
     "Danh mục margin": page_margin, "Kiểm tra sức chịu đựng": page_stress, "Kiểm chứng mô hình": page_validation,
     "Chất lượng dữ liệu": page_quality, "Kết luận": page_conclusion, "Phương pháp và giới hạn": page_method}[st.session_state["page"]](C)