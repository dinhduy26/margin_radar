from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, GREY = "#2a78d6", "#e07b39", "#9aa5b1"
RED, AMBER, GREEN, MUTE = "#d03b3b", "#c98500", "#1f8a4c", "#6b7280"
INK, LINE, GRID = "#14213d", "#dfe5ec", "rgba(20,33,61,0.10)"
LEVEL_COLOR = {"Cảnh báo": RED, "Theo dõi": AMBER, "Bình thường": BLUE}
MODEL_COLOR = {"baseline": GREY, "logit": BLUE, "hgb": ORANGE}
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto+Serif:opsz,wght@8..144,400;8..144,500;8..144,600;8..144,700&display=swap');
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3,
div[data-testid="stMetricValue"], div[data-testid="stMarkdownContainer"] {font-family: 'Roboto Serif', Georgia, serif !important;}
.stApp {background: linear-gradient(160deg, #eef4fb 0%, #f6f8fb 55%, #fbf4e8 100%) fixed;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding: 2.2rem 1.6rem 2rem 1.6rem; max-width: 1500px;}
section[data-testid="stSidebar"] {background: linear-gradient(175deg, #14304f 0%, #1c4468 55%, #24577d 100%);}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {color: #e9f0f7 !important;}
section[data-testid="stSidebar"] div[data-baseweb="select"] span {color: #14213d !important;}
.nav-brand {font-weight: 700; font-size: 1.3rem; letter-spacing: .04em; color: #ffffff;}
.nav-sub {color: #b9cade !important; font-size: .82rem; line-height: 1.35; margin-bottom: .4rem;}
.nav-group {color: #9fb6cf !important; font-size: .74rem; font-weight: 600; margin: 1.15rem 0 .45rem .35rem; line-height: 1.2;
  text-transform: uppercase; letter-spacing: .05em; position: relative; z-index: 2;}
section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.nav-group), section[data-testid="stSidebar"] div.element-container:has(.nav-group) {margin-bottom: .1rem;}
section[data-testid="stSidebar"] div[data-testid="stRadio"] {margin-top: .35rem;}
.nav-note {color: #b9cade !important; font-size: .75rem; line-height: 1.45; border-top: 1px solid rgba(255,255,255,.18); padding-top: .7rem; margin-top: .8rem;}
section[data-testid="stSidebar"] div[data-testid="stButton"] button {width: 100%; justify-content: flex-start; background: transparent;
  border: 0; border-left: 4px solid transparent; border-radius: 8px; padding: .4rem .8rem; box-shadow: none; min-height: 0;}
section[data-testid="stSidebar"] div[data-testid="stButton"] button p {font-size: .98rem; font-weight: 500; color: #f3f7fb !important; text-align: left; width: 100%;}
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {background: rgba(255,255,255,.10);}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {background: rgba(255,255,255,.16); border-left-color: #f2b84b;}
section[data-testid="stSidebar"] div[data-testid="stButton"] button > div {justify-content: flex-start; width: 100%;}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {gap: .3rem;}
div[data-testid="stVerticalBlock"]:has(> div.element-container .ph), div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ph) {
  background: rgba(255,255,255,.97); border-radius: 12px; box-shadow: 0 2px 10px rgba(20,48,79,.07);}
div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #dfe5ec; border-top: 3px solid #2a78d6; border-radius: 10px;
  padding: .55rem .9rem; box-shadow: 0 2px 8px rgba(20,48,79,.05); min-height: 96px;}
div[data-testid="stMetricLabel"] p {font-size: .76rem; color: #52606f; font-weight: 500; white-space: normal; line-height: 1.25;}
div[data-testid="stMetricLabel"] {min-width: 0;}
div[data-testid="stMetricValue"] {font-size: 1.35rem; font-weight: 600; color: #14213d; font-variant-numeric: tabular-nums;}
div[data-testid="stMetricValue"] > div {white-space: normal; overflow-wrap: anywhere;}
.kpi {background: #ffffff; border: 1px solid #dfe5ec; border-top: 3px solid #2a78d6; border-radius: 10px; padding: .55rem .9rem;
  box-shadow: 0 2px 8px rgba(20,48,79,.05); min-height: 96px;}
.kpi .l {font-size: .76rem; color: #52606f; font-weight: 500; line-height: 1.25;}
.kpi .v {font-size: 1.35rem; font-weight: 600; color: #14213d; margin-top: .15rem; font-variant-numeric: tabular-nums;}
.kpi .n {font-size: .78rem; margin-top: .15rem;}
.scen {background: #ffffff; border: 1px solid #dfe5ec; border-radius: 10px; padding: .7rem .9rem; min-height: 190px;}
.scen h4 {margin: 0 0 .3rem 0; font-size: 1rem; padding: 0;}
.scen .c {color: #6b7280; font-size: .8rem; margin-bottom: .35rem;}
.scen p {font-size: .88rem; color: #263243; margin: .2rem 0;}
div[data-testid="stCheckbox"] {margin-top: .15rem;}
div[data-testid="stExpander"] details {background: rgba(255,255,255,.92); border-radius: 10px;}
.ph {font-size: .95rem; font-weight: 700; color: #14304f; border-bottom: 2px solid #eef2f6; padding-bottom: .45rem; margin-bottom: .6rem;}
.ph span {color: #6b7280; font-weight: 400; font-size: .8rem; margin-left: .6rem;}
.strip {display: flex; flex-wrap: wrap; align-items: center; gap: .35rem 1.5rem; background: linear-gradient(90deg, #14304f, #24577d);
  border-radius: 12px; padding: .65rem 1.1rem; margin-bottom: .9rem; box-shadow: 0 3px 12px rgba(20,48,79,.18);}
.strip .brand {font-weight: 700; letter-spacing: .05em; color: #f2b84b;}
.strip .it {color: #c6d5e6; font-size: .83rem;} .strip .it b {color: #ffffff; font-weight: 600; margin-left: .3rem;}
.tag {display: inline-block; padding: .08rem .55rem; border-radius: 999px; font-size: .74rem; font-weight: 600; white-space: nowrap;}
.card {background: #ffffff; border: 1px solid #dfe5ec; border-left: 4px solid #2a78d6; border-radius: 10px; padding: .8rem .95rem;
  margin-bottom: .5rem; box-shadow: 0 1px 6px rgba(20,48,79,.05);}
.card h4 {margin: .1rem 0 .35rem 0; font-size: 1rem; padding: 0; color: #14213d;}
.card p {margin: .2rem 0; font-size: .88rem; color: #3b4656; line-height: 1.45;}
.card .k {color: #6b7280; font-size: .75rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
.note {color: #6b7280; font-size: .82rem; line-height: 1.5;}
.disc {color: #7a4b00; background: #fff6e0; border: 1px solid #f1d9a6; border-radius: 8px; padding: .45rem .8rem; font-size: .8rem; margin: .2rem 0 .8rem 0;}
.insight li {margin-bottom: .3rem; font-size: .92rem; color: #263243;}
h1 {font-size: 1.6rem !important; color: #14304f !important; padding-bottom: .3rem !important;}
.zones{display:flex;gap:16px;flex-wrap:wrap;font-size:.8rem;color:#3d4b63;margin:-4px 0 4px 0}
.zones span{display:inline-flex;align-items:center;gap:6px}
.zones i{display:inline-block;width:12px;height:12px;border-radius:2px;opacity:.75}
</style>"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def panel(title: str, sub: str = "", height=None):
    c = st.container(border=True, height=height) if height else st.container(border=True)
    c.markdown('<div class="ph">%s<span>%s</span></div>' % (title, sub), unsafe_allow_html=True)
    return c


def guide(read: list, use: list, conclude: list) -> None:
    with st.expander("📖 Hướng dẫn đọc và sử dụng trang này", expanded=False):
        c1, c2, c3 = st.columns(3)
        for c, head, items in ((c1, "Đọc thế nào", read), (c2, "Thao tác gì", use), (c3, "Rút ra điều gì", conclude)):
            c.markdown("**%s**\n\n%s" % (head, "\n".join("- " + x for x in items)))


def insight(lines: list, title: str = "Nhận định tự động từ dữ liệu đang chọn") -> None:
    lines = [x for x in lines if x]
    if lines:
        with panel("💡 " + title):
            st.markdown('<ul class="insight">%s</ul>' % "".join("<li>%s</li>" % x for x in lines), unsafe_allow_html=True)


def tag(text: str, color: str) -> str:
    return '<span class="tag" style="background:%s1a;color:%s;border:1px solid %s66">%s</span>' % (color, color, color, text)


def card(kicker: str, title: str, body: list, color: str = BLUE, min_h: int = 0) -> str:
    return ('<div class="card" style="border-left-color:%s;min-height:%dpx"><div class="k">%s</div><h4>%s</h4>%s</div>'
            % (color, min_h, kicker, title, "".join("<p>%s</p>" % b for b in body)))


def kpi(label: str, value: str, note: str = "", color: str = MUTE, top: str = BLUE) -> str:
    return ('<div class="kpi" style="border-top-color:%s"><div class="l">%s</div><div class="v">%s</div>'
            '<div class="n" style="color:%s">%s</div></div>' % (top, label, value, color, note))


def ratio_color(x) -> str:
    if x is None or pd.isna(x):
        return MUTE
    return GREEN if x < 1 else AMBER if x < 1.5 else RED


def disclaimer(text: str) -> None:
    st.markdown('<div class="disc">⚠️ %s</div>' % text, unsafe_allow_html=True)


def layout(fig: go.Figure, height: int = 300, ytitle: str = "", xtitle: str = "", hover: str = "x unified") -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=8, r=8, t=30, b=8), hovermode=hover,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#3b4656", size=12, family="Roboto Serif, Georgia, serif"))
    fig.update_xaxes(showgrid=False, title=xtitle, linecolor=LINE)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title=ytitle)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, **WIDE, config={"displayModeBar": False})


def frame(df: pd.DataFrame, height=None, column_config=None) -> None:
    kw = dict(WIDE)
    if height:
        kw["height"] = height
    if column_config:
        kw["column_config"] = column_config
    st.dataframe(df, hide_index=True, **kw)


def num(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "-"
    s = "{:,.{}f}".format(float(x), nd)
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, nd: int = 1) -> str:
    return "-" if x is None or pd.isna(x) else num(100 * float(x), nd) + "%"


def dmy(d) -> str:
    return "-" if d is None or (not isinstance(d, str) and pd.isna(d)) else pd.Timestamp(d).strftime("%d/%m/%Y")
