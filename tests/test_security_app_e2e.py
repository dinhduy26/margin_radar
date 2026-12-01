import re
import shutil
from pathlib import Path

import pytest

from src import config, run
from src.analytics import store
from src.data import db, demo

ROOT = Path(__file__).resolve().parent.parent
SRC_FILES = [p for p in (ROOT / "src").rglob("*.py")] + [ROOT / "app.py"]


def test_no_trading_or_account_endpoints_in_source():
    for p in SRC_FILES:
        txt = p.read_text(encoding="utf-8")
        assert "/trading/" not in txt, p
        assert "/account/" not in txt, p


def test_no_hardcoded_secrets():
    pat = re.compile(r"(apiKey|apiSecret|SSI_API_KEY|SSI_API_SECRET)\s*[=:]\s*['\"][A-Za-z0-9]{16,}")
    for p in SRC_FILES + [ROOT / ".env.example", ROOT / "README.md"]:
        if p.exists():
            assert not pat.search(p.read_text(encoding="utf-8")), p


def test_env_example_and_gitignore():
    ex = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "SSI_API_KEY=" in ex and "SSI_API_SECRET=" in ex
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi and "data/" in gi


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, demo_data):
    tmp = tmp_path_factory.mktemp("e2e")
    p = tmp / "demo.duckdb"
    con = db.connect(p)
    for t in demo.TABLES:
        db.upsert(con, t, demo_data[t])
    db.set_meta(con, "is_demo", "1")
    con.close()
    mp = pytest.MonkeyPatch()
    mp.setitem(store.SOURCES, "demo", (p, tmp / "models"))
    mp.setitem(store.SOURCES, "real", (tmp / "khong_co.duckdb", tmp / "m_real"))
    mp.setitem(store.SOURCES, "sample", (tmp / "khong_co2.duckdb", tmp / "m_sample"))
    mp.setattr(config, "OUT_DIR", tmp / "outputs")
    codes = {}
    for cmd in (["quality"], ["coverage"], ["train", "--holdout-days", "20", "--models", "baseline,logit"],
                ["predict", "--replay-days", "20"], ["report"], ["status"]):
        codes[cmd[0]] = run.main(cmd + ["--db", "demo"])
    yield {"tmp": tmp, "db": p, "codes": codes}
    mp.undo()


def test_pipeline_commands_succeed(pipeline):
    assert all(c == 0 for c in pipeline["codes"].values()), pipeline["codes"]
    con = db.connect_ro(pipeline["db"])
    try:
        for t in ("scores_latest", "contrib_latest", "prob_hist", "feat_recent", "wf_pred_y1", "predictions", "thermo",
                  "backtest_equity_y1"):
            assert db.has_table(con, t), t
        bt = db.load_result(con, "backtest_y1_logit")
        assert bt["ok"] and 0 <= bt["placebo_beaten_share"] <= 1 and bt["hold"]["max_drawdown"] < 0
        fw = db.load_result(con, "forward")
        assert fw["n_done"] > 0
    finally:
        con.close()
    out = pipeline["tmp"] / "outputs" / "demo"
    assert (out / "hinh_kiem_dinh_y1.png").exists() and (out / "kiem_dinh_y1_theo_nam.csv").exists()


def test_replay_refused_on_real_data(pipeline, monkeypatch, tmp_path):
    p = tmp_path / "real.duckdb"
    shutil.copy(pipeline["db"], p)
    con = db.connect(p)
    db.set_meta(con, "is_demo", "0")
    con.close()
    monkeypatch.setitem(store.SOURCES, "real", (p, pipeline["tmp"] / "models"))
    assert run.main(["predict", "--replay-days", "5"]) == 2


def test_dashboard_all_pages_render(pipeline):
    from streamlit.testing.v1 import AppTest
    from src.app import dashboard as D
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    for page in D.PAGES:
        at.session_state["page"] = page
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
    assert any("MÔ PHỎNG" in w.value for w in at.warning)


def test_dashboard_margin_page_handles_bad_input(pipeline):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["page"] = "Danh mục margin"
    at.run()
    at.number_input(key="m_force_w").set_value(40.0).run()
    assert any("thấp hơn tỷ lệ duy trì" in e.value for e in at.error)
    at.number_input(key="m_force_w").set_value(25.0).run()
    at.text_area(key="port_w").set_value("FPT 1000\nXXX 200\nHPG").run()
    errs = " ".join(e.value for e in at.error)
    assert "XXX" in errs and "HPG" in errs


def test_dashboard_conclusion_follows_selections(pipeline):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["page"] = "Chi tiết mã"
    at.run()
    sym = at.selectbox(key="sym_w").value
    at.session_state["page"] = "Kết luận"
    at.run()
    assert not at.exception and not at.error
    text = " ".join(m.value for m in at.markdown)
    assert sym in text and "Ba kịch bản" in text
    assert "nên mua" not in text.lower() and "nên bán" not in text.lower()


def test_dashboard_without_data_shows_instructions(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    for s in ("real", "sample", "demo"):
        monkeypatch.setitem(store.SOURCES, s, (tmp_path / ("%s.duckdb" % s), tmp_path / s))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("chưa có dữ liệu" in t.value.lower() for t in at.title)


def test_dashboard_reports_locked_or_unanalysed_db(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    p = tmp_path / "real.duckdb"
    db.connect(p).close()
    monkeypatch.setitem(store.SOURCES, "real", (p, tmp_path / "m"))
    for s in ("sample", "demo"):
        monkeypatch.setitem(store.SOURCES, s, (tmp_path / ("%s.duckdb" % s), tmp_path / s))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Chưa có kết quả phân tích" in t.value for t in at.title)
