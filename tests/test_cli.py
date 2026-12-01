import shutil
from datetime import datetime

import pytest

from src import config, run
from src.analytics import model as M
from src.analytics import store
from src.data import db


def test_last_closed_session_before_and_after_close():
    assert str(run.last_closed_session(datetime(2026, 11, 26, 14, 50))) == "2026-11-25"
    assert str(run.last_closed_session(datetime(2026, 11, 26, 15, 30))) == "2026-11-26"
    assert str(run.last_closed_session(datetime(2026, 11, 30, 10, 0))) == "2026-11-27"
    assert str(run.last_closed_session(datetime(2026, 11, 29, 20, 0))) == "2026-11-27"


def test_predict_without_models_explains(tmp_path, monkeypatch):
    p = tmp_path / "x.duckdb"
    db.connect(p).close()
    monkeypatch.setitem(store.SOURCES, "real", (p, tmp_path / "none"))
    assert run.main(["predict"]) == 1


def test_walk_forward_needs_enough_years(demo_feat):
    with pytest.raises(ValueError, match="Can it nhat"):
        M.walk_forward(demo_feat, "y1", 2022, ("logit",), say=lambda s: None)


def test_sample_command_builds_small_real_sample(tmp_path, monkeypatch, demo_db):
    real = tmp_path / "real.duckdb"
    shutil.copy(demo_db, real)
    con = db.connect(real)
    db.set_meta(con, "is_demo", "0")
    con.close()
    (tmp_path / "m_real").mkdir()
    (tmp_path / "m_real" / "y1.joblib").write_bytes(b"x")
    monkeypatch.setitem(store.SOURCES, "real", (real, tmp_path / "m_real"))
    monkeypatch.setitem(store.SOURCES, "sample", (tmp_path / "s.duckdb", tmp_path / "m_sample"))
    monkeypatch.setattr(config, "SAMPLE_DB_PATH", tmp_path / "s.duckdb")
    assert run.main(["sample", "--n", "5"]) == 0
    con = db.connect_ro(tmp_path / "s.duckdb")
    try:
        assert con.execute("SELECT count(DISTINCT symbol) FROM daily").fetchall()[0][0] == 5
        assert db.get_meta(con, "is_sample") == "1" and not db.is_demo(con)
        assert con.execute("SELECT count(*) FROM market").fetchall()[0][0] > 0
    finally:
        con.close()
    assert (tmp_path / "m_sample" / "y1.joblib").exists()
