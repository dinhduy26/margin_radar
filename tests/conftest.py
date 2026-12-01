import pandas as pd
import pytest

from src.data import db, demo
from src.finance import features as F


@pytest.fixture(scope="session")
def demo_data():
    from datetime import date
    return demo.generate(end=date(2024, 12, 31), start=date(2014, 1, 2), n_live=30, n_dead=8, seed=3, imb_effect=2.0)


@pytest.fixture(scope="session")
def demo_db(tmp_path_factory, demo_data):
    p = tmp_path_factory.mktemp("db") / "demo.duckdb"
    con = db.connect(p)
    for t in demo.TABLES:
        db.upsert(con, t, demo_data[t])
    db.set_meta(con, "is_demo", "1")
    con.close()
    return p


@pytest.fixture(scope="session")
def demo_feat(demo_db):
    con = db.connect_ro(demo_db)
    try:
        return F.from_db(con)
    finally:
        con.close()
