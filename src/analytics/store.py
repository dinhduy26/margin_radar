from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import joblib
import sklearn

from .. import config
from ..timeutil import now_vn

SOURCES = {
    "real": (config.DB_PATH, config.MODEL_DIR / "real"),
    "sample": (config.SAMPLE_DB_PATH, config.ROOT / "data_sample" / "models"),
    "demo": (config.DEMO_DB_PATH, config.MODEL_DIR / "demo"),
}


log = logging.getLogger("margin_radar.store")

def paths(source: str):
    if source not in SOURCES:
        raise ValueError("Nguon du lieu khong hop le: %s (chon real/sample/demo)" % source)
    return SOURCES[source]


def save(bundle: dict, source: str) -> Path:
    _, mdir = paths(source)
    mdir.mkdir(parents=True, exist_ok=True)
    bundle = dict(bundle)
    bundle["version"] = now_vn().strftime("%Y%m%d-%H%M")
    bundle["sklearn"] = sklearn.__version__
    p = mdir / ("%s.joblib" % bundle["target"])
    joblib.dump(bundle, p)
    return p


def load(source: str, target: str) -> Optional[dict]:
    _, mdir = paths(source)
    p = mdir / ("%s.joblib" % target)
    if not p.exists():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = joblib.load(p)
    except Exception as e:
        log.warning("Khong doc duoc mo hinh %s: %s", p, e)
        return None
    if b.get("sklearn") and b["sklearn"].split(".")[:2] != sklearn.__version__.split(".")[:2]:
        log.warning("Mo hinh %s tao bang scikit-learn %s, may dang dung %s: chay lai train", p, b["sklearn"], sklearn.__version__)
        return None
    return b
