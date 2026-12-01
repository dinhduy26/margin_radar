from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

BASE_URL = "https://api.ssi.com.vn"
TZ = "Asia/Ho_Chi_Minh"
REQUEST_PAUSE = 0.12
PAGE_SIZE = 500
BOARD = "HOSE"

DB_PATH = Path(os.environ.get("MR_DB", ROOT / "data" / "margin_radar.duckdb"))
DEMO_DB_PATH = ROOT / "data" / "demo.duckdb"
SAMPLE_DB_PATH = ROOT / "data_sample" / "sample.duckdb"
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
OUT_DIR = ROOT / "outputs"

HISTORY_START = date(2010, 1, 1)
UPDATE_LOOKBACK_DAYS = 10

MIN_ADV20_VALUE = 1e9
MIN_HISTORY = 120
MIN_PRICE_VND = 1000

TARGET_1D = -0.05
TARGET_5D = -0.10
H5 = 5
HOSE_BAND = 0.07
REGIME_JUMP = 0.085
REGIME_WINDOW_DAYS = 365
NEAR_FLOOR = -0.065

EWMA_LAMBDA = 0.94
ADV_WIN = 20
Z_WIN = 60
LONG_VOL_WIN = 120
STREAK_CAP = 10

COVERAGE_MIN = 0.85
BAND7_FROM = date(2013, 1, 15)

MIN_TRAIN_YEARS = 4
EMBARGO_DAYS = H5
TRAIN_MAX_ROWS = 600_000
RANDOM_STATE = 42
PRIMARY_MODEL = "logit"
ALERT_MULTIPLES = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
WATCH_MULTIPLE = 2.0

MARGIN_INITIAL = 0.50
MARGIN_MAINT = 0.35
MARGIN_FORCE = 0.25
PARTICIPATION = 0.10
SIM_PATHS = 20000
SIM_YEARS = 3

INDEX_SYMBOLS = {"VN30": date(2017, 1, 1), "VN30F1M": date(2025, 1, 1)}
CORP_ACTION_DAYS_AHEAD = 20
CORP_ACTION_DAYS_BACK = 10
FRED_SERIES = {"VIXCLS": "VIX (biến động kỳ vọng S&P 500)", "DTWEXBGS": "Chỉ số USD rộng (Fed)"}
FRED_START = date(2017, 1, 1)
THERMO_WINDOW = 250
THERMO_BINS = (0.2, 0.4, 0.8)
FEE_RATE = 0.0015
SELL_TAX = 0.001

DISCLAIMER = ("Công cụ phân tích học thuật, không phải khuyến nghị đầu tư. "
              "Xác suất là ước lượng thống kê từ dữ liệu quá khứ và có thể sai.")
