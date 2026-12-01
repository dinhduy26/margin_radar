from __future__ import annotations

import logging
import os
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import requests

from .. import config

log = logging.getLogger("margin_radar.ssi")


class SSIError(Exception):

    def __init__(self, message: str, code: Optional[int] = None, status: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.status = status


def fmt_dt(x: datetime) -> str:
    return x.strftime("%Y/%m/%d %H:%M:%S")


def fmt_d(x: date) -> str:
    return x.strftime("%Y/%m/%d")


class SSIClient:
    COMMON_CAPS = (10, 20, 50, 100, 200, 250, 1000)

    def __init__(self, key: Optional[str] = None, secret: Optional[str] = None,
                 session: Optional[requests.Session] = None, pause: float = config.REQUEST_PAUSE,
                 sleep=time.sleep, now=time.time):
        self.key = key or os.environ.get("SSI_API_KEY", "")
        self.secret = secret or os.environ.get("SSI_API_SECRET", "")
        if not self.key or not self.secret:
            raise SSIError("Thieu SSI_API_KEY / SSI_API_SECRET (sao chep .env.example thanh .env roi dien khoa)")
        self.session = session or requests.Session()
        self.pause = pause
        self._sleep = sleep
        self._now = now
        self._token: Optional[str] = None
        self._exp: float = 0.0
        self.calls = 0
        self.retries = 0

    def token(self, force: bool = False) -> str:
        if not force and self._token and self._now() < self._exp - 90:
            return self._token
        r = None
        for i in range(6):
            try:
                r = self.session.post(config.BASE_URL + "/api/v3/auth/token",
                                      json={"apiKey": self.key, "apiSecret": self.secret}, timeout=30)
                break
            except requests.RequestException as e:
                self.retries += 1
                log.warning("Lay token loi mang (lan %d): %s", i + 1, e)
                if i == 5:
                    raise SSIError("Khong ket noi duoc may chu SSI de lay token sau 6 lan thu: %s" % e)
                self._sleep(min(2 ** (i + 1), 30))
        if r.status_code != 200:
            raise SSIError("Lay token that bai (HTTP %s). Kiem tra key/secret va quyen du lieu." % r.status_code,
                           status=r.status_code)
        j = r.json()
        self._token = j["accessToken"]
        self._exp = float(j.get("expiresAt") or (self._now() + 800))
        log.info("Da lay token moi")
        return self._token

    def get(self, path: str, params: Optional[Dict[str, Any]] = None, attempts: int = 6) -> Any:
        if not path.startswith("/api/v3/data/"):
            raise SSIError("Chi cho phep endpoint du lieu thi truong: %s" % path)
        last = "khong ro"
        for i in range(attempts):
            self._sleep(self.pause)
            self.calls += 1
            try:
                r = self.session.get(config.BASE_URL + path, params=params, timeout=40,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.token()})
            except requests.RequestException as e:
                last = "loi mang: %s" % e
                self.retries += 1
                log.warning("%s %s: %s (thu lai %d)", path, params, last, i + 1)
                self._sleep(min(2 ** i, 30))
                continue
            if r.status_code == 401:
                self.token(force=True)
                last = "401"
                self.retries += 1
                continue
            if r.status_code == 429:
                wait = 2.0
                try:
                    wait = max(wait, int(r.json().get("RetryAfterMs", 2000)) / 1000.0)
                except Exception:
                    pass
                log.warning("429 vuot gioi han tan suat, cho %.1f giay", wait)
                self._sleep(wait)
                last = "429"
                self.retries += 1
                continue
            if r.status_code >= 500:
                last = "HTTP %s" % r.status_code
                self.retries += 1
                log.warning("%s: %s (thu lai %d)", path, last, i + 1)
                self._sleep(min(2 ** i, 30))
                continue
            try:
                js = r.json()
            except ValueError:
                raise SSIError("Phan hoi khong phai JSON (HTTP %s)" % r.status_code, status=r.status_code)
            if r.status_code >= 400:
                code = js.get("code") if isinstance(js, dict) else None
                msg = js.get("msg") if isinstance(js, dict) else str(js)[:200]
                raise SSIError("HTTP %s, code=%s: %s" % (r.status_code, code, msg), code=code, status=r.status_code)
            return js
        log.error("Het so lan thu cho %s (%s)", path, last)
        raise SSIError("Het so lan thu cho %s (%s)" % (path, last))

    @staticmethod
    def rows(js: Any) -> List[Dict[str, Any]]:
        if isinstance(js, list):
            return [x for x in js if isinstance(x, dict)]
        if isinstance(js, dict):
            data = js.get("data")
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict)]
        return []

    def _paged(self, path: str, base: Dict[str, Any], key: str = "tradingDate",
               page_size: int = config.PAGE_SIZE, max_pages: int = 400) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
        eff = page_size
        for page in range(1, max_pages + 1):
            rows = self.rows(self.get(path, dict(base, pageIndex=page, pageSize=page_size)))
            new = [r for r in rows if (r.get("symbol"), r.get(key)) not in seen]
            if not new:
                break
            for r in new:
                seen.add((r.get("symbol"), r.get(key)))
            out.extend(new)
            if len(rows) < eff:
                if page == 1 and len(rows) in self.COMMON_CAPS:
                    eff = len(rows)
                    continue
                break
        return out

    def corporate_actions(self, start: date, end: date, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        d = start
        while d <= end:
            e = min(d + timedelta(days=5), end)
            base = {"from": fmt_d(d), "to": fmt_d(e), "language": "vn"}
            if symbol:
                base["symbol"] = symbol
            for page in range(1, 50):
                rows = self.rows(self.get("/api/v3/data/corporateActions", dict(base, pageIndex=page, pageSize=100)))
                out.extend(rows)
                if len(rows) < 100:
                    break
            d = e + timedelta(days=1)
        return out

    def ohlc_daily(self, symbol: str, start: date, end: date) -> List[Dict[str, Any]]:
        return self._paged("/api/v3/data/ohlc", {
            "symbol": symbol, "timeFrame": "1d",
            "from": fmt_dt(datetime(start.year, start.month, start.day, 0, 0, 0)),
            "to": fmt_dt(datetime(end.year, end.month, end.day, 23, 59, 59))})

    def securities_summary(self, symbol: str, start: date, end: date) -> List[Dict[str, Any]]:
        return self._paged("/api/v3/data/securitiesSummary", {"symbol": symbol, "from": fmt_d(start), "to": fmt_d(end)})

    def securities_by_board(self, board: str = config.BOARD) -> List[Dict[str, Any]]:
        return self._paged("/api/v3/data/securitiesByBoard", {"board": board}, key="symbol")

    def index_summary(self, trading_date: date, board: str = config.BOARD) -> List[Dict[str, Any]]:
        return self.rows(self.get("/api/v3/data/indexSummary", {"tradingDate": fmt_d(trading_date), "board": board}))

    def masterdata(self, start: date, end: date) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for page in range(1, 400):
            rows = self.rows(self.get("/api/v3/data/masterdata", {"from": fmt_d(start), "to": fmt_d(end),
                                                                  "pageIndex": page, "pageSize": config.PAGE_SIZE}))
            if not rows:
                break
            out.extend(rows)
            if len(rows) < config.PAGE_SIZE:
                break
        return out
