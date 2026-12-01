from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

VN = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")
MARKET_CLOSE_DONE = time(15, 5)


def now_vn() -> datetime:
    return datetime.now(VN).replace(tzinfo=None)


def today_vn() -> date:
    return now_vn().date()


def session_closed(now: datetime) -> bool:
    return now.time() >= MARKET_CLOSE_DONE
