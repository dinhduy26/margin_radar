from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

import numpy as np
import pandas as pd

from .. import config
from . import db


def price_unit(prices: pd.Series) -> float:
    med = pd.to_numeric(prices, errors="coerce").median()
    return 1000.0 if pd.notna(med) and med < 1000 else 1.0


def _years(ys) -> str:
    if not ys:
        return "không có"
    ys = sorted(int(y) for y in ys)
    return "%d-%d" % (ys[0], ys[-1]) if ys == list(range(ys[0], ys[-1] + 1)) and len(ys) > 2 else ", ".join(map(str, ys))


IMPACT = {
    "Q1": "Nghiêm trọng: thiếu dữ liệu thì không thể phân tích.",
    "Q2": "Nhỏ: dòng lỗi bị loại, không đi vào mô hình.",
    "Q3": "Trung bình: thanh khoản tính lệch, ảnh hưởng biến Amihud và lọc thanh khoản.",
    "Q4": "Nhỏ: chỉ ảnh hưởng giá hiện tại dùng cho trang ký quỹ.",
    "Q5": "Nhỏ: mất một ít quan sát có nhãn; chủ yếu là mã mỏng không khớp lệnh.",
    "Q6": "Rất nhỏ: biến thị trường của vài ngày được bù bằng trung vị.",
    "Q7": "Trung bình: dự báo dựa trên dữ liệu cũ; dự báo mới không được ghi.",
    "Q8": "Nhỏ: các phiên này không được gán nhãn, tránh dạy mô hình bằng dữ liệu bất thường.",
    "Q9": "Nhỏ: biến mất cân bằng lệnh bị thiếu ở một phần dữ liệu.",
    "Q10": "Không đáng kể: vài dòng mất biến room ngoại.",
    "Q11": "Nghiêm trọng nếu sai: mọi giá trị tiền tệ lệch theo cấp số 1.000.",
    "Q12": "Đáng kể: bớt dữ liệu huấn luyện; mã chuyển từ HNX ít biến động mạnh có thể còn sót. Cần nêu ở mục Hạn chế.",
    "Q13": "Đáng kể: không hiệu chỉnh được thiên lệch sống sót, xác suất có thể thấp hơn thực tế; thứ hạng giữa các mã không đổi. Cần nêu ở mục Hạn chế.",
}


def _row(code, name, status, value, note):
    return {"ma": code, "kiem_tra": name, "trang_thai": status, "so_lieu": value, "xu_ly": note,
            "anh_huong": "Không ảnh hưởng" if status == "PASS" else IMPACT.get(code, "")}


def run_checks(con, today: Optional[date] = None) -> pd.DataFrame:
    out: List[dict] = []
    n_daily = con.execute("SELECT count(*), count(DISTINCT symbol) FROM daily").fetchall()[0]
    n_sum = con.execute("SELECT count(*) FROM summary").fetchall()[0][0]
    n_mkt = con.execute("SELECT count(*) FROM market").fetchall()[0][0]
    out.append(_row("Q1", "Có dữ liệu", "PASS" if n_daily[0] and n_sum and n_mkt else "FAIL",
                    "%d dòng nến ngày / %d mã; %d dòng summary; %d ngày thị trường" % (n_daily[0], n_daily[1], n_sum, n_mkt),
                    "Thiếu bảng nào thì bước phân tích dừng lại và báo lỗi"))
    if not n_daily[0]:
        return pd.DataFrame(out)

    bad = con.execute("""SELECT count(*) FROM daily WHERE close <= 0 OR high < low OR close > high * 1.0001
                         OR close < low * 0.9999 OR volume < 0""").fetchall()[0][0]
    share = bad / n_daily[0]
    out.append(_row("Q2", "Giá/khối lượng hợp lệ (giá > 0, thấp ≤ đóng cửa ≤ cao, KL ≥ 0)",
                    "PASS" if share < 0.001 else "WARN", "%d dòng lỗi (%.3f%%)" % (bad, 100 * share),
                    "Dòng lỗi bị loại khỏi tính biến và nhãn mục tiêu"))

    cmp = db.query(con, """SELECT d.volume, s.total_match, d.close, s.close_raw, d.trade_date
                           FROM daily d JOIN summary s USING (symbol, trade_date)
                           WHERE d.volume > 0 AND s.total_match > 0""")
    if len(cmp):
        ratio = (cmp["volume"] / cmp["total_match"]).median()
        st = "PASS" if 0.98 <= ratio <= 1.02 else "WARN"
        out.append(_row("Q3", "Khớp khối lượng ohlc 1d với securitiesSummary", st, "trung vị tỷ lệ = %.4f" % ratio,
                        "Nếu lệch: dùng total_match của summary cho thanh khoản"))
        recent = cmp[cmp["trade_date"] >= cmp["trade_date"].max() - pd.Timedelta(days=60)]
        rel = (recent["close"] / recent["close_raw"] - 1).abs()
        old = cmp[cmp["trade_date"] <= cmp["trade_date"].min() + pd.Timedelta(days=365)]
        rel_old = (old["close"] / old["close_raw"] - 1).abs()
        adj = bool(len(rel_old) and rel_old.median() > 0.01)
        out.append(_row("Q4", "Giá đóng cửa ohlc và securitiesSummary khớp nhau",
                        "PASS" if (rel.median() if len(rel) else 0) < 0.01 else "WARN",
                        "60 ngày gần nhất lệch trung vị %.4f; năm đầu lệch %.4f → %s" % (
                            rel.median() if len(rel) else float("nan"), rel_old.median() if len(rel_old) else float("nan"),
                            "hai nguồn khác nhau ở quá khứ (một nguồn đã điều chỉnh)" if adj else
                            "hai nguồn trùng nhau cả ở quá khứ (cùng một chuỗi giá)"),
                        "Lợi suất tính từ giá ohlc; giá hiện tại cho ký quỹ lấy từ giá đóng cửa phiên gần nhất"))

    gaps = db.query(con, """WITH m AS (SELECT trade_date FROM market),
        f AS (SELECT symbol, min(trade_date) AS d0, max(trade_date) AS d1, count(*) AS n FROM daily GROUP BY symbol)
        SELECT f.symbol, f.n, (SELECT count(*) FROM m WHERE m.trade_date BETWEEN f.d0 AND f.d1) AS expect FROM f""")
    if len(gaps) and gaps["expect"].sum() > 0:
        miss = 1 - gaps["n"].sum() / max(gaps["expect"].sum(), 1)
        out.append(_row("Q5", "Phiên thiếu so với lịch giao dịch", "PASS" if miss < 0.05 else "WARN",
                        "%.2f%% phiên thiếu (tạm ngừng giao dịch hoặc dữ liệu thiếu)" % (100 * max(miss, 0)),
                        "Ngày thiếu không được nội suy; nhãn của phiên trước ngày thiếu để trống"))

    mkt_missing = con.execute("""SELECT count(*) FROM (SELECT trade_date FROM daily GROUP BY trade_date HAVING count(*) >= 5) t
                                 WHERE trade_date NOT IN (SELECT trade_date FROM market)""").fetchall()[0][0]
    out.append(_row("Q6", "Ngày giao dịch có dữ liệu độ rộng thị trường", "PASS" if mkt_missing == 0 else "WARN",
                    "%d ngày thiếu indexSummary" % mkt_missing, "Biến thị trường của ngày thiếu để trống (NaN)"))

    last = db.last_date(con, "daily")
    today = today or date.today()
    lag = np.busday_count(last, today) if last else 999
    out.append(_row("Q7", "Độ mới của dữ liệu", "PASS" if lag <= 2 else "WARN",
                    "ngày mới nhất %s (trễ %d ngày làm việc)" % (last, lag),
                    "Dashboard hiện cảnh báo dữ liệu cũ; không ghi dự báo nếu dữ liệu chưa cập nhật"))

    jumps = con.execute("""SELECT count(*) FROM (SELECT symbol, trade_date,
            close / lag(close) OVER (PARTITION BY symbol ORDER BY trade_date) - 1 AS r FROM daily) t
            WHERE trade_date >= ? AND abs(r) > ?""", [config.BAND7_FROM, config.HOSE_BAND + 0.005]).fetchall()[0][0]
    out.append(_row("Q8", "Lợi suất vượt biên độ ±7% (từ 2013)", "PASS" if jumps < 0.001 * n_daily[0] else "WARN",
                    "%d phiên" % jumps,
                    "Thường là ngày chào sàn / sau tạm ngừng / điều chỉnh giá: loại khỏi nhãn mục tiêu"))

    pre = con.execute("""WITH r AS (SELECT symbol, trade_date, close / lag(close) OVER w - 1 AS ret,
                date_diff('day', lag(trade_date) OVER w, trade_date) AS gapd, row_number() OVER w AS rn
                FROM daily WINDOW w AS (PARTITION BY symbol ORDER BY trade_date)),
            a AS (SELECT symbol, trade_date, lag(trade_date) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev
                  FROM r WHERE abs(ret) > ? AND gapd <= 7 AND rn > 5),
            la AS (SELECT symbol, max(trade_date) AS d FROM a WHERE date_diff('day', prev, trade_date) <= ? GROUP BY symbol)
            SELECT count(DISTINCT la.symbol), count(*) FROM daily JOIN la USING (symbol) WHERE daily.trade_date <= la.d""",
                      [config.REGIME_JUMP, config.REGIME_WINDOW_DAYS]).fetchall()[0]
    out.append(_row("Q12", "Giai đoạn trước khi lên HOSE (cụm ≥ 2 phiên biến động > 8,5% trong 365 ngày)",
                    "PASS" if pre[1] == 0 else "WARN", "%d mã, %d dòng (%.1f%%)" % (pre[0], pre[1], 100 * pre[1] / n_daily[0]),
                    "Loại khỏi huấn luyện, đánh giá và đo độ phủ (biên độ khác HOSE)"))

    yb = db.query(con, """SELECT year(trade_date) AS y, count(*) AS n,
            count(*) FILTER (WHERE no_change IS NOT NULL AND advance IS NOT NULL AND decline IS NOT NULL) AS full_breadth,
            count(*) FILTER (WHERE floor > 0) AS floor_pos FROM market GROUP BY 1 ORDER BY 1""")
    miss_b = yb[yb["full_breadth"] < 0.8 * yb["n"]]["y"].tolist()
    no_floor = yb[yb["floor_pos"] < 0.3 * yb["n"]]["y"].tolist()
    out.append(_row("Q13", "Độ đầy đủ của độ rộng thị trường theo năm (indexSummary)",
                    "PASS" if not miss_b and not no_floor else "WARN",
                    "năm thiếu số mã tăng/giảm/đứng giá: %s; năm số mã sàn gần như luôn bằng 0: %s" % (
                        _years(miss_b), _years(no_floor)),
                    "Không đo độ phủ ở năm thiếu; không hiệu chỉnh thiên lệch nếu thiếu số mã sàn đáng tin"))

    tb = con.execute("""SELECT avg(CASE WHEN total_buy > 0 AND total_sell > 0 THEN 1 ELSE 0 END) FROM summary""").fetchall()[0][0]
    out.append(_row("Q9", "Có totalBuy/totalSell (biến mất cân bằng lệnh)", "PASS" if (tb or 0) > 0.9 else "WARN",
                    "%.1f%% dòng có dữ liệu" % (100 * (tb or 0)), "Dòng thiếu: biến để trống, mô hình xử lý giá trị thiếu"))

    room = con.execute("""SELECT count(*) FROM summary WHERE remain_room > total_room * 1.0001 AND total_room > 0""").fetchall()[0][0]
    out.append(_row("Q10", "Room ngoại còn lại ≤ tổng room", "PASS" if room == 0 else "WARN", "%d dòng vi phạm" % room,
                    "Dòng vi phạm: biến sử dụng room để trống"))

    px = db.query(con, "SELECT close_raw FROM summary WHERE trade_date >= ?", [last - timedelta(days=30)])
    unit = price_unit(px["close_raw"]) if len(px) else 1.0
    out.append(_row("Q11", "Đơn vị giá", "PASS", "hệ số đổi ra đồng = %g" % unit,
                    "Tự nhận diện; mọi tính toán tiền tệ đổi về đồng"))
    return pd.DataFrame(out)
