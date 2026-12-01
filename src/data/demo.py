from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from . import db
from .transform import event_type

TICKERS = [
    ("FPT", "Công ty Cổ phần FPT", "Phần mềm", 1886, 46300, 587.6, "2010-01-04"),
    ("VIX", "Công ty Cổ phần Chứng khoán VIX", "Môi giới chứng khoán", 2573, 12000, 508.3, "2010-01-04"),
    ("SSI", "Công ty Cổ phần Chứng khoán SSI", "Môi giới chứng khoán", 3003, 19100, 410.6, "2010-01-04"),
    ("VIC", "Tập đoàn Vingroup - Công ty CP", "Bất động sản", 7762, 230000, 409.5, "2010-01-04"),
    ("HPG", "Công ty Cổ phần Tập đoàn Hòa Phát", "Thép và sản phẩm thép", 8443, 20050, 375.6, "2010-01-04"),
    ("SHB", "Ngân hàng Thương mại Cổ phần Sài Gòn – Hà Nội", "Ngân hàng", 4794, 10250, 337.2, "2010-01-04"),
    ("HDB", "Ngân hàng Thương mại Cổ phần Phát Triển Thành phố Hồ Chí Minh", "Ngân hàng", 6507, 21400, 292.8, "2018-01-05"),
    ("VPB", "Ngân hàng Thương mại Cổ phần Việt Nam Thịnh Vượng", "Ngân hàng", 10000, 20450, 291.2, "2017-08-17"),
    ("VHM", "Công ty Cổ phần Vinhomes", "Bất động sản", 8215, 58200, 290.1, "2018-05-17"),
    ("VCB", "Ngân hàng Thương mại Cổ phần Ngoại thương Việt Nam", "Ngân hàng", 8356, 49700, 256.3, "2010-01-04"),
    ("MSN", "Công ty Cổ phần Tập đoàn Masan", "Thực phẩm", 1460, 67700, 253.5, "2010-01-04"),
    ("TCB", "Ngân hàng Thương mại Cổ phần Kỹ thương Việt Nam", "Ngân hàng", 7086, 20350, 250.8, "2018-06-04"),
    ("MBB", "Ngân hàng Thương mại Cổ phần Quân đội", "Ngân hàng", 9263, 18300, 224.4, "2011-11-01"),
    ("CTG", "Ngân hàng Thương mại Cổ phần Công thương Việt Nam", "Ngân hàng", 7767, 29950, 215.3, "2010-01-04"),
    ("GEX", "Công ty Cổ phần Tập đoàn Gelex", "Thiết bị điện", 1308, 18900, 205.2, "2015-10-26"),
    ("VND", "Công ty Cổ phần Chứng khoán VNDIRECT", "Môi giới chứng khoán", 1522, 13600, 191.9, "2010-03-30"),
    ("MWG", "Công ty Cổ phần Đầu tư Thế Giới Di Động", "Phân phối hàng chuyên dụng", 1477, 69700, 185.6, "2014-07-14"),
    ("KDH", "Công ty Cổ phần Đầu tư và Kinh doanh nhà Khang Điền", "Bất động sản", 1245, 14000, 184.6, "2010-02-01"),
    ("BSR", "Công ty Cổ phần - Tổng Công ty Lọc Hoá dầu Việt Nam", "Sản xuất và Khai thác dầu khí", 5007, 23800, 184.6, "2018-03-01"),
    ("STB", "Ngân hàng Thương mại Cổ phần Sài Gòn Tài Lộc", "Ngân hàng", 1885, 68500, 175.7, "2010-01-04"),
    ("VCI", "Công ty Cổ phần Chứng khoán Vietcap", "Môi giới chứng khoán", 1152, 18600, 172.8, "2017-07-07"),
    ("CII", "Công ty Cổ phần Đầu tư Hạ tầng Kỹ thuật Thành phố Hồ Chí Minh", "Xây dựng", 672, 12300, 167.2, "2010-01-04"),
    ("ACB", "Ngân hàng Thương mại Cổ phần Á Châu", "Ngân hàng", 5804, 19600, 159.6, "2010-01-04"),
    ("NVL", "Công ty Cổ phần Tập đoàn Đầu tư Địa ốc No Va", "Bất động sản", 2404, 9890, 158.9, "2016-12-28"),
    ("TPB", "Ngân hàng Thương mại Cổ phần Tiên Phong", "Ngân hàng", 3190, 12200, 153.0, "2018-04-19"),
    ("VNM", "Công ty Cổ phần Sữa Việt Nam", "Thực phẩm", 2090, 54000, 147.3, "2010-01-04"),
    ("GMD", "Công ty Cổ phần Tập đoàn Gemadept", "Kho bãi, hậu cần và bảo dưỡng", 649, 49200, 133.9, "2010-01-04"),
    ("TCH", "Công ty Cổ phần Đầu tư Dịch vụ Tài chính Hoàng Huy", "Bất động sản", 1003, 12600, 133.7, "2016-10-05"),
    ("MSB", "Ngân hàng Thương mại Cổ phần Hàng Hải Việt Nam", "Ngân hàng", 3744, 16150, 133.5, "2020-12-23"),
    ("VJC", "Công ty Cổ phần Hàng không Vietjet", "Dịch vụ hàng không", 769, 135000, 131.2, "2017-02-28"),
    ("DXG", "Công ty Cổ phần Bluemarq Group", "Bất động sản", 1270, 10400, 129.7, "2010-01-04"),
    ("BID", "Ngân hàng Thương mại Cổ phần Đầu tư và Phát triển Việt Nam", "Ngân hàng", 7778, 30200, 128.0, "2014-01-24"),
    ("POW", "Tổng Công ty Điện lực Dầu khí Việt Nam - CTCP", "Sản xuất & Phân phối Điện", 3068, 13300, 118.0, "2018-03-06"),
    ("PNJ", "Công ty Cổ phần Vàng bạc Đá quý Phú Nhuận", "Hàng cá nhân", 512, 12350, 114.5, "2010-01-04"),
    ("VSC", "Công ty Cổ phần Container Việt Nam", "Kho bãi, hậu cần và bảo dưỡng", 374, 12200, 108.6, "2010-01-04"),
    ("HCM", "Công ty Cổ phần Chứng khoán Thành phố Hồ Chí Minh", "Môi giới chứng khoán", 1373, 22250, 93.9, "2010-01-04"),
    ("VPI", "Công ty Cổ phần Phát triển Bất động sản Văn Phú", "Bất động sản", 387, 56200, 92.5, "2017-11-28"),
    ("VRE", "Công ty Cổ phần Vincom Retail", "Bất động sản", 2329, 23950, 78.9, "2017-11-06"),
    ("NKG", "Công ty Cổ phần Thép Nam Kim", "Thép và sản phẩm thép", 492, 11350, 77.5, "2011-01-14"),
    ("PVT", "Tổng Công ty Cổ phần Vận tải Dầu khí", "Vận tải Thủy", 517, 18600, 77.3, "2010-01-04"),
    ("TCX", "Công ty Cổ phần Chứng khoán Kỹ Thương", "Môi giới chứng khoán", 3329, 26950, 76.9, "2025-10-21"),
    ("LPB", "Ngân hàng Thương mại Cổ phần Lộc Phát Việt Nam", "Ngân hàng", 2987, 34450, 74.0, "2017-10-05"),
    ("PVD", "Tổng Công ty Cổ phần Khoan và Dịch vụ khoan Dầu khí", "Thiết bị và Dịch vụ Dầu khí", 928, 17200, 69.8, "2010-01-04"),
    ("VCG", "Tổng Công ty Cổ phần Xuất nhập khẩu và Xây dựng Việt Nam", "Xây dựng", 698, 13750, 67.3, "2010-01-04"),
    ("DIG", "Tổng Công ty Cổ phần Đầu tư Phát triển Xây dựng", "Bất động sản", 844, 9360, 64.0, "2010-01-04"),
    ("GEE", "Công ty Cổ phần Công nghiệp Gelex", "Thiết bị điện", 640, 58700, 63.5, "2022-03-08"),
    ("VIB", "Ngân hàng Thương mại Cổ phần Quốc tế Việt Nam", "Ngân hàng", 3735, 13250, 63.1, "2017-01-09"),
    ("VCK", "Công ty Cổ phần Chứng Khoán VPS", "Môi giới chứng khoán", 2435, 24850, 61.8, "2025-12-16"),
    ("PDR", "Công ty Cổ phần Phát triển Bất động sản Phát Đạt", "Bất động sản", 998, 10900, 61.1, "2010-07-30"),
    ("CTD", "Công ty Cổ phần Xây dựng Coteccons", "Xây dựng", 114, 68500, 60.8, "2010-01-20"),
    ("CTS", "Công ty Cổ phần Chứng khoán Vietinbank", "Môi giới chứng khoán", 272, 21750, 57.8, "2010-01-04"),
    ("VPL", "Công ty Cổ phần Vinpearl", "Dịch vụ giải trí", 1793, 95300, 57.2, "2010-01-04"),
    ("GAS", "Tổng Công ty Khí Việt Nam - Công ty Cổ phần", "Phân phối xăng dầu & khí đốt", 2413, 71600, 55.7, "2012-05-21"),
    ("PLX", "Tập đoàn Xăng dầu Việt Nam", "Sản xuất và Khai thác dầu khí", 1294, 30750, 53.8, "2017-04-21"),
    ("DCM", "Công ty Cổ phần - Tổng Công ty Phân bón Dầu Khí Cà Mau", "Sản phẩm hóa dầu, Nông dược & Hóa chất khác", 529, 30350, 50.5, "2015-03-31"),
    ("EIB", "Ngân hàng Thương mại Cổ phần Xuất nhập khẩu Việt Nam", "Ngân hàng", 1869, 15050, 49.7, "2010-01-04"),
    ("FRT", "Công ty Cổ phần Bán lẻ Kỹ thuật số FPT", "Phân phối hàng chuyên dụng", 179, 148000, 49.3, "2018-04-26"),
    ("BAF", "Công ty Cổ phần Nông nghiệp BAF Việt Nam", "Nuôi trồng nông & hải sản", 365, 30900, 48.7, "2021-12-03"),
    ("NLG", "Công ty Cổ phần Đầu tư Nam Long", "Bất động sản", 485, 22100, 45.7, "2013-04-08"),
    ("HDC", "Công ty Cổ phần Phát triển Nhà Bà Rịa Vũng Tàu", "Bất động sản", 230, 10850, 44.7, "2010-01-04"),
    ("MCH", "Công ty Cổ phần Hàng Tiêu Dùng MaSan", "Thực phẩm", 1307, 131000, 44.7, "2017-01-05"),
    ("ORS", "Công ty Cổ phần Chứng khoán Tiên Phong", "Môi giới chứng khoán", 624, 13200, 41.3, "2010-07-12"),
    ("BVH", "Tập đoàn Bảo Việt", "Bảo hiểm nhân thọ", 742, 58500, 40.3, "2010-01-04"),
    ("REE", "Công ty Cổ phần Cơ điện Lạnh", "Sản xuất & Phân phối Điện", 623, 44900, 39.2, "2010-01-04"),
    ("DGW", "Công ty Cổ phần Thế Giới Số", "Phân phối hàng chuyên dụng", 224, 37900, 39.0, "2015-08-03"),
    ("DBC", "Công ty Cổ phần Tập đoàn Dabaco Việt Nam", "Nuôi trồng nông & hải sản", 431, 16400, 37.3, "2010-01-04"),
    ("HDG", "Công ty Cổ phần Tập đoàn Hà Đô", "Sản xuất & Phân phối Điện", 407, 15650, 36.1, "2010-02-02"),
    ("NAB", "Ngân hàng Thương mại Cổ phần Nam Á", "Ngân hàng", 2159, 12600, 34.8, "2020-10-09"),
    ("HSG", "Công ty Cổ phần Tập đoàn Hoa Sen", "Thép và sản phẩm thép", 807, 10050, 34.4, "2010-01-04"),
    ("SSB", "Ngân hàng Thương mại Cổ phần Đông Nam Á", "Ngân hàng", 3429, 15200, 33.9, "2021-03-24"),
    ("GEL", "Công ty Cổ phần Hạ tầng GELEX", "Vật liệu xây dựng & Nội thất", 890, 23500, 32.7, "2026-02-06"),
    ("GVR", "Tập đoàn Công nghiệp Cao su Việt Nam - Công ty Cổ phần", "Nhựa, cao su & sợi", 4000, 27500, 32.5, "2018-03-21"),
    ("DPM", "Tổng Công ty Phân bón và Hóa chất Dầu khí - Công ty Cổ phần", "Sản phẩm hóa dầu, Nông dược & Hóa chất khác", 680, 17950, 32.3, "2010-01-04"),
    ("HAG", "Công ty Cổ phần Hoàng Anh Gia Lai", "Nuôi trồng nông & hải sản", 1267, 13850, 31.9, "2010-01-04"),
    ("HVN", "Tổng Công ty Hàng không Việt Nam - CTCP", "Dịch vụ hàng không", 3111, 22350, 31.8, "2017-01-03"),
    ("KOS", "Công ty Cổ phần KOSY", "Bất động sản", 216, 2540, 31.5, "2017-12-08"),
    ("HHV", "Công ty Cổ phần Đầu tư Hạ tầng Giao thông Đèo Cả", "Xây dựng", 575, 9000, 30.2, "2015-12-21"),
    ("HHP", "Công ty Cổ phần HHP Global", "Sản xuất giấy", 92, 9300, 29.1, "2018-08-08"),
    ("KBC", "Tổng Công ty Phát triển Đô thị Kinh Bắc - CTCP", "Bất động sản", 942, 26150, 28.5, "2010-01-04"),
    ("SAB", "Tổng Công ty Cổ phần Bia - Rượu - Nước Giải khát Sài Gòn", "Sản xuất bia", 1283, 44900, 26.5, "2016-12-06"),
    ("DPG", "Công ty Cổ phần Tập đoàn Đạt Phương", "Xây dựng", 119, 30100, 24.1, "2017-01-12"),
    ("SBT", "Công ty Cổ phần Thành Thành Công - Biên Hòa", "Thực phẩm", 935, 21300, 23.5, "2010-01-04"),
    ("KHG", "Công ty Cổ phần Tập đoàn Khải Hoàn Land", "Bất động sản", 449, 4340, 22.9, "2021-07-19"),
    ("BSI", "Công ty Cổ phần Chứng khoán BIDV", "Môi giới chứng khoán", 270, 25500, 20.1, "2011-07-19"),
    ("MZG", "Công ty Cổ Phần Miza", "Sản xuất giấy", 128, 9790, 19.6, "2024-11-12"),
    ("VTP", "Tổng Công ty Cổ phần Bưu chính Viettel", "Chuyển phát nhanh", 202, 40650, 18.2, "2018-11-23"),
    ("FTS", "Công ty Cổ phần Chứng khoán FPT", "Môi giới chứng khoán", 381, 17700, 18.0, "2017-01-13"),
    ("SZC", "Công ty Cổ phần Sonadezi Châu Đức", "Bất động sản", 180, 18150, 17.9, "2019-01-15"),
    ("OCB", "Ngân hàng Thương mại Cổ phần Phương Đông", "Ngân hàng", 3063, 10550, 16.3, "2021-01-28"),
    ("NAF", "Công ty Cổ phần Nafoods Group", "Đồ uống & giải khát", 61, 50800, 15.8, "2015-10-07"),
]

DELISTED = [
    ("HVG", "Công ty Cổ phần Hùng Vương", "Nuôi trồng nông & hải sản", 227, 6.0, "2010-01-04", "2019-09-16"),
    ("KSA", "Công ty Cổ phần Công nghiệp Khoáng sản Bình Thuận", "Khai khoáng", 132, 1.5, "2010-01-04", "2020-08-24"),
    ("VHG", "Công ty Cổ phần Đầu tư Cao su Quảng Nam", "Bất động sản", 105, 1.5, "2010-01-04", "2020-08-24"),
    ("DLG", "Công ty Cổ phần Tập đoàn Đức Long Gia Lai", "Xây dựng", 299, 3.0, "2010-01-04", "2023-03-20"),
    ("FLC", "Công ty Cổ phần Tập đoàn FLC", "Bất động sản", 710, 6.0, "2011-10-06", "2023-08-24"),
    ("ROS", "Công ty Cổ phần Xây dựng FLC Faros", "Xây dựng", 567, 5.0, "2016-07-25", "2023-08-24"),
    ("HAI", "Công ty Cổ phần Nông dược H.A.I", "Sản phẩm hóa dầu, Nông dược & Hóa chất khác", 201, 3.0, "2010-01-04", "2023-08-24"),
    ("AMD", "Công ty Cổ phần Đầu tư và Khoáng sản FLC Stone", "Khai khoáng", 163, 3.0, "2015-08-18", "2023-08-24"),
]

GROUPS = {
    "Ngân hàng": ("Ngân hàng", 1.05, 0.9),
    "Môi giới chứng khoán": ("Chứng khoán", 1.55, 1.4),
    "Bất động sản": ("Bất động sản", 1.30, 1.3),
    "Xây dựng": ("Bất động sản", 1.25, 1.2),
    "Tư Vấn, Định giá, Môi giới Bất động sản": ("Bất động sản", 1.30, 1.3),
    "Thép và sản phẩm thép": ("Vật liệu", 1.25, 1.1),
    "Vật liệu xây dựng & Nội thất": ("Vật liệu", 1.10, 1.0),
    "Nhựa, cao su & sợi": ("Vật liệu", 0.95, 1.0),
    "Sản phẩm hóa dầu, Nông dược & Hóa chất khác": ("Vật liệu", 1.00, 1.0),
    "Khai khoáng": ("Vật liệu", 1.20, 1.2),
    "Sản xuất giấy": ("Vật liệu", 0.95, 1.0),
    "Sản xuất và Khai thác dầu khí": ("Năng lượng", 1.05, 1.0),
    "Thiết bị và Dịch vụ Dầu khí": ("Năng lượng", 1.15, 1.1),
    "Phân phối xăng dầu & khí đốt": ("Năng lượng", 0.90, 0.9),
    "Sản xuất & Phân phối Điện": ("Tiện ích", 0.70, 0.7),
    "Nước": ("Tiện ích", 0.60, 0.6),
    "Thiết bị điện": ("Công nghiệp", 1.20, 1.1),
    "Phần mềm": ("Công nghệ", 0.90, 0.8),
    "Dịch vụ Máy tính": ("Công nghệ", 0.90, 0.9),
    "Thiết bị viễn thông": ("Công nghệ", 0.95, 0.9),
    "Nuôi trồng nông & hải sản": ("Nông nghiệp", 1.10, 1.1),
}
GROUP_DEFAULT = ("Tiêu dùng và dịch vụ", 0.85, 0.9)
EPISODES = [("2015-08-12", "2015-09-30", 0.0040, 1.7), ("2016-01-04", "2016-01-21", 0.0045, 1.6),
            ("2018-04-10", "2018-07-11", 0.0042, 1.9), ("2020-01-22", "2020-03-24", 0.0070, 2.6),
            ("2021-01-19", "2021-01-29", 0.0060, 2.2), ("2022-04-05", "2022-11-15", 0.0030, 1.8),
            ("2024-04-15", "2024-04-22", 0.0060, 1.8), ("2025-03-17", "2025-04-09", 0.0080, 2.4)]
BULL = [("2017-01-03", "2018-04-09", 0.0011), ("2020-03-25", "2021-12-31", 0.0013), ("2025-04-10", "2025-10-31", 0.0010)]
VN30 = {"ACB", "BID", "CTG", "FPT", "GAS", "HDB", "HPG", "LPB", "MBB", "MSN", "MWG", "PLX", "SAB", "SHB", "SSB", "SSI",
        "STB", "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE", "GVR", "BCM", "POW"}
FUT_FROM = "2025-03-12"
PROP_FROM = "2023-06-01"
NO_CHANGE_FROM = "2018-01-01"
FLOOR_FROM = "2025-01-01"
COLS = {
    "daily": ["symbol", "trade_date", "open", "high", "low", "close", "volume", "value"],
    "summary": ["symbol", "trade_date", "close_raw", "total_match", "total_match_value", "total_buy", "total_sell",
                "total_trade_buy", "total_trade_sell", "foreign_buy_vol", "foreign_buy_val", "foreign_sell_vol",
                "foreign_sell_val", "remain_room", "total_room", "deal_vol", "deal_val"],
    "market": ["trade_date", "index_value", "index_change_pct", "total_match_value", "advance", "decline", "no_change",
               "ceiling", "floor", "foreign_buy_val", "foreign_sell_val", "foreign_net_val", "prop_buy_val", "prop_sell_val"],
}


def _mask(days, s, e):
    m = np.zeros(len(days), bool)
    m[days.searchsorted(pd.Timestamp(s)):days.searchsorted(pd.Timestamp(e), side="right")] = True
    return m


def _liquidity_cycle(days):
    yrs = np.asarray((days - pd.Timestamp(2026, 1, 1)).days, dtype=float) / 365.25
    cyc = np.exp(0.16 * yrs)
    for s, e, k in (("2021-01-01", "2022-03-31", 1.6), ("2025-06-01", "2026-12-31", 1.15)):
        cyc[_mask(days, s, e)] *= k
    return np.clip(cyc, 0.08, None)


def _universe(n_live, n_dead):
    rows = [(s, nm, sec, ls * 1e6, px, adv * 1e9, pd.Timestamp(f), pd.NaT) for s, nm, sec, ls, px, adv, f in TICKERS[:n_live]]
    rows += [(s, nm, sec, ls * 1e6, np.nan, adv * 1e9, pd.Timestamp(f), pd.Timestamp(e)) for s, nm, sec, ls, adv, f, e in DELISTED[:n_dead]]
    return pd.DataFrame(rows, columns=["symbol", "name", "sector", "listed", "ref_price", "adv", "first", "death"])


def _capped(cap, limit=0.08):
    w = cap / cap.sum() if cap.sum() > 0 else cap
    for _ in range(20):
        over = w > limit
        if not over.any():
            break
        spare = (w[over] - limit).sum()
        w[over] = limit
        rest = (~over) & (w > 0)
        w[rest] += spare * w[rest] / w[rest].sum()
    return w


def _vnd(x):
    return "{:,}".format(int(x)).replace(",", ".")


def _corp_actions(u, days, px, rng):
    out = []
    last = len(days) - 1
    for i, r in u.iterrows():
        if pd.notna(r["death"]):
            continue
        pays, stock = rng.random() < 0.75, rng.random() < 0.35
        for y in range(days[0].year, days[-1].year + 1):
            agm = days.searchsorted(pd.Timestamp(y, 4, 1) + pd.Timedelta(days=int(rng.integers(0, 25))))
            if agm <= last and days[agm] >= r["first"]:
                out.append((r["symbol"], "Đại hội đồng cổ đông thường niên năm %d" % y, days[agm], days[min(agm + 1, last)], None, np.nan))
            if pays:
                k = days.searchsorted(pd.Timestamp(y, 6, 1) + pd.Timedelta(days=int(rng.integers(0, 110))))
                if 0 < k <= last and days[k] >= r["first"]:
                    p = px[k - 1, i] * 1000
                    div = max(100, int(min(rng.choice([500, 700, 800, 1000, 1200, 1500, 2000, 3000]), 0.06 * p) // 100 * 100))
                    out.append((r["symbol"], "Trả cổ tức năm %d bằng tiền, %s đồng/CP" % (y - 1, _vnd(div)), days[k],
                                days[min(k + 1, last)], days[min(k + 15, last)], 1 - div / p if p > div else np.nan))
            if stock and rng.random() < 0.5:
                k = days.searchsorted(pd.Timestamp(y, 7, 1) + pd.Timedelta(days=int(rng.integers(0, 120))))
                if 0 < k <= last and days[k] >= r["first"]:
                    pct = int(rng.choice([5, 10, 15, 20, 30]))
                    out.append((r["symbol"], "Trả cổ tức năm %d bằng cổ phiếu, tỷ lệ 100:%d" % (y - 1, pct), days[k],
                                days[min(k + 1, last)], days[min(k + 25, last)], 100 / (100 + pct)))
    return out


def _upcoming(u, last_px, end, rng):
    fut = pd.bdate_range(pd.Timestamp(end) + pd.Timedelta(days=1), periods=config.CORP_ACTION_DAYS_AHEAD)
    alive = u[u["death"].isna()]["symbol"].tolist()
    pick = [s for s in ("FPT", "HPG", "MWG", "VNM", "SSI", "DGC", "REE", "PNJ") if s in alive]
    pick += [s for s in rng.choice(alive, size=min(6, len(alive)), replace=False) if s not in pick]
    out = []
    for j, s in enumerate(pick):
        ex = fut[min(1 + 2 * j, len(fut) - 1)]
        rec, iss = ex + pd.offsets.BDay(1), ex + pd.offsets.BDay(18)
        p = last_px.get(s, np.nan) * 1000
        if j % 3 == 1:
            pct = int(rng.choice([10, 15, 20]))
            out.append((s, "Thưởng cổ phiếu, tỷ lệ 100:%d" % pct, ex, rec, iss, 100 / (100 + pct)))
        elif j % 3 == 2:
            out.append((s, "Lấy ý kiến cổ đông bằng văn bản năm %d" % ex.year, ex, rec, None, np.nan))
        else:
            div = max(100, int(min(rng.choice([1000, 1500, 2000, 2500]), 0.05 * p) // 100 * 100)) if p == p else 1000
            out.append((s, "Trả cổ tức đợt 1 năm %d bằng tiền, %s đồng/CP" % (ex.year, _vnd(div)), ex, rec, iss,
                        1 - div / p if p == p and p > div else np.nan))
    return out


def generate(end: Optional[date] = None, start: date = date(2012, 1, 2), n_live: int = 90, n_dead: int = 8,
             seed: int = 7, imb_effect: float = 2.0) -> dict:
    rng = np.random.default_rng(seed)
    end = end or date.today()
    days = pd.bdate_range(start, end)
    u = _universe(min(n_live, len(TICKERS)), min(n_dead, len(DELISTED)))
    T, N = len(days), len(u)
    syms = u["symbol"].tolist()
    groups = [GROUPS.get(s, GROUP_DEFAULT) for s in u["sector"]]
    names = sorted({g[0] for g in groups})
    gidx = np.array([names.index(g[0]) for g in groups])
    G = len(names)
    beta = np.array([g[1] for g in groups]) * rng.uniform(0.85, 1.15, N)
    vmult = np.array([g[2] for g in groups])
    dead = u["death"].notna().to_numpy()
    first_i = days.searchsorted(u["first"].to_numpy())
    death_i = np.array([days.searchsorted(d) if pd.notna(d) else T for d in u["death"]])
    band = np.where(days < pd.Timestamp(config.BAND7_FROM), 0.05, 0.07)
    stress, volk, bull = np.zeros(T), np.ones(T), np.zeros(T)
    for s, e, dr, vk in EPISODES:
        m = _mask(days, s, e)
        stress[m], volk[m] = dr, vk
    for s, e, dr in BULL:
        bull[_mask(days, s, e)] = dr
    liq = _liquidity_cycle(days)
    adv = u["adv"].to_numpy()
    tier = np.where(adv > 1.5e11, 0, np.where(adv > 4e10, 1, 2))
    frgn_own = np.clip(rng.beta(2, 5, N) + np.where(tier == 0, 0.12, 0.0), 0.02, 0.49)
    listed = u["listed"].to_numpy()

    a_m, b_m, a_g, b_g, a_i, b_i = 0.08, 0.90, 0.06, 0.92, 0.07, 0.90
    s2m, s2g = 0.011 ** 2, np.full(G, 0.007 ** 2)
    s2i = (rng.uniform(0.010, 0.020, N) * np.where(tier == 2, 1.3, 1.0)) ** 2
    w_m, w_g, w_i = s2m * (1 - a_m - b_m), s2g * (1 - a_g - b_g), s2i * (1 - a_i - b_i)
    rm_prev, rg_prev, ri_prev = 0.0, np.zeros(G), np.zeros(N)
    imb, fnet, usd = np.zeros(N), np.zeros(N), 0.0
    R, IMB, VK, FF, RM = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N)), np.zeros(T)
    for t in range(T):
        s2m = w_m + a_m * rm_prev ** 2 + b_m * s2m
        s2g = w_g + a_g * rg_prev ** 2 + b_g * s2g
        s2i = w_i + a_i * ri_prev ** 2 + b_i * s2i
        usd = 0.97 * usd + 0.003 * rng.standard_normal() + 0.002 * (stress[t] > 0)
        em = np.sqrt(s2m) * rng.standard_normal()
        rm = em * volk[t] - stress[t] + bull[t] + 0.0002
        rg = np.sqrt(s2g) * rng.standard_normal(G)
        sig_i = np.sqrt(s2i) * vmult
        logit = (-6.2 + imb_effect * (-imb / 0.25) + 45 * (np.minimum(sig_i, 0.04) - 0.018) + 0.5 * dead + 120 * stress[t]
                 + 0.6 * (tier == 2) - 20 * fnet - 25 * np.minimum(rg[gidx], 0))
        crash = rng.random(N) < 1 / (1 + np.exp(-logit))
        ri = np.where(dead, 0.0005, 0.0015) + sig_i * rng.standard_normal(N)
        ri = np.where(crash, -rng.uniform(0.05, 0.08, N) - beta * rm, ri)
        r = np.clip(beta * rm + 0.8 * rg[gidx] + ri, -band[t], band[t])
        r = np.where(t >= first_i, r, 0.0)
        floor_, ceil_ = r <= -band[t] + 0.001, r >= band[t] - 0.001
        VK[t] = np.exp(0.35 * np.abs(r) / 0.02 + 0.3 * rng.standard_normal(N)) * np.where(floor_, 0.25, np.where(ceil_, 0.6, 1.0))
        imb = np.clip(0.3 * imb + 0.25 * rng.standard_normal(N) + 2.0 * np.minimum(r, 0), -0.95, 0.95)
        flow = frgn_own * (0.6 * rm / 0.01 + 0.4 * rng.standard_normal(N) - 8 * usd)
        fnet = 0.8 * fnet + 0.02 * np.clip(flow, -1, 1)
        R[t], IMB[t], FF[t], RM[t] = r, imb, flow, rm
        rm_prev, rg_prev, ri_prev = em, rg, np.clip(ri, -0.035, 0.035)

    cum = np.cumsum(np.log1p(R), axis=0)
    px_end = u["ref_price"].to_numpy() / 1000
    anchor = np.where(dead, rng.uniform(8.0, 25.0, N), px_end)
    at = np.where(dead, np.minimum(first_i, T - 1), T - 1)
    PX = anchor * np.exp(cum - cum[at, np.arange(N)])
    VOL = np.round(adv / (anchor * 1000) * VK * (liq / liq[-1])[:, None] / 100) * 100
    VAL = VOL * PX * 1000
    part = np.clip(frgn_own * 0.5, 0.01, 0.4)
    FB = VOL * part * np.clip(0.5 + 0.5 * np.tanh(FF), 0.02, 0.98)
    FS = VOL * part * np.clip(0.5 - 0.5 * np.tanh(FF), 0.02, 0.98)
    room_total = listed * 0.49
    room = np.clip(frgn_own / 0.49 + np.cumsum((FB - FS) / room_total, axis=0), 0, 1)

    size_w = listed * anchor
    D, S, M, IX = [], [], [], []
    vn, v30, basis = 430.0, 500.0, 0.0
    in30 = np.array([s in VN30 for s in syms])
    fut_from, prop_from = days.searchsorted(pd.Timestamp(FUT_FROM)), days.searchsorted(pd.Timestamp(PROP_FROM))
    nc_from, fl_from = days.searchsorted(pd.Timestamp(NO_CHANGE_FROM)), days.searchsorted(pd.Timestamp(FLOOR_FROM))
    for t, day in enumerate(days):
        d = day.date()
        alive = (t >= first_i) & (t < death_i)
        cap = _capped(size_w * alive)
        if cap.sum() > 0:
            vn *= 1 + float((cap / cap.sum() * R[t]).sum())
        c30 = cap * in30
        if c30.sum() > 0:
            v30 *= 1 + float((c30 / c30.sum() * R[t]).sum())
        p, r, v = PX[t], R[t], VOL[t]
        orders = v * rng.uniform(1.5, 3.0, N)
        tb, ts = orders * (1 + IMB[t]) / 2, orders * (1 - IMB[t]) / 2
        prev = p / (1 + r)
        hi = np.maximum(p * (1 + np.abs(rng.normal(0, 0.008, N))), np.maximum(p, prev))
        lo = np.minimum(p, prev) * (1 - np.abs(rng.normal(0, 0.008, N)))
        op = np.clip(prev * (1 + rng.normal(0, 0.004, N)), lo, hi)
        for i in np.where(alive & ~dead)[0]:
            D.append((syms[i], d, op[i], hi[i], lo[i], p[i], v[i], VAL[t, i]))
            S.append((syms[i], d, p[i], v[i], VAL[t, i], tb[i], ts[i], tb[i] * p[i] * 1000, ts[i] * p[i] * 1000,
                      FB[t, i], FB[t, i] * p[i] * 1000, FS[t, i], FS[t, i] * p[i] * 1000, room_total[i] * (1 - room[t, i]),
                      room_total[i], 0.0, 0.0))
        ra = r[alive]
        tv = float(VAL[t][alive].sum())
        fbv, fsv = float((FB[t] * p * 1000)[alive].sum()), float((FS[t] * p * 1000)[alive].sum())
        if t >= prop_from:
            pnet = tv * (0.02 * np.tanh(RM[t] / 0.01) + 0.01 * rng.standard_normal())
            pb, ps = tv * 0.04 + max(pnet, 0.0), tv * 0.04 + max(-pnet, 0.0)
        else:
            pb = ps = 0.0
        unch = int((np.abs(ra) <= 0.0005).sum())
        M.append((d, vn, 100 * float((cap / cap.sum() * r).sum()) if cap.sum() > 0 else 0.0, tv, int((ra > 0.0005).sum()),
                  int((ra < -0.0005).sum()), unch if t >= nc_from else 0, int((ra >= band[t] - 0.001).sum()),
                  int((ra <= -band[t] + 0.001).sum()) if t >= fl_from else 0, fbv, fsv,
                  fbv - fsv if t >= prop_from else 0.0, pb, ps))
        IX.append(("VN30", d, v30 / (1 + float((c30 / c30.sum() * r).sum()) if c30.sum() > 0 else 1), v30 * 1.006, v30 * 0.994, v30,
                   float(v[in30 & alive].sum()), float(VAL[t][in30 & alive].sum())))
        basis = 0.85 * basis + 0.0025 * rng.standard_normal() + 0.15 * (-0.004 + 0.4 * RM[t])
        if t >= fut_from:
            f = v30 * (1 + basis)
            q = float(rng.integers(150000, 400000))
            IX.append(("VN30F1M", d, f * (1 + rng.normal(0, 0.004)), f * 1.008, f * 0.992, f, q, q * f * 100000))

    daily = pd.DataFrame(D, columns=COLS["daily"])
    summary = pd.DataFrame(S, columns=COLS["summary"])
    market = pd.DataFrame(M, columns=COLS["market"])
    index_daily = pd.DataFrame(IX, columns=COLS["daily"])
    lu = u[~dead]
    sec = pd.DataFrame({"symbol": lu["symbol"], "board": "HOSE", "name": lu["name"], "icb_code": "0",
                        "icb_name": lu["sector"], "listed_share": lu["listed"], "as_of": end})
    last = daily[daily["trade_date"] == daily["trade_date"].max()]
    ref = last["close"] * 1000
    lim = pd.DataFrame({"symbol": last["symbol"], "trade_date": last["trade_date"], "ref_price": ref,
                        "ceiling": np.floor(ref * 1.07 / 50) * 50, "floor": np.ceil(ref * 0.93 / 50) * 50})
    ca = _corp_actions(u, days, PX, rng) + _upcoming(u, dict(zip(last["symbol"], last["close"])), end, rng)
    corp = pd.DataFrame(ca, columns=["symbol", "event_title", "exright_date", "record_date", "issue_date", "ratio"])
    for c in ("exright_date", "record_date", "issue_date"):
        corp[c] = pd.to_datetime(corp[c]).dt.date
        corp[c] = corp[c].astype(object).where(corp[c].notna(), None)
    corp["exchange"] = "HOSE"
    corp["event_type"] = corp["event_title"].map(event_type)
    corp["fetched_at"] = pd.Timestamp(end)
    corp = corp.drop_duplicates(["symbol", "event_title"], keep="last").reset_index(drop=True)
    return {"daily": daily, "summary": summary, "market": market, "securities": sec, "limits": lim,
            "index_daily": index_daily, "corp_actions": corp, "dead": u.loc[dead, "symbol"].tolist()}


TABLES = ("daily", "summary", "market", "securities", "limits", "index_daily", "corp_actions")


def build(path=None, end: Optional[date] = None, **kw) -> dict:
    data = generate(end=end, **kw)
    p = path or config.DEMO_DB_PATH
    if str(p) != ":memory:" and Path(p).exists():
        Path(p).unlink()
    con = db.connect(p)
    try:
        for t in TABLES:
            db.upsert(con, t, data[t])
        db.set_meta(con, "is_demo", "1")
        db.set_meta(con, "last_update", str(data["daily"]["trade_date"].max()))
    finally:
        con.close()
    return {k: (len(v) if hasattr(v, "__len__") else v) for k, v in data.items()}
