# Dữ liệu SSI FastConnect V3 và từ điển dữ liệu

## Endpoint sử dụng (chỉ dữ liệu thị trường)

| Nhóm | Endpoint | Tham số | Tần suất gọi | Dùng để |
|---|---|---|---|---|
| Danh mục mã | `GET /api/v3/data/securitiesByBoard` | `board=HOSE` | 1 lần / lần cập nhật | Danh sách cổ phiếu, ngành ICB |
| Nến | `GET /api/v3/data/ohlc` | `symbol`, `timeFrame=1d`, `from`/`to` dạng `yyyy/MM/dd HH:mm:ss` | 1 lượt (nhiều trang) / mã | Giá đã điều chỉnh, lợi suất |
| Tổng hợp mã | `GET /api/v3/data/securitiesSummary` | `symbol`, `from`/`to` dạng `yyyy/MM/dd` | 1 lượt / mã | Lệnh mua/bán, khối ngoại, room, giá chưa điều chỉnh |
| Tổng hợp sàn | `GET /api/v3/data/indexSummary` | `tradingDate`, `board=HOSE` | 1 lần / ngày giao dịch | Độ rộng, số mã sàn, VN-Index |
| Trần/sàn | `GET /api/v3/data/masterdata` | `from`/`to` | 1 lần / lần cập nhật (7 ngày) | Giá trần/sàn chính thức |
| Chỉ số, phái sinh | `GET /api/v3/data/ohlc` | `symbol=VN30` / `VN30F1M`, `timeFrame=1d` | 2 lượt / lần cập nhật | Chênh lệch giá phái sinh so với cơ sở |
| Sự kiện quyền | `GET /api/v3/data/corporateActions` | `from`/`to` tối đa 5 ngày mỗi lần, `pageSize` ≤ 100 | 6 lượt / lần cập nhật (30 ngày) | Lịch giao dịch không hưởng quyền, hệ số điều chỉnh giá |
| FRED (tùy chọn) | `GET api.stlouisfed.org/fred/series/observations` | `series_id=VIXCLS`, `DTWEXBGS` | 2 lượt / lần cập nhật, chỉ khi có `FRED_API_KEY` | Bối cảnh quốc tế cho nhiệt kế |
| Xác thực | `POST /api/v3/auth/token` | khóa trong `.env` | ~15 phút / lần | Token Bearer |

Giới hạn tần suất: nghỉ 0,12 giây giữa hai yêu cầu; khi nhận 429 chờ theo `RetryAfterMs` (tối thiểu 2 giây).

### Đặc điểm đã đo thực tế (26/11 - 01/12/2026, các script trong `tools/`)

- Nến ngày và `securitiesSummary` có từ 2006 - 2009 tùy mã (FPT từ 13/12/2006, VNM từ 19/01/2006).
- `totalBuy`/`totalSell`, khối ngoại, room có đầy đủ từ năm đầu tiên.
- `indexSummary` (HOSE): số mã tăng/giảm có từ 2009, số mã đứng giá đầy đủ từ 2018; số mã giảm sàn (`totalFloorStock`) gần như
  luôn bằng 0 trước 2025; khối ngoại toàn sàn bằng 0 trước giữa 2023 (sản phẩm cộng dồn từ `securitiesSummary` của từng mã);
  tự doanh có từ giữa 2023 (đầy đủ từ 2024).
- `ohlc` với `symbol=VN30` trả lịch sử dài; `VN30F1M` chỉ có từ 12/3/2025; mã hợp đồng dạng `VN30FYYMM` không trả dữ liệu;
  khối lượng mở và giá thanh toán để trống.
- `corporateActions` chỉ nhận khoảng thời gian tối đa 5 ngày và `pageSize` tối đa 100; trường `ratio` là hệ số điều chỉnh giá
  (ví dụ FPT ngày 12/6/2024: 0,8636).
- Nến 1 phút chỉ có từ tháng 4/2026 (không dùng trong sản phẩm này).
- Mã đã hủy niêm yết (FLC, ROS) không có lịch sử → thiên lệch sống sót, xử lý trong `src/analytics/coverage.py`.
- Giá `ohlc` là giá đã điều chỉnh (không có bước nhảy ở các ngày chia cổ tức bằng cổ phiếu).

## Từ điển dữ liệu

### `daily` (ohlc 1d)
| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| symbol | VARCHAR | Mã cổ phiếu (khóa) |
| trade_date | DATE | Ngày giao dịch, giờ Việt Nam (khóa) |
| open, high, low, close | DOUBLE | Giá đã điều chỉnh (đơn vị theo SSI, tự nhận diện đồng / nghìn đồng) |
| volume, value | DOUBLE | Khối lượng, giá trị khớp |

### `summary` (securitiesSummary)
| Cột | Trường SSI | Ý nghĩa |
|---|---|---|
| close_raw | close | Giá đóng cửa chưa điều chỉnh |
| total_match, total_match_value | totalMatch, totalMatchValue | Khối lượng, giá trị khớp lệnh |
| total_buy, total_sell | totalBuy, totalSell | Tổng đặt mua / đặt bán (tài liệu SSI chưa thống nhất là số lệnh hay khối lượng; chỉ dùng tỷ số) |
| total_trade_buy, total_trade_sell | totalTradeBuy, totalTradeSell | Khối lượng / giá trị đặt mua, đặt bán |
| foreign_buy_vol/val, foreign_sell_vol/val | totalForeign* | Khối ngoại mua/bán |
| remain_room, total_room | remainForeignRoom, totalForeignRoom | Room ngoại còn lại / tổng |
| deal_vol, deal_val | totalDeal, totalDealValue | Giao dịch thỏa thuận |

### `market` (indexSummary board HOSE)
| Cột | Trường SSI | Ý nghĩa |
|---|---|---|
| index_value, index_change_pct | indexValue, indexChangePercentage | VN-Index |
| advance, decline, no_change | totalAdvanceStock, totalDeclineStock, totalNoChangeStock | Số mã tăng/giảm/đứng giá |
| ceiling, floor | totalCeilingStock, totalFloorStock | Số mã trần / sàn (gồm cả mã sau này bị hủy) |
| foreign_buy_val, foreign_sell_val, foreign_net_val | totalBuyForeignValue, totalSellForeignValue, netPurchasesForeignValue | Khối ngoại toàn sàn (bằng 0 trước giữa 2023, không dùng trực tiếp) |
| prop_buy_val, prop_sell_val | totalPropBuyValue, totalPropSellValue | Tự doanh |

### `index_daily` (ohlc 1d của VN30, VN30F1M)
| Cột | Ý nghĩa |
|---|---|
| symbol, trade_date | `VN30` hoặc `VN30F1M`; ngày giao dịch (khóa) |
| open, high, low, close, volume, value | Giá, khối lượng, giá trị |

### `corp_actions` (corporateActions)
| Cột | Trường SSI | Ý nghĩa |
|---|---|---|
| symbol, event_title | symbol, eventTitle | Mã, nội dung sự kiện (khóa) |
| exright_date, record_date, issue_date | exrightDate, recordDate, issueDate | Ngày giao dịch không hưởng quyền, ngày chốt, ngày thực hiện |
| ratio | ratio | Hệ số điều chỉnh giá tham chiếu ngày không hưởng quyền |
| event_type | (phân loại theo từ khóa) | Cổ tức tiền; Cổ phiếu thưởng / cổ tức cổ phiếu; Quyền mua / phát hành thêm; Đại hội / lấy ý kiến cổ đông; Giao dịch nội bộ; Khác |
| exchange, fetched_at | exchange | Sàn (chỉ giữ HOSE); thời điểm tải |

### `global_daily` (FRED, tùy chọn)
| Cột | Ý nghĩa |
|---|---|
| series, trade_date, value | `VIXCLS` (VIX) hoặc `DTWEXBGS` (chỉ số USD rộng); ngày; giá trị |

### `predictions` (nhật ký dự báo bất biến)
| Cột | Ý nghĩa |
|---|---|
| asof_date | Phiên dùng để dự báo (dự báo cho phiên kế tiếp) |
| symbol, target, model | Mã, mục tiêu (`y1` = giảm ≥ 5% phiên sau, `y5` = giảm ≥ 10% trong 5 phiên), mô hình |
| prob, level | Xác suất đã hiệu chỉnh; mức Cảnh báo / Theo dõi / Bình thường |
| model_version, created_at | Phiên bản mô hình; thời điểm ghi (giờ Việt Nam) |

## Làm sạch

| Tình huống | Xử lý |
|---|---|
| Ngày sai định dạng, số rỗng/'null' | Ngày hỏng: bỏ dòng; số hỏng: NaN |
| Trùng lặp (cùng mã, cùng ngày) | Giữ bản ghi cuối; khóa chính chặn trùng khi ghi |
| Giá ≤ 0, cao < thấp | Loại khỏi tính biến |
| Lợi suất vượt ±7,5% | Đánh dấu bất thường (chào sàn, sau tạm ngừng, điều chỉnh): không tính lợi suất, không gán nhãn |
| Phiên thiếu (tạm ngừng) | Không nội suy; nhãn của phiên trước khoảng trống để trống |
| Dữ liệu đến muộn / bị sửa | Mỗi lần cập nhật tải lại 10 ngày gần nhất và ghi đè |
| Mất kết nối giữa chừng | Mã đã tải được giữ nguyên; chạy lại để tiếp tục |
