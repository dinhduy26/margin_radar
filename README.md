# Margin Radar - Cảnh báo sớm rủi ro giảm mạnh và gọi ký quỹ

Đồ án cá nhân học phần *Gói phần mềm ứng dụng cho tài chính 1* (UEL), đề "Thử thách đổi mới công nghệ tài chính".
Nguồn dữ liệu cốt lõi: **SSI FastConnect API V3** (được giảng viên cho phép dùng thay NEO API).

> Công cụ phân tích học thuật, **không phải khuyến nghị đầu tư**. Sản phẩm không đặt lệnh, không đọc tài khoản
> và không gọi bất kỳ endpoint giao dịch nào.

## Sản phẩm làm gì

| | |
|---|---|
| **Vấn đề** | Nhà đầu tư vay ký quỹ có thể bị gọi ký quỹ và bán giải chấp chỉ sau vài phiên giảm mạnh. Khi cổ phiếu giảm sàn, lệnh bán khó khớp. |
| **Người dùng** | Nhà đầu tư cá nhân vay ký quỹ; chuyên viên quản trị rủi ro cho vay ký quỹ ở công ty chứng khoán. |
| **Đầu ra** | Xác suất từng mã HOSE giảm ≥ 5% ở phiên kế tiếp và giảm lũy kế ≥ 10% trong 5 phiên; mức Cảnh báo/Theo dõi; giải thích từng yếu tố; nhiệt kế thị trường; lịch sự kiện quyền; mô phỏng tỷ lệ ký quỹ, kiểm tra sức chịu đựng theo các đợt khủng hoảng thật; trang Kết luận tổng hợp theo lựa chọn của người dùng và bản tin tải về. |
| **Kiểm chứng** | Kiểm định ngoài mẫu walk-forward theo năm, so với mô hình chuẩn; giá trị kinh tế so với cách loại ngẫu nhiên; kiểm định tiến tới bằng nhật ký dự báo ghi trước khi biết kết quả. |

## Cài đặt (Windows PowerShell)

Yêu cầu: Python 3.10 trở lên.

```powershell
cd "đường\dẫn\tới\margin_radar"
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # nếu bị chặn: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
copy .env.example .env                # rồi mở .env, điền SSI_API_KEY và SSI_API_SECRET (FRED_API_KEY để trống cũng được)
python -m pytest -q                   # chạy bộ kiểm thử tự động
```

## Chạy thử ngay, không cần khóa API

```powershell
python -m src.run demo        # tạo dữ liệu MÔ PHỎNG và chạy toàn bộ quy trình (~2 phút)
streamlit run app.py          # mở dashboard, chọn nguồn "Mô phỏng"
```

Dữ liệu mô phỏng dùng mã, tên công ty, ngành, số cổ phiếu niêm yết và giá tham chiếu cuối kỳ của 90 cổ phiếu HOSE thật, cùng 8 mã
đã hủy niêm yết (FLC, ROS, HAI, AMD, HVG, DLG, KSA, VHG). Giá và khối lượng được sinh từ mô hình nhiều chiều: nhân tố thị trường
(GARCH, các đợt sụt giảm 2015, 2016, 2018, 2020, 2021, 2022, 2024, 2025), nhân tố ngành, nhóm thanh khoản, khối ngoại phụ thuộc
tỷ lệ sở hữu và chỉ số USD, tự doanh từ giữa 2023, VN30 và VN30F1M (từ 3/2025), sự kiện quyền (kể cả các sự kiện sắp tới).
Dữ liệu này luôn được gắn nhãn MÔ PHỎNG trên giao diện và không dùng cho báo cáo.

## Chạy với dữ liệu SSI thật

| Bước | Lệnh | Thời gian ước tính |
|---|---|---|
| 1. Tải dữ liệu (lần đầu từ 2010, chạy lại được; gồm VN30, VN30F1M, sự kiện quyền) | `python -m src.run update` | 1 - 2 giờ lần đầu, vài phút các lần sau |
| 2. Kiểm tra chất lượng | `python -m src.run quality` | < 1 phút |
| 3. Đo độ phủ, chọn năm bắt đầu huấn luyện | `python -m src.run coverage` | < 1 phút |
| 4. Kiểm định walk-forward + huấn luyện | `python -m src.run train` | 20 - 40 phút |
| 5. Ghi dự báo phiên sau, nhiệt kế thị trường, cập nhật dashboard | `python -m src.run predict` | 1 - 3 phút |
| 6. Xuất bảng và hình cho báo cáo | `python -m src.run report` | < 1 phút |
| 7. Mở dashboard | `streamlit run app.py` | |

- Bấm `Ctrl+C` để dừng bước 1 bất cứ lúc nào; chạy lại sẽ tiếp tục từ chỗ dừng.
- Muốn huấn luyện nhanh (bỏ gradient boosting): `python -m src.run train --models baseline,logit`.
- Tạo bộ mẫu dữ liệu thật để nộp kèm bài (30 mã thanh khoản nhất): `python -m src.run sample`.
  Người chấm mở dashboard, chọn nguồn "Mẫu nộp bài (SSI)" mà không cần khóa API.
- Trạng thái nhanh: `python -m src.run status`.
- Bối cảnh quốc tế (VIX, chỉ số USD) từ FRED là tùy chọn: đăng ký khóa miễn phí tại fred.stlouisfed.org, điền `FRED_API_KEY`
  vào `.env`, chạy lại `update` và `predict`. Không có khóa thì nhiệt kế dùng các tín hiệu SSI.

### Cập nhật hằng ngày (kiểm định tiến tới)

Mỗi ngày giao dịch, sau 15:30, chạy `python -m src.run daily` (= update + quality + predict). Dự báo được ghi kèm
thời điểm và không bao giờ bị sửa, nên đây là bằng chứng ngoài mẫu thật. Để máy tự chạy, mở PowerShell trong thư mục
dự án (nếu báo thiếu quyền thì mở PowerShell bằng *Run as administrator*):

```powershell
schtasks /Create /TN "MarginRadarDaily" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 15:45 /TR "`"$PWD\chay_hang_ngay.bat`""
```

Tệp `chay_hang_ngay.bat` gọi thẳng `.venv\Scripts\python.exe`, nên lịch chạy không phụ thuộc việc kích hoạt môi trường ảo.
Máy phải bật vào giờ đó. Nhật ký ghi ở `logs\daily.log` và `logs\margin_radar.log`.

Nếu chạy `daily` trước 15:05, chương trình chỉ dùng dữ liệu đến phiên hôm trước, vì dữ liệu của phiên đang diễn ra chưa chốt.

## Cấu trúc mã nguồn

```
margin_radar/
├── app.py                  điểm vào dashboard (streamlit run app.py)
├── chay_hang_ngay.bat      chạy daily theo lịch Task Scheduler
├── src/
│   ├── config.py           tham số và căn cứ của từng ngưỡng
│   ├── ssi_api/client.py   kết nối: token, thử lại, 429, chia trang, chỉ endpoint dữ liệu
│   ├── data/               chuẩn hóa, DuckDB, nạp tăng dần, kiểm tra chất lượng, dữ liệu mô phỏng
│   ├── finance/            24 biến dự báo, biến mục tiêu, ký quỹ, thanh khoản khi bán tháo, kiểm tra sức chịu đựng
│   ├── analytics/          độ phủ, mô hình, walk-forward, dự báo tiến tới, nhiệt kế, giá trị kinh tế, kết luận theo quy tắc
│   ├── app/                giao diện 12 trang (chỉ đọc cơ sở dữ liệu)
│   ├── run.py              dòng lệnh
│   └── report.py           xuất CSV/PNG cho báo cáo
├── tests/                  81 kiểm thử tự động (máy chủ SSI giả lập, không cần mạng)
├── tools/                  script kiểm tra dữ liệu SSI dùng khi xây dựng sản phẩm
├── docs/                   kiến trúc, từ điển dữ liệu, phương pháp, kế hoạch kiểm thử
├── data_sample/            bộ mẫu dữ liệu thật (tạo bằng lệnh sample)
└── report/                 báo cáo cuối kỳ
```

## Các trang dashboard

| Nhóm | Trang | Trả lời câu hỏi |
|---|---|---|
| Mở đầu | Giới thiệu | Sản phẩm giải quyết vấn đề gì, trạng thái hôm nay |
| Thị trường | Nhịp rủi ro thị trường; Nhiệt kế thị trường | Hôm nay thị trường rủi ro hơn bình thường không, tín hiệu nào đang yếu |
| Cảnh báo | Bảng xếp hạng rủi ro; Chi tiết mã; Lịch sự kiện quyền | Mã nào rủi ro nhất, vì sao, sắp có sự kiện gì làm điều chỉnh giá |
| Danh mục | Danh mục margin; Kiểm tra sức chịu đựng | Danh mục còn cách ngưỡng gọi ký quỹ bao xa, khủng hoảng cũ lặp lại thì sao |
| Độ tin cậy | Kiểm chứng mô hình; Chất lượng dữ liệu | Xác suất đáng tin đến đâu, dữ liệu có vấn đề gì và ảnh hưởng thế nào |
| Tổng hợp | Kết luận | Nhận định tổng hợp theo mọi lựa chọn, ba kịch bản, tải bản tin HTML |
| Tham khảo | Phương pháp và giới hạn | Công thức, ngưỡng, giới hạn |

## Dữ liệu lưu trữ (DuckDB `data/margin_radar.duckdb`)

| Bảng | Nguồn SSI | Nội dung |
|---|---|---|
| `securities` | securitiesByBoard (HOSE) | Danh sách cổ phiếu, ngành ICB |
| `daily` | ohlc 1d | Giá mở/cao/thấp/đóng cửa đã điều chỉnh, khối lượng |
| `summary` | securitiesSummary | Giá chưa điều chỉnh, tổng khớp, totalBuy/totalSell, khối ngoại, room |
| `market` | indexSummary (HOSE) | VN-Index, số mã tăng/giảm/trần/sàn, khối ngoại, tự doanh |
| `limits` | masterdata | Giá tham chiếu/trần/sàn chính thức các phiên gần nhất |
| `index_daily` | ohlc 1d (VN30, VN30F1M) | Chỉ số VN30 và hợp đồng tương lai tháng gần (SSI có VN30F1M từ 12/3/2025) |
| `corp_actions` | corporateActions | Sự kiện quyền: ngày giao dịch không hưởng quyền, ngày chốt, hệ số điều chỉnh giá, loại sự kiện |
| `global_daily` | FRED (tùy chọn) | VIX, chỉ số USD rộng |
| `predictions` | (tính toán) | Nhật ký dự báo bất biến: ngày, mã, mục tiêu, mô hình, xác suất, mức, thời điểm ghi |
| `scores_latest`, `prob_hist`, `contrib_latest`, `feat_recent`, `thermo`, `backtest_equity_*` | (tính toán) | Ảnh chụp cho dashboard |
| `fetch_log`, `meta`, `results` | | Nhật ký tải, trạng thái, kết quả kiểm định |

Mọi thời điểm lưu theo giờ Việt Nam (Asia/Ho_Chi_Minh, UTC+7). Từ điển dữ liệu đầy đủ: `docs/du_lieu.md`.

## Giới hạn đã biết

- SSI không trả lịch sử mã đã hủy niêm yết (đã kiểm tra với FLC, ROS). Sản phẩm đo độ phủ, chọn giai đoạn huấn luyện
  có độ phủ ≥ 85% và hiệu chỉnh hệ số chặn, nhưng không loại bỏ hoàn toàn thiên lệch sống sót.
- Giá `ohlc` là giá đã điều chỉnh: dùng cho lợi suất. Giá hiện tại cho ký quỹ lấy từ giá chưa điều chỉnh.
- Không có sổ lệnh lịch sử: thanh khoản khi bán tháo ước lượng từ các phiên giảm gần sàn trong quá khứ.
- Mô phỏng ký quỹ giả định danh mục và dư nợ không đổi, không tính lãi vay, phí và tỷ lệ cho vay riêng từng mã.
- Số mã giảm sàn của indexSummary chỉ đáng tin từ 2025; khối ngoại toàn sàn của indexSummary bằng 0 trước giữa 2023 nên được
  cộng dồn từ securitiesSummary; tự doanh có từ giữa 2023; VN30F1M có từ 3/2025 và không có khối lượng mở.
- Cảnh báo có sau khi đóng cửa, nên hành động sớm nhất là phiên mở cửa kế tiếp. Phần lớn mức giảm của mã Cảnh báo diễn ra ngay ở
  giá mở cửa, vì vậy giá trị của cảnh báo nằm ở chuẩn bị tài sản đảm bảo và hạn mức cho vay, không nằm ở giao dịch theo tín hiệu.
- Ý nghĩa chính xác của `totalBuy`/`totalSell` trong tài liệu SSI chưa thống nhất (số lệnh hay khối lượng đặt). Chỉ số
  mất cân bằng dùng tỷ số nên không phụ thuộc đơn vị, nhưng cách diễn giải cần thận trọng.
- Bộ ghi WebSocket không được đưa vào: dự báo dựa trên dữ liệu cuối ngày nên không cần dữ liệu thời gian thực,
  và định dạng gói tin WebSocket của SSI chưa được kiểm chứng. Xem mục Hướng phát triển trong báo cáo.

## Xử lý sự cố

| Thông báo | Cách xử lý |
|---|---|
| `Thieu SSI_API_KEY / SSI_API_SECRET` | Tạo `.env` từ `.env.example` và điền khóa |
| `Khong mo duoc ... (co the dashboard hoac lenh khac dang mo)` | Tắt dashboard (Ctrl+C) rồi chạy lại lệnh; DuckDB chỉ cho một tiến trình ghi |
| `Chua co mo hinh dung duoc` | Chạy `python -m src.run train` (mô hình chưa có hoặc được tạo bằng phiên bản scikit-learn khác) |
| `Du lieu cu ... khong ghi du bao` | Chạy `python -m src.run update` trước |
| `No module named 'src'` | Chạy lệnh trong thư mục gốc `margin_radar` |