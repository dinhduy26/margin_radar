# Kiến trúc Margin Radar

```mermaid
flowchart LR
    A[SSI FastConnect V3<br/>7 nhóm API dữ liệu] --> B[Thu thập<br/>src/ssi_api, src/data/ingest.py]
    B --> C[Chuẩn hóa và lưu trữ<br/>src/data/transform.py, db.py<br/>DuckDB]
    C --> Q[Kiểm tra chất lượng<br/>src/data/quality.py]
    C --> D[Logic tài chính<br/>src/finance/features.py<br/>24 biến + 2 biến mục tiêu]
    D --> E[Phân tích / mô hình<br/>src/analytics/model.py<br/>walk-forward, hiệu chỉnh]
    C --> V[Độ phủ, thiên lệch sống sót<br/>src/analytics/coverage.py]
    V --> E
    E --> F[Dự báo hằng ngày<br/>src/analytics/forward.py<br/>nhật ký bất biến]
    D --> K[Ký quỹ và thanh khoản<br/>src/finance/margin.py]
    F --> G[Dashboard Streamlit<br/>src/app]
    K --> G
    C --> T[Nhiệt kế thị trường<br/>src/analytics/thermo.py]
    F --> T
    T --> G
    E --> BT[Giá trị kinh tế<br/>src/analytics/backtest.py]
    BT --> G
    C --> S[Kiểm tra sức chịu đựng<br/>src/finance/stress.py]
    S --> G
    G --> KL[Kết luận theo quy tắc<br/>src/analytics/conclusion.py]
    G --> U((Người dùng))
```

## Nhiệm vụ từng thành phần

| Lớp | Tệp | Nhiệm vụ |
|---|---|---|
| Kết nối | `src/ssi_api/client.py` | Lấy và làm mới token (~15 phút), thử lại khi lỗi mạng/5xx, chờ khi 429, làm mới token khi 401, chia trang có dò trần ẩn của máy chủ, **từ chối mọi đường dẫn không phải `/api/v3/data/`**. |
| Thu thập | `src/data/ingest.py` | Tải tăng dần theo từng mã; lỗi ở một mã không làm mất mã khác; tải lại 10 ngày gần nhất để vá dữ liệu đến muộn; VN30, VN30F1M, sự kiện quyền (10 ngày trước đến 20 ngày sau), FRED nếu có khóa; ghi nhật ký `fetch_log`. |
| Chuẩn hóa | `src/data/transform.py` | Chuỗi → số/ngày có kiểm soát lỗi; loại trùng lặp; chỉ giữ cổ phiếu (loại chứng quyền, ETF). |
| Lưu trữ | `src/data/db.py` | DuckDB một tệp, upsert theo khóa chính; nhật ký dự báo chỉ chèn mới, không ghi đè. |
| Chất lượng | `src/data/quality.py` | 13 kiểm tra (giá hợp lệ, khớp hai nguồn khối lượng, giá điều chỉnh, phiên thiếu, độ mới, nhảy giá, đơn vị, độ rộng, số mã sàn...), mỗi kiểm tra có cách xử lý và mức ảnh hưởng đến kết quả. |
| Tài chính | `src/finance/features.py`, `margin.py`, `stress.py` | Biến dự báo không nhìn trước; biến mục tiêu; tỷ lệ ký quỹ theo QĐ 87/QĐ-UBCK; mô phỏng lịch sử có lọc; thanh khoản khi bán tháo; áp diễn biến các đợt khủng hoảng thật lên danh mục. |
| Phân tích | `src/analytics/` | Độ phủ dữ liệu, mô hình logistic/gradient boosting, kiểm định walk-forward, chọn ngưỡng trên năm kiểm định, dự báo và đối chiếu tiến tới, nhiệt kế thị trường, giá trị kinh tế so với đối chứng ngẫu nhiên, câu kết luận sinh từ quy tắc. |
| Giao diện | `src/app/` | 12 trang trong 7 nhóm, chỉ đọc cơ sở dữ liệu; lựa chọn (danh mục, bộ lọc, mã) được giữ khi chuyển trang và dùng cho trang Kết luận; xử lý trạng thái chưa có dữ liệu, tệp bị khóa, dữ liệu cũ. |

## Vì sao không có lớp WebSocket

Đề cho phép "ít nhất 01 luồng WebSocket có lưu trữ **hoặc** ít nhất 02 nhóm API có quan hệ trực tiếp". Sản phẩm dùng
7 nhóm API REST. Biến mục tiêu và dự báo dựa trên dữ liệu cuối phiên, nên dữ liệu thời gian thực không làm tăng giá
trị dự báo; thêm WebSocket chỉ làm tăng rủi ro vận hành (định dạng gói tin SSI chưa được kiểm chứng, cần máy chạy
liên tục trong phiên). WebSocket là hướng phát triển: cảnh báo trong phiên khi một mã chạm sàn hoặc dư bán sàn lớn.

## Luồng chạy hằng ngày

`python -m src.run daily` (sau 15:30) → update (chỉ đến phiên đã đóng cửa) → quality → predict:
tính biến → chấm điểm phiên mới nhất → **chèn** dự báo vào `predictions` (bỏ qua nếu đã có) → cập nhật ảnh chụp cho
dashboard → nhiệt kế thị trường → đối chiếu các dự báo cũ đã có kết quả.
