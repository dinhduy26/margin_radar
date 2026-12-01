# Bộ mẫu dữ liệu thật

Tạo bằng `python -m src.run sample` sau khi đã chạy update, train và predict trên dữ liệu SSI thật.
Lệnh lấy 30 mã có giá trị giao dịch bình quân lớn nhất trong 12 tháng gần nhất, toàn bộ bảng thị trường,
kết quả kiểm định, nhật ký dự báo và sao chép mô hình vào `data_sample/models/`.

Người chấm mở `streamlit run app.py` và chọn nguồn "Mẫu nộp bài (SSI)" để xem sản phẩm trên dữ liệu thật mà không cần khóa API.
Tệp mẫu không chứa thông tin tài khoản hay khóa API.
