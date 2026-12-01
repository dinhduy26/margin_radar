# Phương pháp

## 1. Biến mục tiêu

- **y1**: lợi suất phiên kế tiếp ≤ -5%. Chọn -5% thay vì "chạm sàn" vì biên độ HOSE thay đổi theo thời kỳ (±5% trước 2013, ±7% từ 15/01/2013) và giá đã điều chỉnh làm giá sàn quá khứ không còn chính xác.
- **y5**: lợi suất lũy kế 5 phiên ≤ -10%. Với tỷ lệ ký quỹ ban đầu 50%, danh mục giảm 10% làm tỷ lệ ký quỹ còn khoảng 44%; giảm thêm sẽ tiến gần ngưỡng duy trì 30 - 35%.
- Không gán nhãn khi: phiên kế tiếp không liền kề trong lịch giao dịch (tạm ngừng), hoặc có lợi suất bất thường (> ±7,5%) trong cửa sổ.

## 2. Biến dự báo (24 biến, chỉ dùng dữ liệu đến hết phiên t)

| Nhóm | Biến | Cơ sở |
|---|---|---|
| Biến động | EWMA (λ = 0,94), Parkinson 20 phiên, tỷ số biến động ngắn/dài hạn | Biến động có tính cụm (Engle 1982; RiskMetrics 1996): biến động hôm nay dự báo biên độ ngày mai |
| Động lượng, sụt giảm | Lợi suất 1/5/20 phiên, lợi suất vượt thị trường, sụt từ đỉnh 20 phiên, chuỗi phiên giảm, giảm gần sàn hôm nay | Áp lực bán và bán giải chấp lan truyền (Brunnermeier và Pedersen 2009) |
| Thanh khoản | Amihud 20 phiên (Amihud 2002), giá trị giao dịch bình quân 20 phiên, khối lượng bất thường (z 60 phiên) | Mã kém thanh khoản biến động giá lớn hơn trên cùng khối lượng bán |
| Cung cầu | Mất cân bằng lệnh (totalBuy - totalSell)/(totalBuy + totalSell), trung bình 5 phiên | Dư bán lớn báo hiệu áp lực bán chưa được hấp thụ |
| Khối ngoại | Mua ròng 5 phiên / ADV20, tỷ lệ room đã dùng | Dòng vốn ngoại rút ra làm tăng áp lực bán |
| Thị trường | Lợi suất và biến động VN-Index, sụt từ đỉnh, độ rộng, tỷ lệ mã sàn toàn sàn, khối ngoại ròng toàn sàn (cộng dồn từ securitiesSummary của từng mã vì trường tương ứng của indexSummary bằng 0 trước giữa năm 2023) | Rủi ro hệ thống, hiệu ứng lây lan |

Chuẩn hóa z của khối lượng dùng trung bình và độ lệch chuẩn của 60 phiên **trước** phiên t. Kiểm thử
`test_no_look_ahead_features_unchanged_when_future_changes` sửa dữ liệu tương lai và xác nhận biến quá khứ không đổi.

## 3. Mô hình

- **Mô hình chính: logistic** (chọn trước khi xem kết quả vì giải thích được đóng góp từng biến).
- Mô hình chuẩn: logistic chỉ với biến động EWMA. Mô hình so sánh: gradient boosting (scikit-learn).
- Tiền xử lý học trên tập huấn luyện: bù thiếu bằng trung vị, cắt 1%/99% (không cắt biến nhị phân), chuẩn hóa.

## 4. Kiểm định

- **Walk-forward theo năm**: năm kiểm tra Y dùng mô hình huấn luyện trên dữ liệu trước 1/1/Y, bỏ 5 phiên cuối (embargo) để nhãn 5 phiên không chồng lấn sang Y.
- **Ngưỡng cảnh báo** = k × tỷ lệ nền; k ∈ {2, 3, 4, 5, 6, 8} được chọn để tối đa hóa F1 trên năm Y-1 bằng mô hình huấn luyện trước Y-1. Năm Y không tham gia chọn k.
- **Thước đo**: AUC, PR-AUC (sự kiện hiếm), Brier skill score, độ nâng nhóm 10% rủi ro cao nhất trong từng ngày, độ chính xác và độ phủ của Cảnh báo, biểu đồ hiệu chỉnh 10 nhóm.
- **Giá trị gia tăng**: số năm mô hình đầy đủ có AUC cao hơn mô hình chuẩn. Nếu không hơn, sản phẩm nói rõ trên trang Kiểm chứng.
- **Kiểm định tiến tới**: dự báo ghi mỗi ngày vào nhật ký bất biến, đối chiếu khi có kết quả.

## 5. Thiên lệch sống sót và lịch sử ngoài HOSE

**Lịch sử ngoài HOSE.** SSI trả cả lịch sử ở HNX (biên độ ±10%) và UPCoM (±15%) của các mã sau này chuyển sang HOSE.
Trên HOSE (±7%), một phiên liền kề bình thường không thể biến động quá 8,5% kể cả khi tính sai số làm tròn và điều chỉnh giá.
Giai đoạn ngoài HOSE của một mã kéo dài đến phiên cuối cùng thuộc một **cụm** (ít nhất 2 phiên biến động > 8,5%, cách nhau
không quá 365 ngày; không tính 5 phiên đầu và phiên ngay sau tạm ngừng). Phiên nhảy đơn lẻ được coi là lỗi dữ liệu hoặc điều
chỉnh giá: chỉ bị loại khỏi nhãn mục tiêu, không làm mất lịch sử của mã. Quy tắc này được hiệu chỉnh sau khi kiểm tra dữ liệu
thật: với quy tắc ban đầu (một phiên > 7,5%), 60/220 mã bị loại toàn bộ lịch sử chỉ vì một phiên -7,6% đến -8% trong đợt giảm
tháng 3-4/2020. Mã chuyển từ HNX hiếm khi biến động mạnh có thể không bị phát hiện (giới hạn được nêu trong báo cáo).

**Năm bắt đầu huấn luyện.** Năm sớm nhất mà từ đó mọi năm đều đủ dữ liệu độ rộng thị trường (để mọi biến thị trường đều có giá trị).
Nếu độ phủ đo được hợp lý (không năm nào > 1,15), thêm điều kiện độ phủ tương đối ≥ 85%. Luôn giữ ít nhất 3 năm kiểm định.

**Thực tế dữ liệu SSI (26/11/2026):** indexSummary thiếu số mã đứng giá ở các năm trước 2017, số mã sàn gần như luôn bằng 0
trước 2025, và tổng số mã đếm được thay đổi định nghĩa giữa các năm. Vì vậy thiên lệch sống sót **không ước lượng được** từ dữ liệu
SSI: sản phẩm không hiệu chỉnh (m = 1) và ghi rõ giới hạn này. Phương pháp hiệu chỉnh dưới đây được giữ nguyên trong mã và tự
áp dụng khi có ít nhất 3 năm số mã sàn đáng tin.

Độ phủ năm y = tổng số mã-phiên có dữ liệu / tổng số mã giao dịch theo indexSummary. Độ phủ tương đối = độ phủ năm y / độ phủ năm gần nhất.
Năm bắt đầu huấn luyện = năm sớm nhất mà từ đó mọi năm có độ phủ tương đối ≥ 85%.

Hệ số thiên lệch sự kiện m = (tỷ lệ mã sàn toàn thị trường / tỷ lệ phiên giảm ≤ -6,5% trong dữ liệu), chuẩn hóa theo 2 năm gần nhất, trung bình có trọng số trên giai đoạn huấn luyện, giới hạn trong [1, 3]. Xác suất hiển thị được hiệu chỉnh theo King và Zeng (2001):

$$\hat\beta_0^{*} = \hat\beta_0 + \ln\frac{\tau}{1-\tau} - \ln\frac{\bar y}{1-\bar y}, \qquad \tau = m\,\bar y$$

Phép dịch hệ số chặn không đổi thứ hạng nên không ảnh hưởng AUC; các thước đo kiểm định tính trên xác suất chưa hiệu chỉnh.

## 6. Ký quỹ và thanh khoản

- Tỷ lệ ký quỹ (QĐ 87/QĐ-UBCK) và mức giảm đều để R chạm ngưỡng $m$:

$$R = \frac{MV + C - L}{MV + C}, \qquad d^{*} = 1 - \frac{L/(1-m) - C}{MV}$$

- Mặc định: duy trì 35%, xử lý 25% (QĐ 87 quy định duy trì tối thiểu 30%; người dùng nhập theo hợp đồng).
- **Mô phỏng lịch sử có lọc** (Barone-Adesi và cộng sự 1999): z = r_t/σ_{t-1} của cùng một ngày cho mọi mã (giữ tương quan), nhân với σ hiện tại, cắt ±7%/phiên; 5 phiên lấy 5 ngày liên tiếp; 20.000 kịch bản từ 3 năm gần nhất.
- Thanh khoản khi bán tháo: số phiên bán hết = số lượng / (10% × khối lượng bình quân 20 phiên); khi giảm sàn chia thêm cho tỷ số trung vị (giá trị khớp phiên giảm gần sàn / ADV20) của chính mã (hoặc toàn thị trường nếu mã có dưới 3 phiên như vậy).

## 7. Nhiệt kế thị trường

Mười hai tín hiệu toàn thị trường, tính từ dữ liệu SSI (FRED là tùy chọn):

| Tín hiệu | Định nghĩa | Chiều tốt | Nguồn |
|---|---|---|---|
| Xu hướng | VN-Index / trung bình 50 phiên - 1 | cao | indexSummary |
| Động lượng | Lợi suất VN-Index 20 phiên | cao | indexSummary |
| Độ rộng | (tăng - giảm) / tổng số mã, trung bình 5 phiên | cao | indexSummary |
| Biến động | EWMA của VN-Index, quy đổi năm | thấp | indexSummary |
| Thanh khoản | Giá trị khớp / trung bình 20 phiên | cao | indexSummary |
| Khối ngoại | Mua ròng 5 phiên / giá trị giao dịch | cao | securitiesSummary (cộng dồn) |
| Tự doanh | Mua ròng 5 phiên / giá trị giao dịch | cao | indexSummary (từ giữa 2023) |
| Mã giảm sàn | Tỷ lệ mã sàn, trung bình 5 phiên | thấp | indexSummary (đáng tin từ 2025) |
| Chênh lệch phái sinh | VN30F1M / VN30 - 1 | cao | ohlc (VN30F1M từ 3/2025) |
| Rủi ro mô hình | Xác suất giảm ≥ 5% trung bình các mã | thấp | mô hình |
| VIX, chỉ số USD | Mức VIX; thay đổi 20 ngày của chỉ số USD rộng | thấp | FRED (tùy chọn) |

Điểm của tín hiệu $j$ ngày $t$ là phân vị so với $W = 250$ phiên trước đó (cần tối thiểu 60 phiên), chỉ dùng dữ liệu đến ngày $t$:

$$q_{j,t} = \frac{1}{W}\sum_{k=1}^{W}\mathbf{1}\left[x_{j,t-k} < x_{j,t}\right], \qquad s_{j,t} = \begin{cases} q_{j,t} & \text{nếu cao là tốt} \\ 1 - q_{j,t} & \text{nếu thấp là tốt} \end{cases}$$

Điểm tổng hợp $S_t$ là trung bình các $s_{j,t}$ có dữ liệu. Mức: $S_t < 0{,}2$ Tiêu cực; $0{,}2 - 0{,}4$ Thận trọng; $0{,}4 - 0{,}8$ Trung tính;
$\ge 0{,}8$ Tích cực. Ngưỡng đặt trước theo phân vị, không tối ưu theo kết quả. Kiểm chứng: với mỗi mức, thống kê lợi suất VN-Index
5 phiên sau và xác suất giảm ≥ 3%, ≥ 5% từ năm 2018.

## 8. Kiểm tra sức chịu đựng theo khủng hoảng lịch sử

Bốn cửa sổ tìm kiếm: 4-7/2018, 1-4/2020, 4-11/2022, 3-5/2025. Trong mỗi cửa sổ, đỉnh là phiên VN-Index cao nhất trước đáy,
đáy là phiên thấp nhất; cả hai được xác định từ dữ liệu. Danh mục hiện tại được áp diễn biến giá thật của từng mã từ đỉnh đến đáy:

$$MV_\tau = \sum_i q_i\, P_i^{\text{nay}} \frac{P_{i,\tau}}{P_{i,\text{đỉnh}}}, \qquad R_\tau = \frac{MV_\tau + C - L}{MV_\tau + C}$$

Mã chưa có dữ liệu HOSE trong đợt (hoặc có phiên nhảy > 8,5%) được thay bằng diễn biến VN-Index và được ghi rõ. Kết quả: số phiên
đến khi $R_\tau$ chạm ngưỡng gọi ký quỹ, ngưỡng xử lý, và $R$ thấp nhất.

## 9. Giá trị kinh tế của cảnh báo

Trên dự báo ngoài mẫu walk-forward (2022 - 2026), xét danh mục đồng tỷ trọng các mã đủ điều kiện, vay 2 lần vốn, lãi vay 13%/năm,
phí giao dịch 0,15% và thuế bán 0,1%:

- A, giữ nguyên: đòn bẩy 2 lần cho mọi mã.
- B, hạ đòn bẩy: mã ở mức Cảnh báo sau phiên $t$ được bán ở giá mở cửa phiên $t+1$ (lệnh ATO), nên vẫn chịu chênh lệch giá qua đêm $P^{open}_{t+1}/P_t - 1$; tỷ trọng các mã còn lại giữ nguyên.
- C, đối chứng: mỗi ngày chọn ngẫu nhiên đúng số mã bằng số mã Cảnh báo của ngày đó, lặp 20 lần.

So sánh mức sụt giảm lớn nhất, biến động năm, trung bình 5% ngày xấu nhất, số ngày lỗ ≥ 3% (sau phí). Cảnh báo chỉ có giá trị kinh tế
nếu B tốt hơn C; so sánh B với C dùng lợi suất trước phí để loại chênh lệch do C đổi mã mỗi ngày. Lợi suất phiên sau của mã Cảnh báo được
tách thành phần qua đêm (đến giá mở cửa) và phần trong phiên để biết bao nhiêu thiệt hại còn tránh được sau khi có tín hiệu.

## 10. Trang Kết luận

Mọi câu được sinh từ quy tắc có ngưỡng: tỷ số rủi ro thị trường (≥ 1,5 cao; ≥ 1 trên trung bình), mức nhiệt kế, tỷ lệ mã Cảnh báo
(≥ 10% là tập trung), xác suất gọi ký quỹ 5 phiên (≥ 10% mong manh; ≥ 2% cần theo dõi), tín hiệu có phân vị < 0,2 hoặc > 0,8.
Ba kịch bản lấy tần suất lịch sử của các mức nhiệt kế. Câu chữ trung lập, không có khuyến nghị mua bán, không dùng mô hình ngôn ngữ.

## Tài liệu tham khảo

- Amihud, Y. (2002). Illiquidity and stock returns. *Journal of Financial Markets*, 5(1), 31-56.
- Barone-Adesi, G., Giannopoulos, K., & Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583-602.
- Brunnermeier, M. K., & Pedersen, L. H. (2009). Market liquidity and funding liquidity. *Review of Financial Studies*, 22(6), 2201-2238.
- Brownlees, C., & Engle, R. F. (2017). SRISK: A conditional capital shortfall measure of systemic risk. *Review of Financial Studies*, 30(1), 48-79.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity. *Econometrica*, 50(4), 987-1007.
- J.P. Morgan/Reuters (1996). *RiskMetrics - Technical Document* (4th ed.).
- King, G., & Zeng, L. (2001). Logistic regression in rare events data. *Political Analysis*, 9(2), 137-163.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61-65.
- Ủy ban Chứng khoán Nhà nước (2017). Quyết định 87/QĐ-UBCK ban hành Quy chế hướng dẫn giao dịch ký quỹ chứng khoán.