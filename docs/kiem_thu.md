# Kế hoạch kiểm thử và kiểm chứng

Chạy toàn bộ: `python -m pytest -q` (81 kiểm thử, ~30 giây, không cần mạng và khóa API: máy chủ SSI được giả lập).
Đã chạy đạt trên hai bộ phiên bản: pandas 3.0 / duckdb 2.0 / streamlit 1.67 / scikit-learn 1.9 và
pandas 2.2 / duckdb 1.1 / streamlit 1.40 / scikit-learn 1.5.

## 1. Kịch bản lỗi và cách sản phẩm xử lý

| # | Kịch bản có thể làm hỏng sản phẩm | Xử lý | Kiểm thử |
|---|---|---|---|
| 1 | Thiếu khóa API | Báo lỗi rõ, không chạy tiếp | `test_missing_keys` |
| 2 | Token hết hạn giữa chừng | Làm mới khi còn < 90 giây; 401 thì lấy lại | `test_token_reused_then_refreshed_near_expiry`, `test_401_refreshes_token` |
| 3 | Vượt giới hạn tần suất (429) | Chờ theo RetryAfterMs rồi thử lại | `test_429_waits_then_succeeds` |
| 4 | Máy chủ lỗi 5xx kéo dài | Thử lại 6 lần có giãn cách, rồi báo lỗi rõ | `test_500_gives_up_with_clear_error` |
| 5 | Mất mạng tạm thời | Thử lại | `test_network_error_retried` |
| 6 | Lỗi tham số (4xx, mã 504211...) | Báo mã lỗi và thông điệp SSI | `test_400_raises_with_code_and_message` |
| 7 | Không có dữ liệu (code 204) | Coi là rỗng, không phải lỗi | `test_204_is_empty_not_error` |
| 8 | Máy chủ âm thầm giới hạn số dòng mỗi trang | Dò thêm trang, không mất dữ liệu | `test_paging_probes_extra_page_when_server_caps` |
| 9 | Sai định dạng thời gian của ohlc | Luôn gửi `yyyy/MM/dd HH:mm:ss` | `test_ohlc_daily_uses_datetime_format` |
| 10 | Vô tình gọi endpoint giao dịch/tài khoản | Client từ chối; quét mã nguồn | `test_refuses_non_market_data_path`, `test_no_trading_or_account_endpoints_in_source` |
| 11 | Khóa bí mật lọt vào mã nguồn | Quét mã nguồn; `.env` nằm trong `.gitignore` | `test_no_hardcoded_secrets`, `test_env_example_and_gitignore` |
| 12 | Ngày/số sai định dạng, trùng lặp | Bỏ dòng ngày hỏng, số hỏng thành NaN, giữ bản cuối | `test_transform_dates_numbers_duplicates` |
| 13 | Danh sách sàn lẫn chứng quyền, ETF | Chỉ giữ mã 3 chữ cái, không có mã cơ sở | `test_securities_keeps_only_stocks` |
| 14 | Chạy lại lệnh cập nhật | Tải lại cửa sổ ngắn, không tạo trùng | `test_run_update_full_then_incremental` |
| 15 | Một mã lỗi giữa lúc tải | Các mã khác vẫn tải, lỗi ghi nhật ký | `test_one_symbol_failing_does_not_stop_others` |
| 16 | Ghi dữ liệu thật vào tệp mô phỏng | Lệnh update từ chối | `test_update_command_refuses_demo_database` |
| 17 | Chạy trong giờ giao dịch (dữ liệu chưa chốt) | Chỉ dùng đến phiên đã đóng cửa | `test_last_closed_session_before_and_after_close` |
| 18 | Nhìn trước dữ liệu tương lai | Biến chỉ dùng quá khứ | `test_no_look_ahead_features_unchanged_when_future_changes` |
| 19 | Mã tạm ngừng giao dịch | Không tính lợi suất qua khoảng trống, không gán nhãn | `test_suspension_gap_breaks_target_and_return` |
| 20 | Giá nhảy do điều chỉnh/lỗi | Loại khỏi nhãn và khỏi tập hợp lệ | `test_suspect_jump_excluded_from_labels` |
| 21 | SSI trả giá theo đồng hoặc nghìn đồng | Tự nhận diện, kết quả như nhau | `test_units_thousand_vs_vnd_same_features` |
| 22 | Mã quá mỏng / quá ít lịch sử | Bộ lọc tại từng thời điểm | `test_eligibility_requires_history_and_liquidity` |
| 23 | Tiền xử lý học lẫn dữ liệu kiểm tra | Chỉ học trên tập huấn luyện | `test_prep_learns_only_from_training_data` |
| 24 | Nhãn 5 phiên chồng lấn sang năm kiểm tra | Embargo 5 phiên | `test_embargo_removes_last_days_before_cutoff` |
| 25 | Kết quả đẹp do chọn trên dữ liệu kiểm tra | Ngưỡng chọn trên năm trước; mô hình chính chọn trước | `test_walk_forward_is_out_of_sample_and_recovers_planted_signal` |
| 26 | Không đủ năm dữ liệu | Báo lỗi rõ | `test_walk_forward_needs_enough_years` |
| 27 | Không có sự kiện trong kỳ đánh giá | Trả NaN, không bịa số | `test_metrics_and_choose_k` |
| 28 | Thiên lệch sống sót | Đo độ phủ, chọn năm bắt đầu, hiệu chỉnh hệ số chặn | `test_coverage_detects_survivorship`, `test_final_fit_and_bias_correction` |
| 29 | Sửa dự báo sau khi biết kết quả | Nhật ký chỉ chèn mới | `test_forward_record_is_immutable_and_refuses_stale` |
| 30 | Ghi dự báo khi dữ liệu cũ | Từ chối ghi | như trên |
| 31 | Đánh giá dự báo chưa có kết quả | Chỉ tính dự báo đã có kết quả | `test_forward_evaluate_uses_only_resolved_predictions` |
| 32 | Tái hiện dự báo lịch sử trên dữ liệu thật (gian lận) | Chỉ cho phép trên dữ liệu mô phỏng | `test_replay_refused_on_real_data` |
| 33 | Công thức ký quỹ sai | Kiểm tra chạm đúng ngưỡng | `test_allowable_drop_hits_threshold_exactly` |
| 34 | Giá sàn làm tròn sai bước giá | 6 trường hợp biên | `test_floor_price_rounds_up_to_tick` |
| 35 | Mô phỏng vượt biên độ / mất tương quan | Cắt ±7%, lấy cùng ngày | `test_simulation_respects_band_and_correlation` |
| 36 | Người dùng nhập mã không có / tỷ lệ vô lý | Báo lỗi trên giao diện | `test_risk_report_unknown_symbol`, `test_dashboard_margin_page_handles_bad_input` |
| 37 | Dashboard khi chưa có dữ liệu / chưa phân tích | Hiện hướng dẫn, không treo | `test_dashboard_without_data_shows_instructions`, `test_dashboard_reports_locked_or_unanalysed_db` |
| 38 | Một trang dashboard bị lỗi | Chạy thử cả 12 trang | `test_dashboard_all_pages_render` |
| 39 | Dữ liệu mô phỏng bị nhầm là thật | Nhãn MÔ PHỎNG luôn hiện | như trên |
| 40 | Toàn bộ quy trình | quality → coverage → train → predict → report → status | `test_pipeline_commands_succeed` |
| 41 | Bộ mẫu nộp bài | Lấy 30 mã, sao chép mô hình | `test_sample_command_builds_small_real_sample` |
| 42 | Danh sách mã sàn bị chia trang (hoặc không) | Đọc mọi trang, dừng khi trang lặp lại; cảnh báo nếu < 150 mã | `test_board_list_paged_or_not` |
| 43 | indexSummary trả nhiều dòng một ngày | Giữ dòng bao quát nhiều mã nhất (cả sàn) | `test_market_keeps_board_row_when_several_rows_per_day` |
| 44 | Mất mạng đúng lúc lấy token (đã xảy ra khi chạy thật 26/11/2026) | Thử lại 6 lần, giãn cách 2-30 giây | `test_token_survives_short_network_outage`, `test_token_gives_up_after_long_outage` |
| 45 | Lịch sử HNX/UPCoM của mã chuyển sang HOSE (phát hiện khi chạy thật: 5.966 phiên vượt ±7%) | Đánh dấu giai đoạn trước khi lên HOSE, loại khỏi huấn luyện và đo độ phủ | `test_pre_hose_history_of_transferred_stock_excluded`, `test_coverage_excludes_pre_hose_history_and_missing_breadth` |
| 46 | indexSummary thiếu số mã đứng giá ở một số năm | Năm thiếu không đo độ phủ (NaN), không đoán | như trên |
| 47 | Số mã sàn của SSI bằng 0 nhiều năm | Không ước lượng hệ số thiên lệch, m = 1, ghi rõ lý do | `test_multiplier_not_estimated_without_credible_floor_data` |
| 48 | Cách đếm tổng số mã của SSI thay đổi giữa các năm (độ phủ > 1) | Không dùng độ phủ để chọn năm bắt đầu; ghi rõ | `test_decide_start_ignores_implausible_coverage_and_keeps_test_years` |
| 49 | Năm bắt đầu quá muộn, không đủ năm kiểm định | Lùi năm bắt đầu để còn ít nhất 3 năm kiểm định | như trên |
| 50 | Một phiên nhảy giá đơn lẻ (lỗi dữ liệu/điều chỉnh) xóa oan toàn bộ lịch sử của mã (phát hiện khi chạy thật: 60/220 mã chỉ có 1 phiên nhảy, phần lớn tháng 3-4/2020) | Chỉ coi là giai đoạn ngoài HOSE khi có cụm ≥ 2 phiên > 8,5% trong 365 ngày; phiên đơn lẻ chỉ bị loại khỏi nhãn | `test_isolated_jumps_do_not_remove_history` |
| 51 | Vượt nhẹ biên độ (-7,6% đến -8%) do làm tròn/điều chỉnh giá | Ngưỡng nhận diện 8,5% thay vì 7,5% | `test_small_overshoot_is_not_a_regime_change` |
| 52 | SSI lỗi khi tải VN30/VN30F1M hoặc sự kiện quyền | Ghi nhật ký, không làm hỏng lần cập nhật chính | `test_run_update_full_then_incremental` |
| 53 | Sự kiện quyền của sàn khác lẫn vào | Chỉ giữ HOSE | như trên |
| 54 | Sự kiện quyền thiếu ngày chốt / ngày thực hiện | Ghi NULL, không bỏ dòng | `test_event_type_and_corp_action_parsing` |
| 55 | Không có khóa FRED | Bỏ qua, nhiệt kế dùng tín hiệu SSI | `test_fred_is_optional` |
| 56 | Nhiệt kế dùng dữ liệu tương lai | Phân vị chỉ so với 250 phiên trước | `test_thermo_percentile_is_point_in_time` |
| 57 | Tín hiệu nhiệt kế thiếu dữ liệu (phái sinh, FRED) | Điểm tổng hợp chỉ tính tín hiệu có dữ liệu, ghi rõ số tín hiệu | `test_thermo_analyze_on_demo` |
| 58 | Mã trong danh mục chưa niêm yết HOSE ở đợt khủng hoảng | Thay bằng VN-Index, ghi rõ | `test_stress_episodes_and_margin_path` |
| 59 | Đánh giá giá trị kinh tế giả định bán ngay ở giá đóng cửa đã dùng để dự báo | Bán ở giá mở cửa phiên sau, tính chênh lệch qua đêm | `test_pipeline_commands_succeed` |
| 60 | Lợi ích của cảnh báo chỉ do giảm vay nói chung | So với loại ngẫu nhiên cùng số mã, 20 lần | như trên |
| 61 | Câu kết luận mang tính khuyến nghị | Quy tắc có ngưỡng, kiểm tra không có "nên mua/bán" | `test_conclusion_rules_are_neutral`, `test_dashboard_conclusion_follows_selections` |
| 62 | Người dùng nhập danh mục sai cú pháp | Báo dòng không đọc được, bỏ qua số lượng 0 | `test_parse_portfolio`, `test_dashboard_margin_page_handles_bad_input` |
| 63 | Dữ liệu mô phỏng không giống cấu trúc thật | Mã thật, nhiều ngành, VN30F1M từ 3/2025, tự doanh từ giữa 2023, sự kiện quyền | `test_demo_uses_real_tickers_and_many_dimensions` |

## 2. Kiểm chứng phương pháp bằng tín hiệu cài sẵn

Dữ liệu mô phỏng (`src/data/demo.py`) dùng 90 mã HOSE thật và 8 mã đã hủy niêm yết, với tín hiệu đã biết: xác suất sập giá
tăng theo biến động, theo mất cân bằng lệnh âm của phiên trước, theo khối ngoại bán ròng, theo nhóm thanh khoản thấp, trong các đợt
sụt giảm của thị trường và khi ngành giảm. Phương pháp phải tìm lại được: hệ số `imb` âm, hệ số biến động dương, logistic đầy đủ có
AUC ngoài mẫu cao hơn mô hình chuẩn. Các mã đã hủy niêm yết được đếm trong độ rộng nhưng không có dữ liệu giá, để kiểm tra phép đo
độ phủ. Dữ liệu mô phỏng cũng tái tạo các đặc điểm của SSI: số mã đứng giá từ 2018, số mã sàn từ 2025, tự doanh từ giữa 2023,
VN30F1M từ 12/3/2025.

## 3. Kiểm chứng trên dữ liệu thật (chạy 26/11 - 01/12/2026)

| Nội dung | Lệnh | Kết quả |
|---|---|---|
| Kiểm tra chất lượng | `python -m src.run quality` | 7 PASS / 6 WARN / 0 FAIL; mỗi WARN có cách xử lý và mức ảnh hưởng |
| Độ phủ, năm bắt đầu, hệ số m | `python -m src.run coverage` | Huấn luyện từ 2018; m = 1 (số mã sàn của SSI chưa đủ năm đáng tin) |
| AUC ngoài mẫu gộp 2022 - 2026, y1 | `python -m src.run train` | Mô hình chuẩn 0,779; logistic 0,827 (PR-AUC 0,212); gradient boosting 0,832 |
| AUC ngoài mẫu gộp 2022 - 2026, y5 | | Mô hình chuẩn 0,738; logistic 0,763 (PR-AUC 0,124); gradient boosting 0,728 |
| Số năm logistic hơn mô hình chuẩn | | y1: 4/5 năm (+0,056); y5: 3/5 năm (+0,023) |
| Kiểm định tiến tới | `python -m src.run daily` mỗi ngày | Bắt đầu từ 26/11/2026 |
