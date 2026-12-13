# Báo cáo kết quả mô hình hồi quy logistic L2

## 1. Thiết kế

- Bộ dữ liệu: UCI Default of Credit Card Clients, 30.000 hồ sơ.
- Chia dữ liệu: 64% huấn luyện, 16% thẩm định, 20% kiểm tra.
- Mô hình duy nhất: hồi quy logistic với điều chuẩn L2.
- Giá trị `alpha` được chọn trên tập thẩm định theo mất mát logarit thấp nhất.
- Ngưỡng phân loại: 0,5.
- Giới tính, tuổi và tình trạng hôn nhân không được dùng làm đầu vào mô hình.

## 2. Chọn mức điều chuẩn

| Alpha | ROC-AUC thẩm định | Điểm Brier | Mất mát logarit |
|---:|---:|---:|---:|
| 0.01 | 0.740 | 0.143 | 0.457 |
| 0.10 | 0.740 | 0.143 | 0.457 |
| 1.00 | 0.740 | 0.143 | 0.457 |
| 10.00 | 0.740 | 0.143 | 0.457 |

Giá trị được chọn: **alpha = 10**. `Alpha` càng lớn thì điều chuẩn L2 càng mạnh.

## 3. Kết quả trên tập kiểm tra

| Chỉ số | Kết quả |
|---|---:|
| Số hồ sơ kiểm tra | 6,000 |
| Tỷ lệ vỡ nợ thực tế | 22.1% |
| ROC-AUC | 0.727 |
| Độ chính xác trung bình | 0.505 |
| Điểm Brier | 0.144 |
| Mất mát logarit | 0.457 |
| Độ chính xác cảnh báo | 65.0% |
| Độ nhạy | 28.1% |
| Độ đặc hiệu | 95.7% |
| F1 | 0.392 |

Ma trận nhầm lẫn tại ngưỡng 0,5:

| | Thực tế không vỡ nợ | Thực tế vỡ nợ |
|---|---:|---:|
| Không cảnh báo | 4,472 | 954 |
| Cảnh báo | 201 | 373 |

## 4. Giải thích hệ số

Sau khi chuẩn hóa biến số, hệ số dương làm xác suất vỡ nợ tăng; hệ số âm làm xác suất giảm. `odds ratio = exp(hệ số)`.

| Đặc trưng | Hệ số | Odds ratio | Chiều ảnh hưởng |
|---|---:|---:|---|
| Trình độ học vấn = 4 | -0.7075 | 0.493 | Giảm rủi ro |
| Số tháng có trễ hạn | +0.5224 | 1.686 | Tăng rủi ro |
| Trạng thái thanh toán tháng 1 | +0.3201 | 1.377 | Tăng rủi ro |
| Khoản thanh toán trung bình 6 tháng | -0.2075 | 0.813 | Giảm rủi ro |
| Hạn mức tín dụng | -0.1572 | 0.855 | Giảm rủi ro |
| Mức trễ hạn lớn nhất 6 tháng | +0.1087 | 1.115 | Tăng rủi ro |
| Tỷ lệ thanh toán trên dư nợ 6 tháng | +0.0524 | 1.054 | Tăng rủi ro |
| Tỷ lệ sử dụng hạn mức gần nhất | -0.0399 | 0.961 | Giảm rủi ro |
| Biến động dư nợ 6 tháng | +0.0370 | 1.038 | Tăng rủi ro |
| Trình độ học vấn = 3 | -0.0178 | 0.982 | Giảm rủi ro |
| Dư nợ hóa đơn trung bình 6 tháng | +0.0102 | 1.010 | Tăng rủi ro |
| Trình độ học vấn = 2 | -0.0016 | 0.998 | Giảm rủi ro |

## 5. Giới hạn

- Dữ liệu phản ánh khách hàng tại Đài Loan năm 2005, không đại diện cho danh mục hiện tại.
- Dữ liệu không có thời điểm nộp hồ sơ nên chưa kiểm định ngoài thời gian.
- Ngưỡng 0,5 được chọn vì đơn giản và dễ trình bày, chưa tối ưu theo chi phí kinh doanh.
- Hệ số cho biết mối liên hệ trong mô hình, không chứng minh quan hệ nhân quả.
- Trước khi sử dụng thực tế phải huấn luyện lại trên dữ liệu nội bộ.
