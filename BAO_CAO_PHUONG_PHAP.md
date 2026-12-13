# Phương pháp xây dựng mô hình dự đoán xác suất vỡ nợ

## 1. Bài toán

Mục tiêu là dự đoán xác suất một khách hàng sẽ vỡ nợ trong tháng tiếp theo.

Biến mục tiêu:

- `0`: không vỡ nợ.
- `1`: vỡ nợ.

Đây là bài toán phân loại nhị phân. Hồi quy logistic phù hợp vì đầu ra nằm trong khoảng từ 0 đến 1 và có thể giải thích bằng hệ số.

## 2. Bộ dữ liệu

Project sử dụng bộ **Default of Credit Card Clients** từ UCI:

- 30.000 khách hàng.
- Lịch sử thanh toán, hóa đơn và khoản thanh toán trong 6 tháng.
- Nhãn vỡ nợ trong tháng tiếp theo.
- Không có giá trị thiếu theo mô tả của UCI.

## 3. Làm sạch

Các bước:

1. Đổi tên cột về dạng thống nhất.
2. Chuyển tất cả giá trị sang kiểu số.
3. Gộp mã học vấn `0`, `5`, `6` vào nhóm `4 - khác`.
4. Gộp mã hôn nhân `0` vào nhóm `3 - khác`.
5. Kiểm tra ID không trùng.
6. Kiểm tra nhãn chỉ có `0` và `1`.
7. Kiểm tra hạn mức tín dụng lớn hơn 0.

Giới tính, tuổi và tình trạng hôn nhân không được đưa vào mô hình. Chúng không cần thiết cho mục tiêu minh họa và có thể gây khó giải thích về mặt công bằng.

## 4. Tạo đặc trưng

Đặc trưng đưa vào mô hình gồm:

- Hạn mức tín dụng.
- Trình độ học vấn.
- Trạng thái thanh toán của tháng gần nhất.
- Dư nợ hóa đơn trung bình 6 tháng.
- Khoản thanh toán trung bình 6 tháng.
- Biến động dư nợ giữa tháng mới nhất và tháng cũ nhất.
- Mức trễ hạn lớn nhất.
- Số tháng có trễ hạn.
- Tỷ lệ sử dụng hạn mức gần nhất.
- Tỷ lệ tổng thanh toán trên tổng dư nợ.

Các đặc trưng tổng hợp giúp mô hình đơn giản hơn so với đưa toàn bộ 12 cột hóa đơn và thanh toán vào trực tiếp.

## 5. Chia dữ liệu

Toàn bộ dữ liệu được chia phân tầng:

- 64% huấn luyện.
- 16% thẩm định.
- 20% kiểm tra.

64% và 16% tạo thành 80% dùng cho quá trình phát triển mô hình. 20% kiểm tra được giữ riêng đến bước cuối.

Tập thẩm định được dùng để chọn mức điều chuẩn `alpha`. Sau khi chọn `alpha`, mô hình được huấn luyện lại trên toàn bộ 80% rồi mới đánh giá 20% kiểm tra.

## 6. Tiền xử lý

Biến số được:

1. Điền thiếu bằng trung vị nếu dữ liệu mới bị thiếu trong tương lai.
2. Chuẩn hóa về trung bình 0 và độ lệch chuẩn 1.

Học vấn là biến phân loại nên được mã hóa one-hot. Nhóm học vấn `1` được bỏ ra làm nhóm tham chiếu; hệ số của các nhóm còn lại được hiểu là mức chênh lệch so với nhóm `1`.

Chuẩn hóa quan trọng vì L2 phạt bình phương hệ số. Nếu các biến có thang đo quá khác nhau thì mức phạt sẽ không công bằng.

## 7. Hồi quy logistic

Mô hình tính:

```text
z = b0 + b1*x1 + b2*x2 + ... + bn*xn
```

Sau đó chuyển thành xác suất bằng hàm sigmoid:

```text
p = 1 / (1 + exp(-z))
```

- `p` gần 1: rủi ro vỡ nợ cao.
- `p` gần 0: rủi ro vỡ nợ thấp.

## 8. Điều chuẩn L2

L2 thêm phần phạt:

```text
lambda * tổng(bi^2)
```

Mục đích:

- Hạn chế hệ số quá lớn.
- Giảm quá khớp.
- Ổn định mô hình khi các biến có tương quan.

Trong scikit-learn, project dùng trực tiếp tham số `alpha`:

- `alpha` nhỏ: điều chuẩn yếu.
- `alpha` lớn: điều chuẩn mạnh.

Project thử `alpha = 0.01, 0.1, 1, 10` và chọn giá trị có mất mát logarit thấp nhất trên tập thẩm định. `l1_ratio = 0` được đặt rõ ràng để dùng L2 thuần.

## 9. Ngưỡng phân loại

Project dùng ngưỡng `0,5`:

- Xác suất từ 50% trở lên: cảnh báo rủi ro.
- Xác suất dưới 50%: không cảnh báo.

Ngưỡng 0,5 được chọn vì đơn giản, phù hợp đồ án cơ sở và dễ giải thích. Trong dự án thực tế có thể chọn ngưỡng theo chi phí bỏ sót và cảnh báo nhầm.

## 10. Đánh giá

- ROC-AUC: khả năng xếp khách hàng vỡ nợ cao hơn khách hàng không vỡ nợ.
- Điểm Brier: sai số bình phương của xác suất; thấp hơn tốt hơn.
- Mất mát logarit: phạt mạnh dự đoán sai nhưng quá tự tin.
- Độ chính xác cảnh báo: trong số khách hàng bị cảnh báo, bao nhiêu người thực sự vỡ nợ.
- Độ nhạy: trong số người thực sự vỡ nợ, mô hình phát hiện được bao nhiêu.
- Độ đặc hiệu: trong số người không vỡ nợ, mô hình nhận diện đúng bao nhiêu.
- F1: trung bình điều hòa giữa độ chính xác cảnh báo và độ nhạy.

## 11. Giải thích hệ số

- Hệ số dương: làm log-odds và xác suất vỡ nợ tăng.
- Hệ số âm: làm log-odds và xác suất vỡ nợ giảm.
- `exp(hệ số)` là odds ratio.

Ví dụ, odds ratio bằng `1,20` nghĩa là odds vỡ nợ tăng khoảng 20% khi đặc trưng tăng một độ lệch chuẩn, nếu các biến khác giữ nguyên.

Hệ số chỉ phản ánh mối liên hệ trong dữ liệu, không chứng minh quan hệ nhân quả.

