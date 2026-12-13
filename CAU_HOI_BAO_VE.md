# Câu hỏi thường gặp khi bảo vệ

## Tại sao chọn hồi quy logistic?

Vì mục tiêu chỉ có hai lớp 0/1. Logistic trả về xác suất, có hệ số dễ giải thích và phù hợp với đồ án cơ sở.

## Điều chuẩn L2 dùng để làm gì?

L2 phạt bình phương hệ số, hạn chế hệ số quá lớn, giảm quá khớp và ổn định mô hình khi các biến tương quan.

## Alpha có ý nghĩa gì?

Alpha là độ mạnh điều chuẩn. Alpha càng lớn thì L2 càng mạnh. `l1_ratio=0` xác định L2 thuần. Project chọn alpha bằng tập thẩm định.

## Tại sao chuẩn hóa dữ liệu?

Các biến có thang đo khác nhau. Chuẩn hóa giúp L2 tác động công bằng giữa các biến và giúp thuật toán hội tụ ổn định.

## Vì sao chia 64/16/20?

64% dùng khớp mô hình, 16% chọn alpha và 20% giữ độc lập để đánh giá cuối. Tổng dữ liệu phát triển là 80%.

## Vì sao chia phân tầng?

Tỷ lệ vỡ nợ khoảng 22%. Chia phân tầng giữ tỷ lệ này gần giống nhau trong ba tập.

## Có rò rỉ dữ liệu không?

Không. Điền thiếu, chuẩn hóa và one-hot nằm trong Pipeline, chỉ học tham số từ dữ liệu huấn luyện. Tập kiểm tra không dùng để chọn alpha.

## Tại sao ngưỡng là 0,5?

Đây là ngưỡng cơ bản và dễ giải thích. Trong thực tế cần chọn ngưỡng theo chi phí bỏ sót và cảnh báo nhầm.

## Tại sao độ nhạy chỉ khoảng 28%?

Vì ngưỡng 0,5 khá cao trong khi tỷ lệ vỡ nợ chỉ khoảng 22%. Mô hình ít cảnh báo nhầm nhưng bỏ sót nhiều ca. Có thể giảm ngưỡng trên tập thẩm định nếu ưu tiên phát hiện vỡ nợ.

## ROC-AUC 0,727 nghĩa là gì?

Mô hình có khoảng 72,7% khả năng xếp một khách hàng vỡ nợ cao hơn một khách hàng không vỡ nợ được chọn ngẫu nhiên.

## Điểm Brier là gì?

Là trung bình bình phương sai số giữa xác suất và kết quả 0/1. Điểm càng thấp càng tốt.

## Giải thích hệ số thế nào?

Hệ số dương làm log-odds vỡ nợ tăng; hệ số âm làm giảm. Odds ratio bằng `exp(hệ số)`.

## Tại sao có hệ số nhỏ trái trực giác?

Các biến tài chính có thể tương quan. Hệ số thể hiện ảnh hưởng còn lại khi giữ các biến khác cố định và không chứng minh quan hệ nhân quả.

## Hạn chế lớn nhất là gì?

Dataset thuộc Đài Loan năm 2005, không có thời điểm hồ sơ để kiểm định ngoài thời gian và không đại diện cho danh mục hiện tại.

