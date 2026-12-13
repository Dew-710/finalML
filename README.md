# finalML - Dự đoán xác suất vỡ nợ

Đồ án cơ sở sử dụng một mô hình **hồi quy logistic có điều chuẩn L2** để dự đoán xác suất khách hàng vỡ nợ trong tháng tiếp theo.

## Thiết kế

- Bộ dữ liệu: UCI Default of Credit Card Clients, 30.000 hồ sơ.
- Chia dữ liệu: 64% huấn luyện, 16% thẩm định, 20% kiểm tra.
- Chỉ sử dụng hồi quy logistic L2 để dễ giải thích.
- Chọn `alpha` trên tập thẩm định theo mất mát logarit.
- Huấn luyện mô hình cuối trên toàn bộ 80% dữ liệu phát triển.
- Ngưỡng cảnh báo: 0,5.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Huấn luyện

```powershell
python scripts\huan_luyen.py
```

Model được lưu tại:

```text
artifacts/mo_hinh_logistic_l2.joblib
```

## Dự đoán một khách hàng mới

Sửa đúng một dòng trong:

```text
data/input/khach_hang_moi.csv
```

Sau đó chạy:

```powershell
python scripts\du_doan.py
```

Chương trình trả về xác suất vỡ nợ, kết luận cảnh báo và năm yếu tố ảnh hưởng lớn nhất. Kết quả cũng được lưu tại `artifacts/du_doan_moi_nhat.csv`.

## Kết quả hiện tại

- ROC-AUC: 0,727.
- Điểm Brier: 0,144.
- Độ chính xác cảnh báo: 65,0%.
- Độ nhạy: 28,1%.
- Độ đặc hiệu: 95,7%.
- Alpha được chọn: 10.

## Cấu trúc chính

```text
src/data_processing.py    Làm sạch và tạo đặc trưng
src/modeling.py           Hồi quy logistic L2 và giải thích hệ số
src/evaluation.py         Chỉ số đánh giá
src/plots.py              Biểu đồ tiếng Việt
scripts/huan_luyen.py     Huấn luyện mô hình
scripts/du_doan.py        Dự đoán khách hàng mới
BAO_CAO_PHUONG_PHAP.md    Phương pháp chi tiết
CAU_HOI_BAO_VE.md         Câu hỏi bảo vệ thường gặp
reports/BAO_CAO_KET_QUA.md Kết quả sau huấn luyện
```

## Lưu ý

Đây là project học tập. Dataset thuộc Đài Loan năm 2005; không dùng model này trực tiếp cho quyết định tín dụng thực tế.

"# finalML" 
