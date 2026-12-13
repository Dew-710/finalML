from __future__ import annotations

from pathlib import Path

import pandas as pd


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_result_report(
    output: Path,
    selected_alpha: float,
    metrics: dict[str, float | int],
    coefficients: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    top_rows = "\n".join(
        f"| {row['feature_label']} | {row['coefficient']:+.4f} | {row['odds_ratio']:.3f} | {row['direction']} |"
        for _, row in coefficients.head(12).iterrows()
    )
    comparison_rows = "\n".join(
        f"| {row['alpha']:.2f} | {row['validation_roc_auc']:.3f} | {row['validation_brier']:.3f} | {row['validation_log_loss']:.3f} |"
        for _, row in comparison.sort_values("alpha").iterrows()
    )
    report = f"""# Báo cáo kết quả mô hình hồi quy logistic L2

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
{comparison_rows}

Giá trị được chọn: **alpha = {selected_alpha:g}**. `Alpha` càng lớn thì điều chuẩn L2 càng mạnh.

## 3. Kết quả trên tập kiểm tra

| Chỉ số | Kết quả |
|---|---:|
| Số hồ sơ kiểm tra | {int(metrics['n']):,} |
| Tỷ lệ vỡ nợ thực tế | {_pct(float(metrics['default_rate']))} |
| ROC-AUC | {float(metrics['roc_auc']):.3f} |
| Độ chính xác trung bình | {float(metrics['average_precision']):.3f} |
| Điểm Brier | {float(metrics['brier_score']):.3f} |
| Mất mát logarit | {float(metrics['log_loss']):.3f} |
| Độ chính xác cảnh báo | {_pct(float(metrics['precision']))} |
| Độ nhạy | {_pct(float(metrics['recall']))} |
| Độ đặc hiệu | {_pct(float(metrics['specificity']))} |
| F1 | {float(metrics['f1']):.3f} |

Ma trận nhầm lẫn tại ngưỡng 0,5:

| | Thực tế không vỡ nợ | Thực tế vỡ nợ |
|---|---:|---:|
| Không cảnh báo | {int(metrics['true_negative']):,} | {int(metrics['false_negative']):,} |
| Cảnh báo | {int(metrics['false_positive']):,} | {int(metrics['true_positive']):,} |

## 4. Giải thích hệ số

Sau khi chuẩn hóa biến số, hệ số dương làm xác suất vỡ nợ tăng; hệ số âm làm xác suất giảm. `odds ratio = exp(hệ số)`.

| Đặc trưng | Hệ số | Odds ratio | Chiều ảnh hưởng |
|---|---:|---:|---|
{top_rows}

## 5. Giới hạn

- Dữ liệu phản ánh khách hàng tại Đài Loan năm 2005, không đại diện cho danh mục hiện tại.
- Dữ liệu không có thời điểm nộp hồ sơ nên chưa kiểm định ngoài thời gian.
- Ngưỡng 0,5 được chọn vì đơn giản và dễ trình bày, chưa tối ưu theo chi phí kinh doanh.
- Hệ số cho biết mối liên hệ trong mô hình, không chứng minh quan hệ nhân quả.
- Trước khi sử dụng thực tế phải huấn luyện lại trên dữ liệu nội bộ.
"""
    output.write_text(report, encoding="utf-8")

