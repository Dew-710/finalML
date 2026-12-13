from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import create_features  # noqa: E402
from src.modeling import ModelBundle, explain_one  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Dự đoán xác suất vỡ nợ cho một khách hàng")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "input" / "khach_hang_moi.csv",
        help="CSV chứa đúng một dòng khách hàng",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "mo_hinh_logistic_l2.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "du_doan_moi_nhat.csv",
    )
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError("Chưa có model. Hãy chạy scripts/huan_luyen.py trước.")
    frame = pd.read_csv(args.input)
    if len(frame) != 1:
        raise ValueError("File đầu vào phải chứa đúng một dòng khách hàng")

    bundle: ModelBundle = joblib.load(args.model)
    features = create_features(frame)
    probability = float(bundle.pipeline.predict_proba(features)[0, 1])
    alert = probability >= bundle.threshold
    reasons = explain_one(bundle.pipeline, features, top_n=5)

    customer_id = frame.iloc[0].get("customer_id", "không có")
    result = pd.DataFrame(
        [
            {
                "customer_id": customer_id,
                "probability_default": probability,
                "threshold": bundle.threshold,
                "result": "Cảnh báo rủi ro" if alert else "Không cảnh báo",
                "top_reasons": "; ".join(
                    f"{row['feature_label']} ({row['log_odds_contribution']:+.3f})"
                    for _, row in reasons.iterrows()
                ),
            }
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print("KẾT QUẢ DỰ ĐOÁN")
    print(f"- Mã khách hàng: {customer_id}")
    print(f"- Xác suất vỡ nợ: {probability * 100:.2f}%")
    print(f"- Ngưỡng cảnh báo: {bundle.threshold * 100:.0f}%")
    print(f"- Kết luận: {'CẢNH BÁO RỦI RO' if alert else 'KHÔNG CẢNH BÁO'}")
    print("- Các yếu tố ảnh hưởng lớn nhất:")
    for _, row in reasons.iterrows():
        print(
            f"  {row['feature_label']}: {row['effect']} "
            f"({row['log_odds_contribution']:+.3f} log-odds)"
        )
    print(f"- File kết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()

