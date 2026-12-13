from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import create_features, read_and_clean_source  # noqa: E402
from src.evaluation import evaluate_binary_classifier, risk_groups  # noqa: E402
from src.modeling import (  # noqa: E402
    ModelBundle,
    build_pipeline,
    coefficient_table,
    train_and_select_alpha,
)
from src.plots import (  # noqa: E402
    plot_coefficients,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_target_distribution,
)
from src.reporting import write_result_report  # noqa: E402


SEED = 42
THRESHOLD = 0.5


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    raw_path = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
    processed_path = PROJECT_ROOT / "data" / "processed" / "credit_default_clean.csv"
    artifacts = PROJECT_ROOT / "artifacts"
    figures = artifacts / "figures"
    reports = PROJECT_ROOT / "reports"
    for directory in [processed_path.parent, artifacts, figures, reports]:
        directory.mkdir(parents=True, exist_ok=True)

    clean = read_and_clean_source(raw_path)
    clean.to_csv(processed_path, index=False)

    development, test = train_test_split(
        clean,
        test_size=0.20,
        random_state=SEED,
        stratify=clean["default_next_month"],
    )
    train, validation = train_test_split(
        development,
        test_size=0.20,
        random_state=SEED,
        stratify=development["default_next_month"],
    )

    assignments = pd.concat(
        [
            train[["customer_id"]].assign(split="huan_luyen"),
            validation[["customer_id"]].assign(split="tham_dinh"),
            test[["customer_id"]].assign(split="kiem_tra"),
        ]
    ).sort_values("customer_id")
    assignments.to_csv(artifacts / "phan_chia_du_lieu.csv", index=False)

    x_train = create_features(train)
    y_train = train["default_next_month"].to_numpy()
    x_validation = create_features(validation)
    y_validation = validation["default_next_month"].to_numpy()
    x_development = create_features(development)
    y_development = development["default_next_month"].to_numpy()
    x_test = create_features(test)
    y_test = test["default_next_month"].to_numpy()

    _, selected_alpha, comparison = train_and_select_alpha(
        x_train,
        y_train,
        x_validation,
        y_validation,
        seed=SEED,
    )
    comparison.to_csv(artifacts / "so_sanh_muc_dieu_chuan.csv", index=False)

    final_pipeline = build_pipeline(selected_alpha, SEED)
    final_pipeline.fit(x_development, y_development)
    test_probability = final_pipeline.predict_proba(x_test)[:, 1]
    metrics = evaluate_binary_classifier(y_test, test_probability, THRESHOLD)
    coefficients = coefficient_table(final_pipeline)

    bundle = ModelBundle(
        pipeline=final_pipeline,
        threshold=THRESHOLD,
        selected_alpha=selected_alpha,
    )
    joblib.dump(bundle, artifacts / "mo_hinh_logistic_l2.joblib")

    predictions = test[["customer_id", "default_next_month"]].copy()
    predictions["probability_default"] = test_probability
    predictions["prediction"] = (test_probability >= THRESHOLD).astype(int)
    predictions.to_csv(artifacts / "du_doan_tap_kiem_tra.csv", index=False)
    coefficients.to_csv(artifacts / "he_so_mo_hinh.csv", index=False)
    risk_groups(y_test, test_probability).to_csv(artifacts / "phan_nhom_rui_ro.csv", index=False)

    payload = {
        "dataset_rows": len(clean),
        "default_rate": float(clean["default_next_month"].mean()),
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "selected_alpha": selected_alpha,
        "threshold": THRESHOLD,
        "test_metrics": metrics,
    }
    (artifacts / "ket_qua.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_target_distribution(clean["default_next_month"], figures / "01_phan_bo_muc_tieu.png")
    plot_roc_curve(y_test, test_probability, float(metrics["roc_auc"]), figures / "02_duong_roc.png")
    plot_coefficients(coefficients, figures / "03_he_so_mo_hinh.png")
    plot_confusion_matrix(metrics, figures / "04_ma_tran_nham_lan.png")
    write_result_report(
        reports / "BAO_CAO_KET_QUA.md",
        selected_alpha,
        metrics,
        coefficients,
        comparison,
    )

    print("HUẤN LUYỆN HOÀN TẤT")
    print(f"- Số dòng dữ liệu: {len(clean):,}")
    print(f"- Huấn luyện: {len(train):,}; thẩm định: {len(validation):,}; kiểm tra: {len(test):,}")
    print(f"- Alpha được chọn: {selected_alpha:g}")
    print(f"- ROC-AUC kiểm tra: {float(metrics['roc_auc']):.3f}")
    print(f"- Điểm Brier: {float(metrics['brier_score']):.3f}")
    print(f"- Model: {artifacts / 'mo_hinh_logistic_l2.joblib'}")


if __name__ == "__main__":
    main()

