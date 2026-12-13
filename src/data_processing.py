from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


COLUMN_MAP = {
    "ID": "customer_id",
    "LIMIT_BAL": "limit_balance",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_status_1",
    "PAY_2": "pay_status_2",
    "PAY_3": "pay_status_3",
    "PAY_4": "pay_status_4",
    "PAY_5": "pay_status_5",
    "PAY_6": "pay_status_6",
    **{f"BILL_AMT{i}": f"bill_amount_{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"payment_amount_{i}" for i in range(1, 7)},
    "default payment next month": "default_next_month",
}

RAW_INPUT_COLUMNS = [
    "limit_balance",
    "education",
    *[f"pay_status_{i}" for i in range(1, 7)],
    *[f"bill_amount_{i}" for i in range(1, 7)],
    *[f"payment_amount_{i}" for i in range(1, 7)],
]

NUMERIC_FEATURES = [
    "limit_balance",
    "pay_status_1",
    "average_bill_6m",
    "average_payment_6m",
    "bill_trend_6m",
    "maximum_delay_6m",
    "months_delayed_6m",
    "latest_utilization",
    "payment_to_bill_ratio_6m",
]
CATEGORICAL_FEATURES = ["education"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


FEATURE_LABELS = {
    "limit_balance": "Hạn mức tín dụng",
    "education": "Trình độ học vấn",
    "average_bill_6m": "Dư nợ hóa đơn trung bình 6 tháng",
    "average_payment_6m": "Khoản thanh toán trung bình 6 tháng",
    "bill_trend_6m": "Biến động dư nợ 6 tháng",
    "maximum_delay_6m": "Mức trễ hạn lớn nhất 6 tháng",
    "months_delayed_6m": "Số tháng có trễ hạn",
    "latest_utilization": "Tỷ lệ sử dụng hạn mức gần nhất",
    "payment_to_bill_ratio_6m": "Tỷ lệ thanh toán trên dư nợ 6 tháng",
    **{f"pay_status_{i}": f"Trạng thái thanh toán tháng {i}" for i in range(1, 7)},
}


def read_and_clean_source(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, header=1, engine="xlrd")
    unknown = sorted(set(frame.columns).difference(COLUMN_MAP))
    if unknown:
        raise ValueError(f"Cột không mong đợi trong dữ liệu gốc: {unknown}")
    clean = frame.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())].copy()
    for column in clean.columns:
        clean[column] = pd.to_numeric(clean[column], errors="raise")

    clean["education"] = clean["education"].replace({0: 4, 5: 4, 6: 4})
    clean["marriage"] = clean["marriage"].replace({0: 3})
    clean = clean.astype({"customer_id": "int64", "default_next_month": "int8"})

    if clean["customer_id"].duplicated().any():
        raise ValueError("customer_id bị trùng")
    if clean.isna().any().any():
        raise ValueError("Dữ liệu còn giá trị thiếu sau khi làm sạch")
    if not set(clean["default_next_month"].unique()).issubset({0, 1}):
        raise ValueError("Nhãn phải chỉ gồm 0 và 1")
    if (clean["limit_balance"] <= 0).any():
        raise ValueError("Hạn mức tín dụng phải lớn hơn 0")
    return clean


def validate_external_data(frame: pd.DataFrame) -> None:
    missing = sorted(set(RAW_INPUT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Dữ liệu mới thiếu các cột: {missing}")
    for column in RAW_INPUT_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Cột {column} có giá trị không phải số hoặc bị thiếu")
    if (pd.to_numeric(frame["limit_balance"]) <= 0).any():
        raise ValueError("Hạn mức tín dụng phải lớn hơn 0")


def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    validate_external_data(frame)
    source = frame.copy()
    for column in RAW_INPUT_COLUMNS:
        source[column] = pd.to_numeric(source[column], errors="raise")

    bill_columns = [f"bill_amount_{i}" for i in range(1, 7)]
    payment_columns = [f"payment_amount_{i}" for i in range(1, 7)]
    status_columns = [f"pay_status_{i}" for i in range(1, 7)]

    features = source[["limit_balance", "education", "pay_status_1"]].copy()
    features["average_bill_6m"] = source[bill_columns].mean(axis=1)
    features["average_payment_6m"] = source[payment_columns].mean(axis=1)
    features["bill_trend_6m"] = source["bill_amount_1"] - source["bill_amount_6"]
    features["maximum_delay_6m"] = source[status_columns].max(axis=1)
    features["months_delayed_6m"] = (source[status_columns] > 0).sum(axis=1)
    features["latest_utilization"] = (
        source["bill_amount_1"] / source["limit_balance"].clip(lower=1)
    ).clip(lower=-2, upper=5)
    positive_bill = source[bill_columns].clip(lower=0).sum(axis=1)
    features["payment_to_bill_ratio_6m"] = (
        source[payment_columns].sum(axis=1) / positive_bill.clip(lower=1)
    ).clip(lower=0, upper=10)

    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Đặc trưng có giá trị không hữu hạn")
    return features[MODEL_FEATURES]

