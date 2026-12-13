from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_classifier(
    target: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return {
        "n": int(len(target)),
        "defaults": int(target.sum()),
        "default_rate": float(target.mean()),
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
        "brier_score": float(brier_score_loss(target, probability)),
        "log_loss": float(log_loss(target, probability)),
        "threshold": threshold,
        "precision": float(precision_score(target, prediction, zero_division=0)),
        "recall": float(recall_score(target, prediction, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "f1": float(f1_score(target, prediction, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def risk_groups(target: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": target, "probability": probability})
    frame["risk_group"] = pd.qcut(
        frame["probability"].rank(method="first"),
        10,
        labels=range(1, 11),
    ).astype(int)
    return (
        frame.groupby("risk_group", observed=True)
        .agg(
            n=("actual", "size"),
            actual_default_rate=("actual", "mean"),
            average_probability=("probability", "mean"),
        )
        .reset_index()
        .sort_values("risk_group", ascending=False)
    )

