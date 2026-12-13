from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_processing import CATEGORICAL_FEATURES, FEATURE_LABELS, NUMERIC_FEATURES


@dataclass
class ModelBundle:
    pipeline: Pipeline
    threshold: float
    selected_alpha: float


def build_pipeline(alpha_value: float, seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "education",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                drop="first",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    classifier = LogisticRegression(
        alpha=alpha_value,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


def train_and_select_alpha(
    train_features: pd.DataFrame,
    train_target: np.ndarray,
    validation_features: pd.DataFrame,
    validation_target: np.ndarray,
    seed: int,
) -> tuple[Pipeline, float, pd.DataFrame]:
    rows = []
    fitted: dict[float, Pipeline] = {}
    for alpha_value in [0.01, 0.1, 1.0, 10.0]:
        pipeline = build_pipeline(alpha_value, seed)
        pipeline.fit(train_features, train_target)
        probability = pipeline.predict_proba(validation_features)[:, 1]
        rows.append(
            {
                "alpha": alpha_value,
                "validation_roc_auc": roc_auc_score(validation_target, probability),
                "validation_brier": brier_score_loss(validation_target, probability),
                "validation_log_loss": log_loss(validation_target, probability),
            }
        )
        fitted[alpha_value] = pipeline

    comparison = pd.DataFrame(rows).sort_values(["validation_log_loss", "alpha"])
    selected_alpha = float(comparison.iloc[0]["alpha"])
    return fitted[selected_alpha], selected_alpha, comparison.reset_index(drop=True)


def coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]
    rows = []
    for name, coefficient in zip(names, coefficients):
        if name.startswith("education_"):
            level = name.split("_")[-1]
            label = f"Trình độ học vấn = {level}"
        else:
            label = FEATURE_LABELS.get(name, name)
        rows.append(
            {
                "feature": name,
                "feature_label": label,
                "coefficient": float(coefficient),
                "odds_ratio": float(np.exp(coefficient)),
                "direction": "Tăng rủi ro" if coefficient > 0 else "Giảm rủi ro",
            }
        )
    return pd.DataFrame(rows).sort_values("coefficient", key=lambda value: value.abs(), ascending=False)


def explain_one(pipeline: Pipeline, features: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["model"]
    transformed = np.asarray(preprocessor.transform(features))[0]
    names = preprocessor.get_feature_names_out()
    contributions = transformed * classifier.coef_[0]
    rows = []
    for name, value in zip(names, contributions):
        if name.startswith("education_"):
            label = f"Trình độ học vấn = {name.split('_')[-1]}"
        else:
            label = FEATURE_LABELS.get(name, name)
        rows.append(
            {
                "feature": name,
                "feature_label": label,
                "log_odds_contribution": float(value),
                "effect": "Tăng rủi ro" if value > 0 else "Giảm rủi ro",
            }
        )
    return (
        pd.DataFrame(rows)
        .assign(abs_effect=lambda data: data["log_odds_contribution"].abs())
        .sort_values("abs_effect", ascending=False)
        .head(top_n)
        .drop(columns="abs_effect")
    )

