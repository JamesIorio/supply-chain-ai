from __future__ import annotations

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.models.baseline.preprocessing import build_preprocessor

def build_xgboost_pipeline(
        feature_columns: list[str],
        *,
        n_estimators: int = 600,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        min_child_weight: float = 5.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
) -> Pipeline:
    """Build an order-time late-delivery classifier with train-fitted preprocessing."""

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=False)
            ),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    min_child_weight=min_child_weight,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    reg_lambda=reg_lambda,
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )





