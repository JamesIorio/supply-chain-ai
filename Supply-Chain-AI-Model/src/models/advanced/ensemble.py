from __future__ import annotations

from sklearn.ensemble import VotingClassifier

from src.models.advanced.xgboost import build_xgboost_pipeline
from src.models.baseline.logistic_regression import (
    build_logistic_regression_pipeline,
)


def build_xgboost_logistic_ensemble(
    feature_columns: list[str],
    *,
    xgboost_weight: float = 0.7,
    logistic_regression_weight: float = 0.3,
) -> VotingClassifier:
    """Build a soft-voting ensemble of XGBoost and logistic regression."""
    if xgboost_weight < 0 or logistic_regression_weight < 0:
        raise ValueError("Ensemble weights must be non-negative.")
    if xgboost_weight + logistic_regression_weight <= 0:
        raise ValueError("At least one ensemble weight must be positive.")

    return VotingClassifier(
        estimators=[
            ("xgboost", build_xgboost_pipeline(feature_columns)),
            (
                "logistic_regression",
                build_logistic_regression_pipeline(feature_columns),
            ),
        ],
        voting="soft",
        weights=[xgboost_weight, logistic_regression_weight],
        n_jobs=1,
    )
