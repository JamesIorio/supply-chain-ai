from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.baseline.preprocessing import build_preprocessor

def build_logistic_regression_pipeline(
        feature_columns: list[str],
) -> Pipeline:
    """Preprocessing and Logistic Regression as one train-fitted pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=True)
             ),
            (
                "classifier",
                LogisticRegression(max_iter=2000, random_state=42)
            ),
        ]
    )
                