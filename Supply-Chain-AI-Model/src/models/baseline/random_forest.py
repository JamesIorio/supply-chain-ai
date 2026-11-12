from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.models.baseline.preprocessing import build_preprocessor

def build_random_forest_pipeline(
        feature_columns: list[str],
        n_estimators: int = 200,
) -> Pipeline:

    """Build preprocessing and Random Forest as one fitted pipeline."""

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=False),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    