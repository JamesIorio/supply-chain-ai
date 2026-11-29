from __future__ import annotations

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


CATEGORICAL_FEATURES = {
    "Shipping Mode",
    "Category Name",
    "Department Name",
    "Order Country",
    "Order Region",
    "Market",
    "Order State",
    "Order City",
    "Customer Country",
    "Customer State",
    "Customer City",
    "Customer Segment",
    "Category Id",
    "Product Category Id",
}


class CatBoostInputPreprocessor(BaseEstimator, TransformerMixin):
    """Preserve categorical columns and replace missing categories explicitly."""

    def __init__(self, categorical_features: list[str]):
        self.categorical_features = categorical_features

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = X.copy()
        for column in self.categorical_features:
            if column in transformed.columns:
                transformed[column] = (
                    transformed[column]
                    .astype("string")
                    .fillna("__MISSING__")
                    .astype(str)
                )
        return transformed


def build_catboost_pipeline(feature_columns: list[str]) -> Pipeline:
    """Build CatBoost classifier with native handling for categorical inputs."""
    categorical_features = [
        column for column in feature_columns
        if column in CATEGORICAL_FEATURES
    ]

    return Pipeline(
        steps=[
            (
                "preprocessor",
                CatBoostInputPreprocessor(categorical_features),
            ),
            (
                "classifier",
                CatBoostClassifier(
                    iterations=600,
                    depth=6,
                    learning_rate=0.05,
                    loss_function="Logloss",
                    eval_metric="AUC",
                    cat_features=categorical_features,
                    random_seed=42,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=-1,
                ),
            ),
        ]
    )
