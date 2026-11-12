from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.base import ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.baseline.knn import build_knn_pipeline
from src.models.baseline.logistic_regression import build_logistic_regression_pipeline
from src.models.baseline.preprocessing import NUMERIC_FEATURES
from src.models.baseline.random_forest import build_random_forest_pipeline


def build_pca_preprocessor(
        feature_columns: list[str],
        *,
        n_components: float | int = 0.95,
) -> ColumnTransformer:
    """Build train-fitted imputation, scaling, and PCA on numeric columns."""

    numeric_columns = [c for c in feature_columns if c in NUMERIC_FEATURES]
    categorical_columns = [c for c in feature_columns if c not in NUMERIC_FEATURES]

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric_pca",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=n_components, random_state=42)),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError("No numeric or categorical feature columns were selected.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pca_pipeline(
        feature_columns: list[str],
        classifier: ClassifierMixin,
) -> Pipeline:
    """Build train-fitted PCA preprocessing followed by any classifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_pca_preprocessor(feature_columns)),
            ("classifier", classifier),
        ]
    )


def build_pca_logistic_regression_pipeline(
        feature_columns: list[str],
) -> Pipeline:
    """Build train-fitted PCA preprocessing and Logistic Regression (same settings as baseline)."""
    logistic = build_logistic_regression_pipeline(feature_columns).named_steps["classifier"]
    return build_pca_pipeline(feature_columns, logistic)


def build_pca_knn_pipeline(feature_columns: list[str]) -> Pipeline:
    """Build train-fitted PCA preprocessing and KNN (same settings as KNN baseline)."""
    knn = build_knn_pipeline(feature_columns).named_steps["classifier"]
    return build_pca_pipeline(feature_columns, knn)


def build_pca_random_forest_pipeline(feature_columns: list[str]) -> Pipeline:
    """Build train-fitted PCA preprocessing and Random Forest (same settings as RF baseline)."""
    forest = build_random_forest_pipeline(feature_columns).named_steps["classifier"]
    return build_pca_pipeline(feature_columns, forest)
