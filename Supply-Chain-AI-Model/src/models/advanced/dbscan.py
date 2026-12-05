from __future__ import annotations

from math import isfinite

from sklearn.cluster import DBSCAN
from sklearn.pipeline import Pipeline

from src.models.baseline.preprocessing import build_preprocessor

def build_dbscan_pipeline(
    feature_columns: list[str],
    *,
    eps: float = 0.8,
    min_samples: int = 10,
    metric: str = "euclidean",
) -> Pipeline:
    """Build a DBSCAN clustering pipeline with train-fitted preprocessing."""

    if not feature_columns:
        raise ValueError("Feature columns list cannot be empty.")

    if eps <= 0:
        raise ValueError("Epsilon must be positive.")

    if min_samples <= 0:
        raise ValueError("Minimum samples must be positive.")

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=True)
            ),
            (
                "dbscan",
                DBSCAN(
                    eps=eps,
                    min_samples=min_samples,
                    metric=metric,
                    algorithm="auto",
                    n_jobs=-1,
                ),
            ),
        ]
    )