from __future__ import annotations

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.models.baseline.preprocessing import build_preprocessor


def build_knn_pipeline(
        feature_columns: list[str],
        n_neighbors: int = 15,
        weights: str = "uniform",
        p: int = 2,
) -> Pipeline:
    """Build train-fitted scaling, encoding, and K-nearest neighbors."""
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be positive.")
    if weights not in {"uniform", "distance"}:
        raise ValueError("weights must be 'uniform' or 'distance'.")
    if p not in {1, 2}:
        raise ValueError("p must be 1 (Manhattan) or 2 (Euclidean).")

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=True),
            ),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    algorithm="brute",
                    p=p,
                    n_jobs=1,
                ),
            ),
        ]
    )
