from __future__ import annotations

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.models.baseline.preprocessing import build_preprocessor


def build_kmeans_pipeline(
        feature_columns: list[str],
        n_clusters: int = 3,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300,
) -> Pipeline:
    """Build train-fitted preprocessing and unsupervised K-means."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_columns, scale_numeric=True),
            ),
            (
                "clusterer",
                KMeans(
                    n_clusters=n_clusters,
                    random_state=random_state,
                    n_init=n_init,
                    max_iter=max_iter,
                    algorithm="lloyd",
                ),
            ),
        ]
    )
