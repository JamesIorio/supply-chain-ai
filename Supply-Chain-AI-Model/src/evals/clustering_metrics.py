from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def metrics_from_fitted_kmeans(
    fitted_model,
    transformed_training_data,
    sample_size: int = 3000,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Calculate metrics from an already fitted K-means model."""
    labels = np.asarray(fitted_model.labels_)
    X = transformed_training_data

    if X.shape[0] != len(labels):
        raise ValueError(
            "Pass the transformed rows used to fit this model, in the same order "
            "as fitted_model.labels_."
        )

    n_rows = X.shape[0]
    if n_rows < 3:
        raise ValueError("At least three rows are required for these metrics.")

    rng = np.random.default_rng(random_state)
    indices = rng.choice(
        n_rows,
        size=min(sample_size, n_rows),
        replace=False,
    )
    sample_labels = labels[indices]
    cluster_count = len(np.unique(sample_labels))

    result = {
        "k": int(fitted_model.n_clusters),
        "inertia": float(fitted_model.inertia_),
        "silhouette_score": float("nan"),
        "calinski_harabasz_score": float("nan"),
        "davies_bouldin_score": float("nan"),
        "metric_sample_size": int(len(indices)),
    }

    if 1 < cluster_count < len(sample_labels):
        X_sample = X[indices]
        result["silhouette_score"] = float(
            silhouette_score(X_sample, sample_labels)
        )
        # These two metrics require dense input. Convert only the sample.
        if issparse(X_sample):
            required_bytes = X_sample.shape[0] * X_sample.shape[1] * 8
            if required_bytes > 256 * 1024 * 1024:
                raise ValueError(
                    "The dense metric sample would exceed 256 MiB; "
                    "reduce sample_size or the selected feature set."
                )
            X_sample = X_sample.toarray()
        result["calinski_harabasz_score"] = float(
            calinski_harabasz_score(X_sample, sample_labels)
        )
        result["davies_bouldin_score"] = float(
            davies_bouldin_score(X_sample, sample_labels)
        )

    return result


def save_fitted_kmeans_metrics(
    fitted_models: list,
    transformed_training_data,
    output_path: Path,
    sample_size: int = 3000,
    random_state: int = 42,
) -> Path:
    """Calculate and save metrics for already fitted K-means models."""
    if not fitted_models:
        raise ValueError("Provide at least one fitted K-means model.")

    rows = [
        metrics_from_fitted_kmeans(
            model,
            transformed_training_data,
            sample_size=sample_size,
            random_state=random_state,
        )
        for model in fitted_models
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("k").to_csv(output_path, index=False)
    return output_path


def save_fitted_kmeans_assignments(
    fitted_model,
    y_true,
    output_path: Path,
) -> Path:
    """Save post-fit cluster/target pairs for descriptive cluster profiling."""
    labels = np.asarray(fitted_model.labels_)
    targets = np.asarray(y_true)
    if len(labels) != len(targets):
        raise ValueError("Cluster labels and y_true must contain the same rows.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"cluster": labels, "is_late": targets}
    ).to_csv(output_path, index=False)
    return output_path
