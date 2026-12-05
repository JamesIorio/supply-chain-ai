from __future__ import annotations

from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.models.baseline.preprocessing import build_preprocessor


def build_svm_pipeline(
    feature_columns: list[str],
    *,
    c: float = 1.0,
    class_weight: str | None = None,
) -> Pipeline:
    """Build train-fitted preprocessing and a linear SVM classifier."""
    if c <= 0:
        raise ValueError("c must be positive.")
    if class_weight not in {None, "balanced"}:
        raise ValueError("class_weight must be None or 'balanced'.")

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns, scale_numeric=True)),
            (
                "classifier",
                LinearSVC(
                    C=c,
                    class_weight=class_weight,
                    max_iter=20000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_rbf_svm_pipeline(
    feature_columns: list[str],
    *,
    c: float = 1.0,
    class_weight: str | None = None,
    gamma: float = 0.1,
    n_components: int = 128,
) -> Pipeline:
    """Build train-fitted preprocessing, approximate RBF features, and a linear SVM."""
    if c <= 0:
        raise ValueError("c must be positive.")
    if class_weight not in {None, "balanced"}:
        raise ValueError("class_weight must be None or 'balanced'.")
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    if n_components < 1:
        raise ValueError("n_components must be positive.")

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns, scale_numeric=True)),
            (
                "rbf_features",
                RBFSampler(
                    gamma=gamma,
                    n_components=n_components,
                    random_state=42,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    C=c,
                    class_weight=class_weight,
                    max_iter=20000,
                    random_state=42,
                ),
            ),
        ]
    )