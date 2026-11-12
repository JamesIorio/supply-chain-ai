from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from src.models.baseline.pca import (
    build_pca_knn_pipeline,
    build_pca_logistic_regression_pipeline,
    build_pca_random_forest_pipeline,
)
from src.pipelines.export_pca_diagnostics import (
    build_loadings_table,
    build_projection_table,
    build_variance_table,
    fit_numeric_pca,
)
from src.pipelines.train_baselines import MODEL_BUILDERS

FEATURES = [
    "Order Item Quantity",
    "Order Item Product Price",
    "Sales",
    "order_month",
    "Shipping Mode",
]

PCA_BUILDERS = {
    "pca_logistic_regression": build_pca_logistic_regression_pipeline,
    "pca_knn": build_pca_knn_pipeline,
    "pca_random_forest": build_pca_random_forest_pipeline,
}


def make_frame(rows: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Order Item Quantity": rng.integers(1, 6, rows).astype(float),
            "Order Item Product Price": rng.normal(50 + shift, 10, rows),
            "Sales": rng.normal(200 + shift, 40, rows),
            "order_month": rng.integers(1, 13, rows).astype(float),
            "Shipping Mode": rng.choice(["Air", "Ground", "Ship"], rows),
        }
    )


def numeric_pca_step(model):
    transformer = model.named_steps["preprocessor"].named_transformers_["numeric_pca"]
    return transformer.named_steps["pca"], transformer.named_steps["scaler"]


@pytest.mark.parametrize("name", PCA_BUILDERS)
def test_pca_models_are_registered_and_predict_probabilities(name: str) -> None:
    assert name in MODEL_BUILDERS
    train = make_frame(120, seed=0)
    y_train = np.tile([0, 1], 60)

    model = PCA_BUILDERS[name](FEATURES).fit(train, y_train)
    scores = model.predict_proba(make_frame(20, seed=1))

    assert scores.shape == (20, 2)
    np.testing.assert_allclose(scores.sum(axis=1), 1)


def test_pca_is_fit_on_train_only_and_not_changed_by_validation() -> None:
    train = make_frame(150, seed=0)
    y_train = np.tile([0, 1], 75)
    extreme_validation = make_frame(40, seed=2, shift=5000.0)

    model = build_pca_logistic_regression_pipeline(FEATURES).fit(train, y_train)
    pca, scaler = numeric_pca_step(model)
    components_before = pca.components_.copy()
    mean_before = scaler.mean_.copy()

    model.predict_proba(extreme_validation)

    np.testing.assert_array_equal(pca.components_, components_before)
    np.testing.assert_array_equal(scaler.mean_, mean_before)
    assert pca.n_samples_ == len(train)
    np.testing.assert_allclose(scaler.mean_[0], train["Order Item Quantity"].mean())


def test_pca_only_sees_numeric_columns_and_categoricals_skip_it() -> None:
    train = make_frame(100, seed=0)
    model = build_pca_logistic_regression_pipeline(FEATURES).fit(
        train, np.tile([0, 1], 50)
    )
    preprocessor = model.named_steps["preprocessor"]
    pca, _ = numeric_pca_step(model)

    assert isinstance(pca, PCA)
    assert pca.n_features_in_ == 4  # four numeric columns; Shipping Mode excluded
    assert "categorical" in preprocessor.named_transformers_


def test_pca_classifier_matches_the_baseline_settings() -> None:
    from src.models.baseline.knn import build_knn_pipeline
    from src.models.baseline.logistic_regression import build_logistic_regression_pipeline
    from src.models.baseline.random_forest import build_random_forest_pipeline

    pairs = [
        (build_pca_logistic_regression_pipeline, build_logistic_regression_pipeline),
        (build_pca_knn_pipeline, build_knn_pipeline),
        (build_pca_random_forest_pipeline, build_random_forest_pipeline),
    ]
    for pca_builder, baseline_builder in pairs:
        pca_params = pca_builder(FEATURES).named_steps["classifier"].get_params()
        base_params = baseline_builder(FEATURES).named_steps["classifier"].get_params()
        assert pca_params == base_params


def test_export_tables_have_the_columns_the_plot_code_expects() -> None:
    train = make_frame(200, seed=0)
    y_train = pd.Series(np.tile([0, 1], 100))

    numeric_columns, pca, projected = fit_numeric_pca(train, FEATURES)
    variance = build_variance_table(pca)
    loadings = build_loadings_table(pca, numeric_columns)
    projection = build_projection_table(projected, y_train, sample_size=50, random_state=42)

    assert {"component", "explained_variance_ratio"} <= set(variance.columns)
    assert variance["cumulative_explained_variance"].iloc[-1] == pytest.approx(1.0)
    assert {"component", "feature", "loading"} <= set(loadings.columns)
    assert len(loadings) == len(numeric_columns) ** 2
    assert {"PC1", "PC2", "is_late"} <= set(projection.columns)
    assert len(projection) == 50


def test_export_needs_at_least_two_numeric_features() -> None:
    with pytest.raises(ValueError, match="at least two"):
        fit_numeric_pca(make_frame(50, seed=0), ["Sales", "Shipping Mode"])
