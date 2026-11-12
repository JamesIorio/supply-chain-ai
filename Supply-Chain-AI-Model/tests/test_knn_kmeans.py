from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans

from src.data.leakage_checks import validate_feature_columns
from src.evals.clustering_metrics import metrics_from_fitted_kmeans
from src.models.baseline.k_means import build_kmeans_pipeline
from src.models.baseline.knn import build_knn_pipeline
from src.pipelines.dataco_modeling import (
    load_order_time_data,
    make_order_grouped_time_cv_splits,
    select_order_time_features,
)
from src.pipelines.train_kmeans import build_assignments, build_cluster_profiles
from src.pipelines.tune_knn import evaluate_model


def make_split_table() -> pd.DataFrame:
    rows = []
    for order in range(24):
        split_name = "train" if order < 16 else "validation" if order < 20 else "test"
        for item in range(2):
            rows.append(
                {
                    "order_id": order,
                    "source_row_id": order * 2 + item,
                    "order_timestamp": pd.Timestamp("2016-01-01") + pd.Timedelta(days=order),
                    "order_time_split": split_name,
                    "is_late": order % 2,
                    "delay_days": order % 2,
                    "Order Item Quantity": item + 1,
                }
            )
    return pd.DataFrame(rows)


def test_knn_fits_preprocessing_on_train_and_handles_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {"Order Item Quantity": [1.0, 2.0, 3.0, np.nan], "Shipping Mode": ["A", "A", "B", "B"]}
    )
    model = build_knn_pipeline(list(train_df), n_neighbors=3)
    model.fit(train_df, [0, 0, 1, 1])
    validation_df = pd.DataFrame({"Order Item Quantity": [10000.0], "Shipping Mode": ["C"]})
    numeric = model.named_steps["preprocessor"].named_transformers_["numeric"]
    original_mean = numeric.named_steps["scaler"].mean_.copy()
    scores = model.predict_proba(validation_df)
    np.testing.assert_allclose(scores.sum(axis=1), 1)
    np.testing.assert_allclose(original_mean, [2.0])
    np.testing.assert_allclose(numeric.named_steps["scaler"].mean_, original_mean)
    assert scores.shape == (1, 2)


def test_knn_evaluation_uses_positive_class_and_documented_threshold() -> None:
    train_df = pd.DataFrame({"Order Item Quantity": [0.0, 2.0]})
    model = build_knn_pipeline(list(train_df), n_neighbors=2).fit(train_df, [0, 1])
    validation_df = pd.DataFrame({"Order Item Quantity": [1.0, 1.1]})
    scores, predicted, probabilities, _ = evaluate_model(model, validation_df, pd.Series([0, 1]))
    np.testing.assert_allclose(probabilities, [0.5, 0.5])
    np.testing.assert_array_equal(predicted, [1, 1])
    assert scores["accuracy"] == 0.5


@pytest.mark.parametrize("column", ["is_late", "Days for shipping (real)", "Delivery Status"])
def test_forbidden_predictors_are_rejected(column: str) -> None:
    with pytest.raises(ValueError, match="Forbidden"):
        validate_feature_columns([column], {column})


def test_order_feature_selection_excludes_dispatch_and_external_data() -> None:
    columns = {
        "Order Item Quantity", "Shipping Mode", "order_hour", "dispatch_month",
        "dispatch_day_of_week", "order_to_dispatch_hours", "Sales", "temperature_c",
    }
    features, groups, excluded = select_order_time_features(columns, ["transactions"], ["Sales"])
    assert set(features) == {"Order Item Quantity", "Shipping Mode", "order_hour"}
    assert "order_timing" in groups
    assert "dispatch_month" in excluded
    with pytest.raises(ValueError, match="Unsupported"):
        select_order_time_features(columns, ["weather"], [])


def test_time_cv_keeps_orders_together_and_only_uses_training_rows() -> None:
    table = make_split_table()
    training = table.loc[table["order_time_split"].eq("train")].reset_index(drop=True)
    for train_rows, validation_rows in make_order_grouped_time_cv_splits(training, 3):
        train = training.iloc[train_rows]
        validation = training.iloc[validation_rows]
        assert set(train["order_id"]).isdisjoint(validation["order_id"])
        assert train["order_timestamp"].max() < validation["order_timestamp"].min()
        assert train["order_time_split"].eq("train").all()
        assert validation["order_time_split"].eq("train").all()
        assert train.groupby("order_id").size().eq(2).all()
        assert validation.groupby("order_id").size().eq(2).all()


def test_loader_rejects_split_orders_and_overlapping_times(tmp_path) -> None:
    table = make_split_table()
    path = tmp_path / "table.csv"
    table.to_csv(path, index=False)
    train, validation, manifest = load_order_time_data(path)
    assert len(train) == 32
    assert len(validation) == 8
    assert manifest["test_predictions_generated"] is False

    table.loc[0, "order_time_split"] = "validation"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="multiple splits"):
        load_order_time_data(path)

    table = make_split_table()
    table.loc[table["order_time_split"].eq("validation"), "order_timestamp"] = "2015-01-01"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="overlap"):
        load_order_time_data(path)


def test_kmeans_validation_predictions_do_not_refit_scaler() -> None:
    train_df = pd.DataFrame({"Order Item Quantity": [1.0, 1.1, 2.0, 2.1, 9.0, 9.1]})
    model = build_kmeans_pipeline(list(train_df), n_clusters=2).fit(train_df)
    numeric = model.named_steps["preprocessor"].named_transformers_["numeric"]
    original_mean = numeric.named_steps["scaler"].mean_.copy()
    labels = model.predict(pd.DataFrame({"Order Item Quantity": [10000.0]}))
    assert labels.shape == (1,)
    np.testing.assert_allclose(numeric.named_steps["scaler"].mean_, original_mean)


def test_sparse_and_dense_cluster_metrics_agree() -> None:
    values = np.array([[0, 0], [0, 1], [1, 0], [9, 9], [9, 10], [10, 9]], dtype=float)
    dense_model = KMeans(n_clusters=2, n_init=10, random_state=42).fit(values)
    sparse_model = KMeans(n_clusters=2, n_init=10, random_state=42).fit(csr_matrix(values))
    dense = metrics_from_fitted_kmeans(dense_model, values)
    sparse = metrics_from_fitted_kmeans(sparse_model, csr_matrix(values))
    for name in ("silhouette_score", "calinski_harabasz_score", "davies_bouldin_score"):
        np.testing.assert_allclose(dense[name], sparse[name], rtol=1e-6)


def test_sparse_metric_sample_has_a_dense_memory_limit() -> None:
    values = csr_matrix(
        (np.array([1.0, 2.0, 9.0, 10.0]), (np.arange(4), np.zeros(4, dtype=int))),
        shape=(4, 10000000),
    )
    model = SimpleNamespace(labels_=np.array([0, 0, 1, 1]), n_clusters=2, inertia_=1.0)
    with pytest.raises(ValueError, match="256 MiB"):
        metrics_from_fitted_kmeans(model, values)


def test_time_cv_rejects_single_class_folds() -> None:
    table = make_split_table()
    table["is_late"] = 0
    with pytest.raises(ValueError, match="both classes"):
        make_order_grouped_time_cv_splits(table, 3)


def test_assignments_preserve_source_alignment_and_profile_original_units() -> None:
    table = make_split_table().iloc[[3, 1, 6]].copy()
    labels = np.array([1, 0, 1])
    assignments = build_assignments(table, labels, "train")
    assert assignments["source_row_id"].tolist() == table["source_row_id"].tolist()
    np.testing.assert_array_equal(assignments["cluster"], labels)
    profiles = build_cluster_profiles(table, labels, ["Order Item Quantity"], "train")
    assert profiles["rows"].sum() == len(table)
    assert profiles["row_share"].sum() == 1.0
    with pytest.raises(ValueError, match="different lengths"):
        build_assignments(table, labels[:1], "train")
