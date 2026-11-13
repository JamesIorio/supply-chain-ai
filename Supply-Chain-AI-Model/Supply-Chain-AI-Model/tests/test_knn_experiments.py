from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from src.models.baseline.knn import build_knn_pipeline
from src.pipelines.run_knn_experiments import (
    compare_configs,
    neighbor_probabilities,
    sample_order_rows,
)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_shared_neighbor_votes_match_sklearn(weights: str) -> None:
    train = pd.DataFrame({"Order Item Quantity": [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]})
    targets = np.array([0, 1, 0, 1, 1, 0])
    validation = pd.DataFrame({"Order Item Quantity": [0.0, 0.3, 1.6, 5.0]})
    model = build_knn_pipeline(list(train), n_neighbors=3, weights=weights).fit(train, targets)
    transformed = model.named_steps["preprocessor"].transform(validation)
    distances, positions = model.named_steps["classifier"].kneighbors(transformed)
    actual = neighbor_probabilities(distances, targets[positions], weights)
    np.testing.assert_allclose(actual, model.predict_proba(validation)[:, 1], atol=1e-14)
    assert actual[0] == 0.5 if weights == "distance" else actual[0] == pytest.approx(1 / 3)


def test_group_sampling_is_reproducible_and_keeps_all_order_items() -> None:
    frame = pd.DataFrame({"order_id": np.repeat(np.arange(20), 3), "source_row_id": np.arange(60)})
    eligible = np.arange(30)
    first = sample_order_rows(frame, eligible, 4, 42)
    second = sample_order_rows(frame, eligible, 4, 42)
    np.testing.assert_array_equal(first, second)
    assert set(first).issubset(eligible)
    assert frame.iloc[first].groupby("order_id").size().eq(3).all()
    assert len(first) == 12


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_sparse_neighbor_votes_match_sklearn(weights: str) -> None:
    train = pd.DataFrame(
        {"Order Item Quantity": np.arange(90, dtype=float),
         "Shipping Mode": [f"mode_{index % 30}" for index in range(90)],
         "Order Country": [f"country_{index % 21}" for index in range(90)]}
    )
    targets = np.arange(90) % 2
    validation = train.iloc[[2, 11, 35]].copy()
    validation.loc[validation.index[0], "Order Country"] = "unseen"
    model = build_knn_pipeline(list(train), n_neighbors=5, weights=weights).fit(train, targets)
    transformed = model.named_steps["preprocessor"].transform(validation)
    assert issparse(transformed)
    distances, positions = model.named_steps["classifier"].kneighbors(transformed)
    actual = neighbor_probabilities(distances, targets[positions], weights)
    np.testing.assert_allclose(actual, model.predict_proba(validation)[:, 1], atol=1e-14)


def test_cv_ranking_uses_mean_ap_and_reports_population_fold_sd() -> None:
    frame = pd.DataFrame(
        [
            {"config": name, "n_features": features, "n_neighbors": 31, "weights": "distance",
             "cv_average_precision": score}
            for name, features, scores in [("small", 2, [0.5, 0.75, 1.0]), ("large", 4, [0.75, 0.75, 0.75])]
            for score in scores
        ]
    )
    table = compare_configs(frame)
    assert table.iloc[0]["config"] == "small"
    np.testing.assert_allclose(table.iloc[0]["cv_average_precision_std"], np.std([0.5, 0.75, 1.0]))
