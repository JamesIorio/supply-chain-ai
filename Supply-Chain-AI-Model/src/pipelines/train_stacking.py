from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import precision_recall_curve

from src.evals.metrics import binary_classification_metrics
from src.models.advanced.xgboost import build_xgboost_pipeline
from src.models.baseline.random_forest import build_random_forest_pipeline
from src.pipelines.dataco_modeling import (
    DATACO_GROUPS,
    DEFAULT_INPUT,
    RESULTS_DIR,
    load_order_time_data,
    make_order_grouped_time_cv_splits,
    save_json,
    select_order_time_features,
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an order-time XGBoost/Random Forest stacking model."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--add-groups",
        nargs="*",
        choices=DATACO_GROUPS,
        default=[],
    )
    parser.add_argument("--exclude-features", nargs="*", default=[])
    return parser.parse_args()

def probability_of_late(model, features: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Model is missing the positive class 1: {classes}")
    return model.predict_proba(features)[:, classes.index(1)]


def choose_maximin_threshold(
    y_true: pd.Series,
    y_score: np.ndarray,
) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        raise ValueError("Cannot select a threshold without validation scores.")

    positive_count = int(np.count_nonzero(np.asarray(y_true) == 1))
    negative_count = len(y_true) - positive_count
    true_positives = recall[:-1] * positive_count
    false_positives = true_positives * (
        1.0 / np.maximum(precision[:-1], 1e-12) - 1.0
    )
    false_positives = np.clip(false_positives, 0, negative_count)

    accuracy = (
        true_positives + negative_count - false_positives
    ) / len(y_true)
    objective = np.minimum(accuracy, recall[:-1])
    best_index = int(np.argmax(objective))
    return float(thresholds[best_index]), float(objective[best_index])


def main() -> None:
    args = parse_args()
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")

    train_df, validation_df, manifest = load_order_time_data(
        args.input.resolve()
    )
    features, selected_groups, excluded_features = select_order_time_features(
        set(train_df.columns),
        args.add_groups,
        args.exclude_features,
    )

    X_train = train_df[features]
    y_train = train_df["is_late"].astype(int)
    X_validation = validation_df[features]
    y_validation = validation_df["is_late"].astype(int)

    cv_splits = make_order_grouped_time_cv_splits(
        train_df,
        n_splits=args.cv_folds,
    )


    oof_probabilities = np.full((len(train_df), 2), np.nan, dtype=float)
    fold_rows = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        cv_splits, 1
    ):
        fold_train_x = X_train.iloc[train_indices]
        fold_train_y = y_train.iloc[train_indices]
        fold_validation_x = X_train.iloc[validation_indices]

        xgboost_model = build_xgboost_pipeline(features)
        random_forest_model = build_random_forest_pipeline(features)

        xgboost_model.fit(fold_train_x, fold_train_y)
        random_forest_model.fit(fold_train_x, fold_train_y)

        oof_probabilities[validation_indices, 0] = probability_of_late(
            xgboost_model,
            fold_validation_x,
        )
        oof_probabilities[validation_indices, 1] = probability_of_late(
            random_forest_model,
            fold_validation_x,
        )

        fold_rows.append(
            {
                "fold": fold_number,
                "train_rows": len(train_indices),
                "validation_rows": len(validation_indices),
                "train_through": train_df.iloc[train_indices][
                    "order_timestamp"
                ].max(),
                "validation_from": train_df.iloc[validation_indices][
                    "order_timestamp"
                ].min(),
                "validation_through": train_df.iloc[validation_indices][
                    "order_timestamp"
                ].max(),
            }
        )
        print(
            f"Finished chronological fold {fold_number}/{len(cv_splits)} "
            f"({len(train_indices)} train, "
            f"{len(validation_indices)} OOF rows)."
        )

    covered = np.isfinite(oof_probabilities).all(axis=1)
    if not covered.any():
        raise ValueError("No rows received out-of-fold base-model predictions.")
    if y_train.loc[covered].nunique() != 2:
        raise ValueError("OOF rows must contain both target classes.")

    # The earliest training block has no prior fold to predict it, so it is
    # excluded from meta-model training.
    meta_model = LogisticRegression(max_iter=2000, random_state=42)
    meta_model.fit(
        oof_probabilities[covered],
        y_train.loc[covered],
    )

    # Refit the base models on all training data before validation prediction.
    xgboost_model = build_xgboost_pipeline(features)
    random_forest_model = build_random_forest_pipeline(features)
    xgboost_model.fit(X_train, y_train)
    random_forest_model.fit(X_train, y_train)

    validation_meta_features = np.column_stack(
        [
            probability_of_late(xgboost_model, X_validation),
            probability_of_late(random_forest_model, X_validation),
        ]
    )
    positive_class_index = list(meta_model.classes_).index(1)
    validation_scores = meta_model.predict_proba(validation_meta_features)[
        :, positive_class_index
    ]

    default_predictions = (validation_scores >= 0.5).astype(int)
    default_metrics = binary_classification_metrics(
        y_validation,
        default_predictions,
        validation_scores,
    )

    threshold, objective_score = choose_maximin_threshold(
        y_validation,
        validation_scores,
    )
    selected_predictions = (validation_scores >= threshold).astype(int)
    selected_metrics = binary_classification_metrics(
        y_validation,
        selected_predictions,
        validation_scores,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"stack_xgb_rf_order_{timestamp}"

    diagnostics_dir = RESULTS_DIR / "diagnostics" / "stacking"
    predictions_dir = RESULTS_DIR / "predictions"
    models_dir = RESULTS_DIR / "models"
    for directory in (diagnostics_dir, predictions_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    oof_path = diagnostics_dir / f"{run_id}_oof.csv"
    folds_path = diagnostics_dir / f"{run_id}_folds.csv"
    validation_path = predictions_dir / f"{run_id}_validation.csv"
    summary_path = diagnostics_dir / f"{run_id}.json"
    model_path = models_dir / f"{run_id}.joblib"
    oof_frame = train_df.loc[
        covered, ["source_row_id", "order_id"]
    ].copy()
    oof_frame["y_true"] = y_train.loc[covered].to_numpy()
    oof_frame["xgboost_oof_probability"] = oof_probabilities[covered, 0]
    oof_frame["random_forest_oof_probability"] = oof_probabilities[covered, 1]
    oof_frame.to_csv(oof_path, index=False)
    pd.DataFrame(fold_rows).to_csv(folds_path, index=False)

    validation_predictions = validation_df[
        ["source_row_id", "order_id"]
    ].copy()
    validation_predictions["y_true"] = y_validation.to_numpy()
    validation_predictions["xgboost_probability"] = validation_meta_features[:, 0]
    validation_predictions["random_forest_probability"] = validation_meta_features[:, 1]
    validation_predictions["stack_probability"] = validation_scores
    validation_predictions["prediction_at_0_5"] = default_predictions
    validation_predictions["prediction_at_selected_threshold"] = selected_predictions
    validation_predictions.to_csv(validation_path, index=False)

    model_bundle = {
        "base_models": {
            "xgboost": xgboost_model,
            "random_forest": random_forest_model,
        },
        "meta_model": meta_model,
        "meta_feature_order": [
            "xgboost_probability",
            "random_forest_probability",
        ],
        "selected_features": features,
        "threshold": threshold,
    }
    joblib.dump(model_bundle, model_path)

    manifest.update(
        {
            "run_id": run_id,
            "model": "XGBoost+RandomForest stacking",
            "base_models": ["xgboost", "random_forest"],
            "meta_model": "LogisticRegression",
            "meta_feature_order": [
                "xgboost_probability",
                "random_forest_probability",
            ],
            "selected_groups": selected_groups,
            "selected_features": features,
            "excluded_features": excluded_features,
            "cv_folds": len(cv_splits),
            "oof_rows": int(covered.sum()),
            "oof_coverage_fraction": float(covered.mean()),
            "threshold_objective": "maximin_accuracy_recall",
            "validation_threshold": threshold,
            "validation_threshold_objective_score": objective_score,
            "validation_metrics_at_0_5": default_metrics,
            "validation_metrics_at_selected_threshold": selected_metrics,
            "test_split_used_for_selection": False,
            "test_predictions_generated": False,
            "oof_predictions_file": str(oof_path),
            "fold_details_file": str(folds_path),
            "validation_predictions_file": str(validation_path),
            "model_file": str(model_path),
        }
    )
    save_json(manifest, summary_path)

    print(f"OOF rows used for meta-model: {covered.sum()} / {len(train_df)}")
    print("Validation metrics at probability threshold 0.5:")
    print(json.dumps(default_metrics, indent=2))
    print(f"Selected maximin probability threshold: {threshold:.6f}")
    print(f"Maximin score: {objective_score:.4f}")
    print("Validation metrics at selected threshold:")
    print(json.dumps(selected_metrics, indent=2))
    print(f"Saved summary: {summary_path}")
    print(f"Saved stacking model: {model_path}")


if __name__ == "__main__":
    main()