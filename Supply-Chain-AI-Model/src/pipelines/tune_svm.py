from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV

from src.evals.metrics import binary_classification_metrics
from src.models.advanced.svm import (
    build_rbf_svm_pipeline,
    build_svm_pipeline,
)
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
        description="Tune a DataCo SVM using chronological CV."
    )
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--feature-map",
        choices=["linear", "rbf"],
        default="linear",
        help="Use the original linear SVM or approximate an RBF kernel.",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.90,
        help="Minimum recall for the recall-constrained threshold objective.",
    )
    parser.add_argument(
        "--threshold-objective",
        choices=["maximin", "recall_constrained"],
        default="maximin",
        help=(
            "Maximize the lower of accuracy and recall, or maximize accuracy "
            "subject to --target-recall."
        ),
    )
    parser.add_argument(
        "--c-values",
        nargs="+",
        type=float,
        default=None,
        help="Regularization candidates; smaller C means stronger regularization.",
    )
    parser.add_argument(
        "--gamma-values",
        nargs="+",
        type=float,
        default=[0.01, 0.1, 1.0],
        help="RBF gamma candidates; used only with --feature-map rbf.",
    )
    parser.add_argument(
        "--n-components",
        nargs="+",
        type=int,
        default=[128],
        help="RBFSampler output dimensions; used only with --feature-map rbf.",
    )
    parser.add_argument(
        "--add-groups",
        nargs="*",
        choices=DATACO_GROUPS,
        default=[],
    )
    parser.add_argument("--exclude-features", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")
    if (
        args.threshold_objective == "recall_constrained"
        and not 0.0 < args.target_recall <= 1.0
    ):
        raise ValueError("--target-recall must be greater than 0 and at most 1.")
    c_values = args.c_values
    if c_values is None:
        c_values = (
            [0.0001, 0.001, 0.003, 0.01, 0.03]
            if args.feature_map == "linear"
            else [0.01, 0.1, 1.0]
        )
    if not c_values or any(value <= 0 for value in c_values):
        raise ValueError("--c-values must contain positive numbers.")
    if not args.gamma_values or any(value <= 0 for value in args.gamma_values):
        raise ValueError("--gamma-values must contain positive numbers.")
    if not args.n_components or min(args.n_components) < 1:
        raise ValueError("--n-components must contain positive integers.")

    train_df, validation_df, manifest = load_order_time_data(
        Path(args.input).resolve()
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

    if args.feature_map == "linear":
        estimator = build_svm_pipeline(features)
        param_grid = {
            "classifier__C": sorted(set(c_values)),
            "classifier__class_weight": [None, "balanced"],
        }
    else:
        estimator = build_rbf_svm_pipeline(
            features,
            gamma=args.gamma_values[0],
            n_components=args.n_components[0],
        )
        param_grid = {
            "classifier__C": sorted(set(c_values)),
            "classifier__class_weight": [None, "balanced"],
            "rbf_features__gamma": sorted(set(args.gamma_values)),
            "rbf_features__n_components": sorted(set(args.n_components)),
        }

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        error_score="raise",
        return_train_score=False,
        verbose=2,
    )
    search.fit(X_train, y_train)

    # LinearSVC produces decision scores, not probabilities.
    validation_scores = search.best_estimator_.decision_function(X_validation)

    # The default LinearSVC decision boundary is a margin of zero.
    default_predictions = (validation_scores >= 0.0).astype(int)
    default_metrics = binary_classification_metrics(
        y_validation,
        default_predictions,
        validation_scores,
    )

    # Select the most accurate validation threshold meeting the recall target.
    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_scores,
    )

    positive_count = int(y_validation.sum())
    negative_count = len(y_validation) - positive_count
    true_positives = recall[:-1] * positive_count
    false_positives = true_positives * (
        1.0 / np.maximum(precision[:-1], 1e-12) - 1.0
    )
    false_positives = np.clip(false_positives, 0, negative_count)
    threshold_accuracy = (
        true_positives + negative_count - false_positives
    ) / len(y_validation)

    if args.threshold_objective == "maximin":
        eligible = np.arange(len(thresholds))
        objective_scores = np.minimum(threshold_accuracy, recall[:-1])
    else:
        eligible = np.flatnonzero(recall[:-1] >= args.target_recall)
        if eligible.size == 0:
            raise ValueError(
                f"No validation threshold achieves recall >= "
                f"{args.target_recall:.1%}."
            )
        objective_scores = threshold_accuracy

    selected_index = eligible[np.argmax(objective_scores[eligible])]
    selected_threshold = float(thresholds[selected_index])
    selected_objective_score = float(objective_scores[selected_index])
    threshold_predictions = (validation_scores >= selected_threshold).astype(int)
    threshold_metrics = binary_classification_metrics(
        y_validation,
        threshold_predictions,
        validation_scores,
    )

    run_id = datetime.now(timezone.utc).strftime(
        f"svm_{args.feature_map}_order_%Y%m%dT%H%M%SZ"
    )
    output_dir = RESULTS_DIR / "diagnostics" / "svm"
    model_dir = RESULTS_DIR / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cv_path = output_dir / f"{run_id}_cv.csv"
    summary_path = output_dir / f"{run_id}.json"
    model_path = model_dir / f"{run_id}.joblib"

    pd.DataFrame(search.cv_results_).to_csv(cv_path, index=False)
    joblib.dump(search.best_estimator_, model_path)

    manifest.update(
        {
            "run_id": run_id,
            "model": (
                "RBFSampler+LinearSVC"
                if args.feature_map == "rbf"
                else "LinearSVC"
            ),
            "feature_map": args.feature_map,
            "target": "is_late",
            "positive_class": 1,
            "selected_groups": selected_groups,
            "selected_features": features,
            "excluded_features": excluded_features,
            "cv_folds": args.cv_folds,
            "selection_metric": "training_cv_average_precision",
            "best_params": search.best_params_,
            "best_mean_cv_average_precision": float(search.best_score_),
            "validation_average_precision": default_metrics["average_precision"],
            "validation_metrics_at_margin_zero": default_metrics,
            "threshold_objective": args.threshold_objective,
            "validation_target_recall": (
                args.target_recall
                if args.threshold_objective == "recall_constrained"
                else None
            ),
            "validation_selected_margin_threshold": selected_threshold,
            "validation_threshold_objective_score": selected_objective_score,
            "validation_metrics_at_selected_threshold": threshold_metrics,
            "score_type": "LinearSVC decision margin; not a probability",
            "threshold_warning": (
                "The threshold was selected on validation data using the "
                "configured objective. Confirm final performance once on the "
                "held-out test set."
            ),
            "test_split_used_for_selection": False,
            "test_predictions_generated": False,
            "cv_results_file": str(cv_path),
            "model_file": str(model_path),
        }
    )
    save_json(manifest, summary_path)

    print("Feature map:", args.feature_map)
    print("Best parameters:", search.best_params_)
    print(f"Training CV average precision: {search.best_score_:.4f}")
    print("Validation metrics at margin 0:")
    print(json.dumps(default_metrics, indent=2))
    print("Threshold objective:", args.threshold_objective)
    print(f"Selected validation margin threshold: {selected_threshold:.6f}")
    print(f"Threshold objective score: {selected_objective_score:.4f}")
    print("Validation metrics at selected threshold:")
    print(json.dumps(threshold_metrics, indent=2))
    print(f"Saved CV results: {cv_path}")
    print(f"Saved model: {model_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()