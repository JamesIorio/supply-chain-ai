from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GridSearchCV

import argparse
import json
from datetime import datetime, timezone
import mlflow

from src.data.leakage_checks import (
    validate_feature_columns,
    validate_split_table,
)

from src.evals.metrics import binary_classification_metrics
from src.evals.time_series_cv import make_order_grouped_time_cv_splits
from src.features.structured_features import (
    EXPERIMENTAL_FEATURE_GROUPS,
    feature_groups,
)
from src.models.baseline.random_forest import build_random_forest_pipeline


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)
RESULTS_DIR = REPO_ROOT / "results"

DISPATCH_ONLY_FEATURES = {
    "dispatch_month",
    "dispatch_day_of_week",
    "order_to_dispatch_hours",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune Random Forest tree count using training-only CV."
    )
    parser.add_argument(
        "--prediction-time",
        choices=["order", "dispatch"],
        default="dispatch",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--add-groups",
        nargs="*",
        choices=sorted(EXPERIMENTAL_FEATURE_GROUPS),
        default=[],
    )
    parser.add_argument(
        "--exclude-features",
        nargs="*",
        default=[],
    )
    parser.add_argument(
        "--n-estimators",
        nargs="+",
        type=int,
        default=[100, 200, 400],
        help="Tree-count candidates to compare.",
    )
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--scoring",
        choices=[
            "average_precision",
            "roc_auc",
            "balanced_accuracy",
            "f1",
            "accuracy",
        ],
        default="average_precision",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Modeling table not found: {input_path}")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")
    if not args.n_estimators or any(value < 1 for value in args.n_estimators):
        raise ValueError("--n-estimators must contain positive integers.")

    df = pd.read_csv(input_path, low_memory=False)
    split_column = (
        "order_time_split"
        if args.prediction_time == "order"
        else "split"
    )
    validate_split_table(df, split_column=split_column)

    available_groups = feature_groups(set(df.columns))
    selected_group_names = ["baseline"]
    if args.prediction_time == "order":
        selected_group_names.append("order_timing")
    selected_group_names.extend(args.add_groups)
    selected_group_names = list(dict.fromkeys(selected_group_names))

    selected_features: list[str] = []
    for group_name in selected_group_names:
        group_features = available_groups.get(group_name, [])
        if not group_features:
            raise ValueError(
                f"Feature group '{group_name}' has no available columns "
                f"in {input_path}."
            )
        for column in group_features:
            if column not in selected_features:
                selected_features.append(column)

    requested_exclusions = set(args.exclude_features)
    unknown_exclusions = requested_exclusions - set(selected_features)
    if unknown_exclusions:
        raise ValueError(
            "Cannot exclude features that are not selected: "
            f"{sorted(unknown_exclusions)}"
        )

    excluded_features = set(requested_exclusions)
    if args.prediction_time == "order":
        if "weather" in args.add_groups:
            raise ValueError(
                "Dispatch-matched weather is unavailable at order time."
            )
        excluded_features.update(
            set(selected_features).intersection(DISPATCH_ONLY_FEATURES)
        )

    selected_features = [
        column
        for column in selected_features
        if column not in excluded_features
    ]
    validate_feature_columns(selected_features, set(df.columns))

    train_df = (
        df.loc[df[split_column].eq("train")]
        .copy()
        .reset_index(drop=True)
    )
    validation_df = (
        df.loc[df[split_column].eq("validation")]
        .copy()
        .reset_index(drop=True)
    )
    if train_df.empty or validation_df.empty:
        raise ValueError("Train and validation splits must both contain rows.")

    X_train = train_df[selected_features]
    y_train = pd.to_numeric(train_df["is_late"], errors="raise").astype(int)
    X_validation = validation_df[selected_features]
    y_validation = pd.to_numeric(
        validation_df["is_late"],
        errors="raise",
    ).astype(int)

    if y_train.nunique() != 2:
        raise ValueError("Training split must contain both target classes.")

    timestamp_column = (
        "order_timestamp"
        if args.prediction_time == "order"
        else "dispatch_timestamp"
    )
    cv_splits = make_order_grouped_time_cv_splits(
        train_df,
        timestamp_column=timestamp_column,
        n_splits=args.cv_folds,
    )

    for fold_number, (train_idx, validation_idx) in enumerate(cv_splits, 1):
        if y_train.iloc[train_idx].nunique() != 2:
            raise ValueError(
                f"CV training fold {fold_number} contains only one class."
            )
        if y_train.iloc[validation_idx].nunique() != 2:
            raise ValueError(
                f"CV validation fold {fold_number} contains only one class; "
                "try fewer folds."
            )

    estimator_values = list(dict.fromkeys(args.n_estimators))
    search = GridSearchCV(
        estimator=build_random_forest_pipeline(selected_features),
        param_grid={
            "classifier__n_estimators": estimator_values,
        },
        scoring=args.scoring,
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = RESULTS_DIR / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    cv_results_path = (
        output_dir
        / f"random_forest_cv_{args.prediction_time}_{timestamp}.csv"
    )
    summary_path = (
        output_dir
        / f"random_forest_cv_{args.prediction_time}_{timestamp}.json"
    )

    tracking_uri = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("supply-chain-late-delivery-rf-tuning")

    run_name = f"rf_cv_{args.prediction_time}_{timestamp}"
    with mlflow.start_run(run_name=run_name) as run:
        search.fit(X_train, y_train)

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.to_csv(cv_results_path, index=False)

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_validation).astype(int)
        positive_index = list(best_model.classes_).index(1)
        y_score = best_model.predict_proba(X_validation)[:, positive_index]

        validation_metrics = binary_classification_metrics(
            y_validation,
            y_pred,
            y_score,
        )

        summary = {
            "run_id": run.info.run_id,
            "input_file": str(input_path),
            "prediction_time": args.prediction_time,
            "split_column": split_column,
            "selected_groups": selected_group_names,
            "selected_features": selected_features,
            "excluded_features": sorted(excluded_features),
            "cv_folds": args.cv_folds,
            "scoring": args.scoring,
            "n_estimators_candidates": estimator_values,
            "best_params": search.best_params_,
            "best_mean_cv_score": float(search.best_score_),
            "validation_metrics": validation_metrics,
            "test_split_used": False,
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, default=str),
            encoding="utf-8",
        )

        mlflow.log_params(
            {
                "prediction_time": args.prediction_time,
                "feature_groups": ",".join(selected_group_names),
                "feature_count": len(selected_features),
                "excluded_features": ",".join(sorted(excluded_features)),
                "cv_folds": args.cv_folds,
                "scoring": args.scoring,
                "n_estimators_candidates": ",".join(
                    str(value) for value in estimator_values
                ),
                "best_n_estimators": search.best_params_[
                    "classifier__n_estimators"
                ],
            }
        )
        mlflow.log_metric("best_mean_cv_score", float(search.best_score_))
        mlflow.log_metrics(
            {
                f"validation_{name}": float(value)
                for name, value in validation_metrics.items()
                if np.isfinite(value)
            }
        )
        mlflow.log_artifact(str(cv_results_path))
        mlflow.log_artifact(str(summary_path))

    print(f"Saved CV results: {cv_results_path}")
    print(f"Saved tuning summary: {summary_path}")
    print("Best parameters:", search.best_params_)
    print(f"Best mean CV {args.scoring}: {search.best_score_:.5f}")
    print("Validation metrics:", validation_metrics)
    print("The test split was not used.")


if __name__ == "__main__":
    main()