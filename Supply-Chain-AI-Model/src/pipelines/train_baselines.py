from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib

import mlflow

import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
from src.evals.visualizations import (
    save_confusion_matrix,
    save_precision_recall_curve,
)

from src.data.leakage_checks import (
    validate_feature_columns,
    validate_split_table,
)

from src.evals.metrics import binary_classification_metrics
from src.evals.model_comparison import save_metric_comparison
from src.evals.time_series_cv import make_order_grouped_time_cv_splits
from src.features.structured_features import (
    BASE_FEATURES,
    EXPERIMENTAL_FEATURE_GROUPS,
    feature_groups,
)
from src.models.baseline.logistic_regression import build_logistic_regression_pipeline
from src.models.baseline.pca import (
    build_pca_knn_pipeline,
    build_pca_logistic_regression_pipeline,
    build_pca_random_forest_pipeline,
)
from src.models.baseline.random_forest import build_random_forest_pipeline
from src.models.baseline.knn import build_knn_pipeline

from src.models.advanced.xgboost import build_xgboost_pipeline
from src.models.advanced.catboost import build_catboost_pipeline
from src.models.advanced.ensemble import build_xgboost_logistic_ensemble

DISPATCH_TIME_FEATURES = {
    "dispatch_month",
    "dispatch_day_of_week",
    "order_to_dispatch_hours",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)
RESULTS_DIR = REPO_ROOT / "results"
MLFLOW_DB = REPO_ROOT / "mlflow.db"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hash of an input table."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def build_majority_model(_feature_columns: list[str]) -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")


def parse_bool(value: str) -> bool:
    """Parse an explicit true/false command-line value."""
    normalized = value.casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError("Expected 'true' or 'false'.")


MODEL_BUILDERS = {
    "majority": build_majority_model,
    "logistic_regression": build_logistic_regression_pipeline,
    "random_forest": build_random_forest_pipeline,
    "knn": build_knn_pipeline,
    "pca_logistic_regression": build_pca_logistic_regression_pipeline,
    "pca_knn": build_pca_knn_pipeline,
    "pca_random_forest": build_pca_random_forest_pipeline,
    "xgboost": build_xgboost_pipeline,
    "catboost": build_catboost_pipeline,
    "xgboost_logistic_ensemble": build_xgboost_logistic_ensemble,
}

DEFAULT_MODEL_NAMES = tuple(
    name for name in MODEL_BUILDERS
    if name not in {"xgboost", "catboost", "xgboost_logistic_ensemble"}
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DataCo order-time or dispatch-time late-delivery baselines."
    )
    parser.add_argument(
        "--prediction-time",
        choices=["order", "dispatch"],
        default="dispatch",
        help="Prediction moment; order mode uses its own chronological split.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Modeling table CSV. Defaults to the DataCo-only table.",
    )
    parser.add_argument(
        "--add-groups",
        nargs="*",
        choices=sorted(EXPERIMENTAL_FEATURE_GROUPS),
        default=[],
        help="Optional feature groups to add to baseline.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for classifying a shipment as late.",
    )
    parser.add_argument(
        "--exclude-features",
        nargs="*",
        default=[],
        help="Features to remove for a controlled experiment.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_BUILDERS),
        default=None,
        help=(
            "Models to run. Defaults to the built-in classifiers; "
            "XGBoost must be requested explicitly."
        ),
    )
    parser.add_argument(
        "--rf-n-estimators",
        "--rf_n_estimators",
        dest="rf_n_estimators",
        nargs="+",
        type=int,
        default=None,
        help="Tree-count candidates; enables training-only chronological CV for Random Forest.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Number of chronological CV folds (requires --rf-n-estimators; defaults to 3).",
    )
    parser.add_argument(
        "--test",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help=(
            "Evaluate the held-out test split after refitting each selected "
            "model on train plus validation. Accepts true or false."
        ),
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Modeling table not found: {input_path}")

    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1.")

    df = pd.read_csv(input_path, low_memory=False)
    split_column = "order_time_split" if args.prediction_time == "order" else "split"
    validate_split_table(df, split_column=split_column)

    available_groups = feature_groups(set(df.columns))
    selected_group_names = ["baseline"]
    if args.prediction_time == "order":
        selected_group_names.append("order_timing")
    selected_group_names.extend(args.add_groups)
    selected_group_names = list(dict.fromkeys(selected_group_names))

    selected_features: list[str] = []
    for group_name in selected_group_names:
        if group_name not in available_groups:
            raise ValueError(f"Unknown feature group: {group_name}")

        group_features = available_groups[group_name]
        if not group_features:
            raise ValueError(
                f"Feature group '{group_name}' has no columns in {input_path}. "
                "Use a table containing that group's joined features."
            )
        for column in group_features:
            if column not in selected_features:
                selected_features.append(column)

    requested_exclusions = set(args.exclude_features)
    excluded_features = set(requested_exclusions)
    if args.prediction_time == "order":
        excluded_features.update(
            set(selected_features).intersection(DISPATCH_TIME_FEATURES)
        )
        if "weather" in args.add_groups:
            raise ValueError(
                "Weather observations matched at dispatch are unavailable at order time."
            )
    unknown_exclusions = requested_exclusions - set(selected_features)
    if unknown_exclusions:
        raise ValueError(
            "Cannot exclude features that are not selected: "
            f"{sorted(unknown_exclusions)}"
        )
    selected_features = [
        feature for feature in selected_features
        if feature not in excluded_features
    ]

    if not selected_features:
        raise ValueError("No features remain after applying exclusions.")

    validate_feature_columns(selected_features, set(df.columns))

    train_df = df.loc[df[split_column].eq("train")].copy()
    validation_df = df.loc[df[split_column].eq("validation")].copy()
    test_df = df.loc[df[split_column].eq("test")].copy() if args.test else None

    if train_df.empty or validation_df.empty:
        raise ValueError("Train and validation splits must both contain rows.")
    if args.test and test_df.empty:
        raise ValueError("The test split must contain rows when --test is enabled.")

    y_train = pd.to_numeric(train_df["is_late"], errors="raise").astype(int)
    y_validation = pd.to_numeric(validation_df["is_late"], errors="raise").astype(int)

    if y_train.nunique() != 2:
        raise ValueError("Training split must contain both target classes.")


    X_train = train_df[selected_features]
    X_validation = validation_df[selected_features]
    if test_df is not None:
        X_test = test_df[selected_features]
        y_test = pd.to_numeric(test_df["is_late"], errors="raise").astype(int)

        final_fit_df = pd.concat([train_df, validation_df], axis=0)
        X_final_fit = final_fit_df[selected_features]
        y_final_fit = pd.to_numeric(
            final_fit_df["is_late"],
            errors="raise",
        ).astype(int)

    selected_model_names = list(
        dict.fromkeys(args.models or DEFAULT_MODEL_NAMES)
    )
    if args.rf_n_estimators is not None:
        if "random_forest" not in selected_model_names:
            raise ValueError("--rf-n-estimators requires random_forest in --models.")
        if not args.rf_n_estimators or any(
            value < 1 for value in args.rf_n_estimators
        ):
            raise ValueError("--rf-n-estimators must contain positive integers.")
        if args.cv_folds is not None and args.cv_folds < 2:
            raise ValueError("--cv-folds must be at least 2.")
    elif args.cv_folds is not None:
        raise ValueError("--cv-folds requires --rf-n-estimators.")

    models = {
        name: MODEL_BUILDERS[name](selected_features)
        for name in selected_model_names
    }

    RESULTS_DIR.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.joinpath("predictions").mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.joinpath("manifests").mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rf_search = None
    rf_cv_results_path = None
    rf_cv_summary_path = None
    if args.rf_n_estimators is not None:
        timestamp_column = (
            "order_timestamp"
            if args.prediction_time == "order"
            else "dispatch_timestamp"
        )
        cv_splits = make_order_grouped_time_cv_splits(
            train_df,
            timestamp_column=timestamp_column,
            n_splits=args.cv_folds or 3,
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

        estimator_values = list(dict.fromkeys(args.rf_n_estimators))
        rf_search = GridSearchCV(
            estimator=build_random_forest_pipeline(selected_features),
            param_grid={"classifier__n_estimators": estimator_values},
            scoring="average_precision",
            cv=cv_splits,
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        rf_search.fit(X_train, y_train)
        models["random_forest"] = rf_search.best_estimator_

        diagnostics_dir = RESULTS_DIR / "diagnostics"
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        rf_cv_results_path = (
            diagnostics_dir
            / f"random_forest_cv_{args.prediction_time}_{timestamp}.csv"
        )
        rf_cv_summary_path = (
            diagnostics_dir
            / f"random_forest_cv_{args.prediction_time}_{timestamp}.json"
        )
        pd.DataFrame(rf_search.cv_results_).to_csv(
            rf_cv_results_path,
            index=False,
        )
        rf_cv_summary_path.write_text(
            json.dumps(
                {
                    "prediction_time": args.prediction_time,
                    "split_column": split_column,
                    "selected_groups": selected_group_names,
                    "selected_features": selected_features,
                    "excluded_features": sorted(excluded_features),
                    "cv_folds": len(cv_splits),
                    "scoring": "average_precision",
                    "n_estimators_candidates": estimator_values,
                    "best_params": rf_search.best_params_,
                    "best_mean_cv_score": float(rf_search.best_score_),
                    "test_split_used": False,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

    GROUP_SLUGS = {
        "destination": "dest",
        "customer_profile": "cust",
        "transactions": "txn",
        "type": "type",
        "weather": "wx",
        "order_timing": "ot",
        "engineered": "eng",
    }
    TIME_SLUGS = {"order": "ord", "dispatch": "dsp"}
    group_slugs = ["base", *(GROUP_SLUGS[group] for group in args.add_groups)]
    experiment_name = (
        f"dc_{TIME_SLUGS[args.prediction_time]}_{'_'.join(group_slugs)}"
    )
    
    manifest = {
        "dataset": "DataCo",
        "input_file": str(input_path),
        "input_sha256": sha256_file(input_path),
        "target": "is_late",
        "positive_class": 1,
        "prediction_time": (
            "order placement" if args.prediction_time == "order"
            else "shipment dispatch"
        ),
        "split_column": split_column,
        "selected_groups": selected_group_names,
        "selected_features": selected_features,
        "threshold": args.threshold,
        "excluded_features": sorted(excluded_features),
        "selected_models": selected_model_names,
        "random_forest_tuning": (
            {
                "n_estimators_candidates": list(
                    dict.fromkeys(args.rf_n_estimators)
                ),
                "cv_folds": len(cv_splits),
                "scoring": "average_precision",
                "best_params": rf_search.best_params_,
                "best_mean_cv_score": float(rf_search.best_score_),
            }
            if rf_search is not None
            else None
        ),
        "split_counts": {
            str(name): int(count)
            for name, count in df[split_column].value_counts().items()
        },
        "test_split_used_for_selection": False,
        "test_evaluation_requested": args.test,
    }

    manifest_path = (
        RESULTS_DIR / "manifests" / f"{experiment_name}_{timestamp}.json"
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("supply-chain-late-delivery")

    metric_rows = []

    for model_name, model in models.items():
        run_name = f"{experiment_name}_{model_name}_{timestamp}"

        with mlflow.start_run(run_name=run_name) as run:
            if model_name != "random_forest" or rf_search is None:
                model.fit(X_train, y_train)

            class_positions = list(model.classes_).index(1)
            y_score = model.predict_proba(X_validation)[:, class_positions]
            y_pred = (y_score >= args.threshold).astype(int)
            
            scores = binary_classification_metrics(
                y_validation,
                y_pred,
                y_score,
            )

            confusion_matrix_path = (
                RESULTS_DIR
                / "figures"
                / "baselines"
                / f"{model_name}_{timestamp}_cm.png"
            )

            save_confusion_matrix(
                y_validation,
                y_pred,
                confusion_matrix_path,
                title=f"Validation Confusion Matrix: {model_name}",
            )
            mlflow.log_artifact(str(confusion_matrix_path))

            validation_metrics = {
                f"validation_{name}": value
                for name, value in scores.items()
                if np.isfinite(value)
            }

            mlflow.log_params(
                {
                    "model": model_name,
                    "feature_groups": ",".join(selected_group_names),
                    "feature_count": len(selected_features),
                    "target": "is_late",
                    "prediction_time": args.prediction_time,
                    "split_column": split_column,
                    "threshold": args.threshold,
                    "train_rows": len(train_df),
                    "validation_rows": len(validation_df),
                    "input_sha256": manifest["input_sha256"],
                }
            )

            estimator_params = {
                f"estimator_{name}": str(value)
                for name, value in model.get_params(deep=True).items()
                if isinstance(value, (str, int, float, bool)) or value is None
            }
            estimator_params["excluded_features"] = ",".join(sorted(excluded_features))
            if model_name == "random_forest" and rf_search is not None:
                estimator_params["rf_cv_folds"] = len(cv_splits)
                estimator_params["rf_cv_scoring"] = "average_precision"
                estimator_params["rf_cv_n_estimators_candidates"] = ",".join(
                    str(value)
                    for value in manifest["random_forest_tuning"][
                        "n_estimators_candidates"
                    ]
                )
                mlflow.log_metric(
                    "rf_best_mean_cv_average_precision",
                    float(rf_search.best_score_),
                )
                mlflow.log_artifact(str(rf_cv_results_path))
                mlflow.log_artifact(str(rf_cv_summary_path))

            mlflow.log_params(estimator_params)

            mlflow.log_metrics(validation_metrics)
            mlflow.log_dict(manifest, "feature_manifest.json")

            if model_name in {"xgboost", "catboost", "xgboost_logistic_ensemble"}:

                mlflow.sklearn.log_model(
                    model, 
                    name="model",
                    serialization_format="cloudpickle",
                )

            else:
                mlflow.sklearn.log_model(
                    model, 
                    name="model",
                    skops_trusted_types=[
                        "numpy.dtype",
                        "sklearn.tree._tree.Tree",
                        "scipy.sparse._csr.csr_matrix",
                    ],
                )

            dashboard_model_dir = (
                RESULTS_DIR
                / "dashboard_models"
                / f"{experiment_name}_{model_name}_{timestamp}"
            )
            dashboard_model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, dashboard_model_dir / "model.joblib")

            dashboard_model_info = {
                "model_name": model_name,
                "target": "is_late",
                "prediction_time": args.prediction_time,
                "threshold": args.threshold,
                "positive_class": 1,
                "selected_features": selected_features,
            }
            (dashboard_model_dir / "model_info.json").write_text(
                json.dumps(dashboard_model_info, indent=2),
                encoding="utf-8",
            )
            print(f"Saved dashboard model: {dashboard_model_dir}")

            predictions = validation_df[
                ["source_row_id", "order_id"]
            ].copy()

            predictions["y_true"] = y_validation.to_numpy()
            predictions["y_pred"] = y_pred
            predictions["y_score"] = y_score

            prediction_path = (
                RESULTS_DIR
                / "predictions"
                / f"{model_name}_{timestamp}_val_predictions.csv"
            )

            predictions.to_csv(prediction_path, index=False)
            mlflow.log_artifact(str(prediction_path))

            if test_df is not None:
                final_model = clone(model)
                final_model.fit(X_final_fit, y_final_fit)

                test_class_position = list(final_model.classes_).index(1)
                test_scores = final_model.predict_proba(X_test)[:, test_class_position]
                test_predictions = (test_scores >= args.threshold).astype(int)
                test_scores_by_name = binary_classification_metrics(
                    y_test,
                    test_predictions,
                    test_scores,
                )

                test_metrics = {
                    f"test_{name}": value
                    for name, value in test_scores_by_name.items()
                    if np.isfinite(value)
                }
                mlflow.log_metrics(test_metrics)

                test_confusion_matrix_path = (
                    RESULTS_DIR
                    / "figures"
                    / "baselines"
                    / f"{model_name}_{timestamp}_test_cm.png"
                )
                save_confusion_matrix(
                    y_test,
                    test_predictions,
                    test_confusion_matrix_path,
                    title=f"Held-out Test Confusion Matrix: {model_name}",
                )
                mlflow.log_artifact(str(test_confusion_matrix_path))

                test_precision_recall_path = (
                    RESULTS_DIR
                    / "figures"
                    / "baselines"
                    / f"{model_name}_{timestamp}_test_precision_recall.png"
                )
                save_precision_recall_curve(
                    y_test,
                    test_scores,
                    test_precision_recall_path,
                    title=f"Held-out Test Precision-Recall Curve: {model_name}",
                    model_label=model_name.replace("_", " ").title(),
                )
                mlflow.log_artifact(str(test_precision_recall_path))

                test_predictions_frame = test_df[
                    ["source_row_id", "order_id"]
                ].copy()
                test_predictions_frame["y_true"] = y_test.to_numpy()
                test_predictions_frame["y_pred"] = test_predictions
                test_predictions_frame["y_score"] = test_scores
                test_predictions_path = (
                    RESULTS_DIR
                    / "predictions"
                    / f"{model_name}_{timestamp}_test_predictions.csv"
                )
                test_predictions_frame.to_csv(test_predictions_path, index=False)
                mlflow.log_artifact(str(test_predictions_path))

                test_metrics_frame = pd.DataFrame(
                    [
                        {
                            "run_id": run.info.run_id,
                            "experiment": experiment_name,
                            "model": model_name,
                            "prediction_time": args.prediction_time,
                            "split_column": split_column,
                            "threshold": args.threshold,
                            "test_rows": len(test_df),
                            **test_scores_by_name,
                        }
                    ]
                )
                test_metrics_path = (
                    RESULTS_DIR
                    / "metrics"
                    / f"{experiment_name}_{model_name}_{timestamp}_test.csv"
                )
                test_metrics_frame.to_csv(test_metrics_path, index=False)
                mlflow.log_artifact(str(test_metrics_path))
                print(f"Saved held-out test metrics: {test_metrics_path}")
                print(test_metrics_frame.to_string(index=False))

            metric_rows.append(
                {
                    "run_id": run.info.run_id,
                    "experiment": experiment_name,
                    "model": model_name,
                    "feature_groups": ",".join(selected_group_names),
                    "prediction_time": args.prediction_time,
                    "split_column": split_column,
                    "excluded_features": ",".join(sorted(excluded_features)),
                    "threshold": args.threshold,
                    **{
                        f"validation_{name}": value
                        for name, value in scores.items()
                    },
                }
            )

    metrics_path = (
        RESULTS_DIR
        / "metrics"
        / f"{experiment_name}_{timestamp}_validation.csv"
    )

    results = save_metric_comparison(metric_rows, metrics_path)

    print(f"Saved validation metrics: {metrics_path}")
    print(f"Saved feature manifest: {manifest_path}")
    if rf_search is not None:
        print(f"Saved Random Forest CV results: {rf_cv_results_path}")
        print(f"Saved Random Forest CV summary: {rf_cv_summary_path}")
        print("Best Random Forest parameters:", rf_search.best_params_)
    print(results.to_string(index=False))
    print(f"MLflow tracking URI: {tracking_uri}")
    print("The test split was not used for model selection.")



if __name__ == "__main__":
    main()
