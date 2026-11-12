from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV

from src.evals.metrics import binary_classification_metrics
from src.evals.visualizations import save_confusion_matrix
from src.models.baseline.knn import build_knn_pipeline
from src.models.baseline.logistic_regression import build_logistic_regression_pipeline
from src.models.baseline.random_forest import build_random_forest_pipeline
from src.pipelines.dataco_modeling import (
    DATACO_GROUPS,
    DEFAULT_INPUT,
    REPO_ROOT,
    RESULTS_DIR,
    load_order_time_data,
    log_experiment,
    make_order_grouped_time_cv_splits,
    save_json,
    select_order_time_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune DataCo KNN using training-only chronological CV."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--add-groups", nargs="*", choices=DATACO_GROUPS, default=[])
    parser.add_argument("--exclude-features", nargs="*", default=[])
    parser.add_argument("--n-neighbors", nargs="+", type=int, default=[5, 15, 31])
    parser.add_argument(
        "--weights", nargs="+", choices=["uniform", "distance"],
        default=["uniform", "distance"],
    )
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--compare-baselines", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    return parser.parse_args()


def evaluate_model(
        model,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    """Evaluate late-class probabilities once, at the fixed 0.5 threshold."""
    started = perf_counter()
    with config_context(working_memory=128):
        positive_index = list(model.classes_).index(1)
        y_score = model.predict_proba(X_validation)[:, positive_index]
    prediction_seconds = perf_counter() - started
    y_pred = (y_score >= 0.5).astype(int)
    scores = binary_classification_metrics(y_validation, y_pred, y_score)
    return scores, y_pred, y_score, prediction_seconds


def save_cv_plot(cv_path: Path, output_path: Path) -> Path:
    """Plot mean training-CV average precision and fold variability."""
    results = pd.read_csv(cv_path)
    figure, axis = plt.subplots(figsize=(8, 5))
    for weights, group in results.groupby("param_classifier__weights"):
        group = group.sort_values("param_classifier__n_neighbors")
        axis.errorbar(
            group["param_classifier__n_neighbors"], group["mean_test_score"],
            yerr=group["std_test_score"], marker="o", capsize=4, label=weights,
        )
    axis.set(
        title="DataCo KNN: Training-only Chronological CV",
        xlabel="Number of neighbors", ylabel="Mean average precision (+/- fold SD)",
    )
    axis.legend(title="Weights")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    args = parse_args()
    if not args.n_neighbors or min(args.n_neighbors) < 1:
        raise ValueError("--n-neighbors must contain positive integers.")
    if args.mlflow:
        import mlflow

    train_df, validation_df, manifest = load_order_time_data(args.input.resolve())
    selected_features, selected_groups, excluded_features = select_order_time_features(
        set(train_df.columns), args.add_groups, args.exclude_features,
    )
    X_train = train_df[selected_features]
    X_validation = validation_df[selected_features]
    y_train = train_df["is_late"].astype(int)
    y_validation = validation_df["is_late"].astype(int)
    cv_splits = make_order_grouped_time_cv_splits(train_df, args.cv_folds)
    if max(args.n_neighbors) > min(len(indices) for indices, _ in cv_splits):
        raise ValueError("A neighbor count exceeds the smallest CV training fold.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"knn_order_{timestamp}"
    diagnostics_dir = RESULTS_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = RESULTS_DIR / "figures" / "knn"
    figure_dir.mkdir(parents=True, exist_ok=True)
    cv_path = diagnostics_dir / f"{run_id}_cv.csv"
    fold_path = diagnostics_dir / f"{run_id}_folds.csv"
    summary_path = diagnostics_dir / f"{run_id}.json"

    fold_rows = []
    for fold_number, (train_rows, validation_rows) in enumerate(cv_splits, 1):
        fold_rows.append(
            {
                "fold": fold_number,
                "train_rows": len(train_rows),
                "validation_rows": len(validation_rows),
                "train_through": train_df.iloc[train_rows]["order_timestamp"].max(),
                "validation_from": train_df.iloc[validation_rows]["order_timestamp"].min(),
                "validation_through": train_df.iloc[validation_rows]["order_timestamp"].max(),
            }
        )
    pd.DataFrame(fold_rows).to_csv(fold_path, index=False)

    search = GridSearchCV(
        estimator=build_knn_pipeline(selected_features),
        param_grid={
            "classifier__n_neighbors": list(dict.fromkeys(args.n_neighbors)),
            "classifier__weights": list(dict.fromkeys(args.weights)),
        },
        scoring="average_precision",
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        error_score="raise",
        return_train_score=False,
        verbose=2,
    )
    started = perf_counter()
    with config_context(working_memory=128):
        search.fit(X_train, y_train)
    tuning_seconds = perf_counter() - started
    pd.DataFrame(search.cv_results_).to_csv(cv_path, index=False)
    cv_figure_path = save_cv_plot(cv_path, figure_dir / f"{run_id}_cv.png")

    manifest.update(
        {
            "run_id": run_id,
            "model": "knn",
            "target": "is_late",
            "positive_class": 1,
            "selected_groups": selected_groups,
            "selected_features": selected_features,
            "excluded_features": excluded_features,
            "threshold": 0.5,
            "threshold_rule": "y_score >= 0.5",
            "cv_folds": args.cv_folds,
            "selection_metric": "training_cv_average_precision",
            "best_params": search.best_params_,
            "best_mean_cv_score": float(search.best_score_),
            "candidate_neighbors": args.n_neighbors,
            "candidate_weights": args.weights,
            "distance": "Euclidean (p=2)",
            "tuning_seconds": tuning_seconds,
            "refit_seconds": search.refit_time_,
            "mlflow_logged": False,
        }
    )

    models = {"knn": search.best_estimator_}
    if args.compare_baselines:
        models.update(
            {
                "majority": DummyClassifier(strategy="most_frequent"),
                "logistic_regression": build_logistic_regression_pipeline(selected_features),
                "random_forest": build_random_forest_pipeline(selected_features),
            }
        )

    metric_rows = []
    artifact_paths = [cv_path, fold_path, cv_figure_path]
    figure, axis = plt.subplots(figsize=(8, 6))
    for model_name, model in models.items():
        fit_seconds = search.refit_time_
        if model_name != "knn":
            started = perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = perf_counter() - started
        scores, y_pred, y_score, prediction_seconds = evaluate_model(
            model, X_validation, y_validation,
        )
        predictions = validation_df[["source_row_id", "order_id"]].copy()
        predictions["y_true"] = y_validation.to_numpy()
        predictions["y_pred"] = y_pred
        predictions["y_score"] = y_score
        prediction_path = (
            RESULTS_DIR / "predictions" / f"{model_name}_{timestamp}_val_predictions.csv"
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(prediction_path, index=False)
        confusion_path = figure_dir / f"{model_name}_{timestamp}_cm.png"
        save_confusion_matrix(
            y_validation, y_pred, confusion_path,
            title=f"DataCo Order-time Validation: {model_name}",
        )
        precision, recall, _ = precision_recall_curve(y_validation, y_score)
        axis.step(
            recall, precision, where="post",
            label=f"{model_name} (AP={scores['average_precision']:.3f})",
        )
        row = {
            "run_id": run_id,
            "experiment": "dataco_order_knn_comparison",
            "model": model_name,
            "feature_groups": ",".join(selected_groups),
            "prediction_time": "order",
            "split_column": "order_time_split",
            "excluded_features": ",".join(excluded_features),
            "threshold": 0.5,
            "train_rows": len(train_df),
            "validation_rows": len(validation_df),
            "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds,
            **{f"validation_{name}": value for name, value in scores.items()},
        }
        metric_rows.append(row)
        artifact_paths.extend([prediction_path, confusion_path])
        if model_name == "knn":
            manifest["validation_metrics"] = scores
            manifest["prediction_seconds"] = prediction_seconds
        print(f"{model_name}: {scores}", flush=True)

    axis.axhline(
        y_validation.mean(), color="gray", linestyle="--", label="Late-label prevalence",
    )
    axis.set(
        title=f"DataCo Order-time Validation ({len(validation_df):,} records)",
        xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
    )
    axis.legend(loc="lower left")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    precision_recall_path = figure_dir / f"{run_id}_precision_recall.png"
    figure.savefig(precision_recall_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    artifact_paths.append(precision_recall_path)

    metrics_path = RESULTS_DIR / "metrics" / f"dataco_{run_id}_validation.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metric_rows).sort_values(
        "validation_average_precision", ascending=False,
    )
    results.to_csv(metrics_path, index=False)
    artifact_paths.append(metrics_path)
    manifest["artifacts"] = [str(path.relative_to(REPO_ROOT)) for path in artifact_paths]
    if args.save_model:
        import joblib

        model_path = REPO_ROOT / "trained_models" / f"{run_id}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(search.best_estimator_, model_path, compress=3)
        manifest["model_file"] = str(model_path.relative_to(REPO_ROOT))
    if args.mlflow:
        manifest["mlflow_run_id"] = log_experiment(
            manifest, manifest["validation_metrics"], artifact_paths,
            search.best_estimator_,
        )
        manifest["mlflow_logged"] = True
    save_json(manifest, summary_path)
    save_json(manifest, RESULTS_DIR / "manifests" / f"{run_id}.json")
    print(f"Saved tuning summary: {summary_path}")
    print(results.to_string(index=False))
    print("The test split was not used.")


if __name__ == "__main__":
    main()
