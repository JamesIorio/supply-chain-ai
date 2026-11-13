from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn import config_context

from src.data.leakage_checks import validate_feature_columns, validate_split_table
from src.evals.metrics import binary_classification_metrics
from src.evals.visualizations import save_confusion_matrix, save_precision_recall_curve
from src.models.baseline.knn import build_knn_pipeline
from src.pipelines.dataco_modeling import DEFAULT_INPUT, REPO_ROOT, RESULTS_DIR, save_json, sha256_file


DEFAULT_MANIFEST = (
    RESULTS_DIR / "manifests" / "knn_experiments_order_20261113T213936Z.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one frozen KNN configuration on the held-out DataCo test split.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--selection-manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_manifest.read_text())
    if sha256_file(args.input) != selection["input_sha256"]:
        raise ValueError("The modeling table differs from the selected experiment.")
    if selection["prediction_time"] != "order":
        raise ValueError("This evaluation expects an order-time configuration.")
    features = selection["selected_features"]
    params = selection["best_params"]
    threshold = float(selection["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("The frozen classification threshold is invalid.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"knn_final_test_order_{timestamp}"
    diagnostics = RESULTS_DIR / "diagnostics" / run_id
    diagnostics.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run_id, "model": "knn", "dataset": "DataCo",
        "input_file": str(args.input.resolve()), "input_sha256": selection["input_sha256"],
        "selection_run_id": selection["run_id"],
        "selection_manifest": str(args.selection_manifest.resolve()),
        "selection_manifest_sha256": sha256_file(args.selection_manifest),
        "evaluation_script_sha256": sha256_file(Path(__file__)),
        "prediction_time": "order", "split_column": "order_time_split",
        "selected_features": features, "selected_groups": selection["selected_groups"],
        "excluded_features": selection["excluded_features"], "best_params": params,
        "threshold": threshold, "threshold_rule": "y_score >= threshold",
        "final_fit_partitions": ["train", "validation"],
        "selection_validation_metrics": selection["validation_metrics"],
        "test_split_used_for_selection": False,
        "test_predictions_generated": True,
        "external_data_used": False, "mlflow_logged": False,
        "python_version": selection["python_version"],
        "package_versions": selection["package_versions"],
    }
    # Freeze features, parameters, and threshold before loading test outcomes.
    save_json(manifest, diagnostics / "frozen_configuration.json")
    frame = pd.read_csv(args.input, low_memory=False)
    validate_split_table(frame, split_column="order_time_split")
    validate_feature_columns(features, set(frame.columns))
    train = frame.loc[frame["order_time_split"].eq("train")]
    validation = frame.loc[frame["order_time_split"].eq("validation")]
    test = frame.loc[frame["order_time_split"].eq("test")].copy()
    final_fit = pd.concat([train, validation], ignore_index=True)
    if final_fit.empty or test.empty:
        raise ValueError("Final-fit and test partitions must contain rows.")
    if set(final_fit["order_id"]).intersection(test["order_id"]):
        raise ValueError("An order appears in both the final-fit and test partitions.")
    fit_times = pd.to_datetime(final_fit["order_timestamp"], errors="raise")
    test_times = pd.to_datetime(test["order_timestamp"], errors="raise")
    if fit_times.max() >= test_times.min():
        raise ValueError("Final-fit and test timestamps overlap.")
    model = build_knn_pipeline(
        features, n_neighbors=int(params["classifier__n_neighbors"]),
        weights=params["classifier__weights"], p=2,
    )
    started = perf_counter()
    model.fit(final_fit[features], final_fit["is_late"].astype(int))
    fit_seconds = perf_counter() - started
    started = perf_counter()
    with config_context(working_memory=128):
        positive_index = list(model.classes_).index(1)
        probabilities = model.predict_proba(test[features])[:, positive_index]
    prediction_seconds = perf_counter() - started
    predicted = (probabilities >= threshold).astype(int)
    scores = binary_classification_metrics(test["is_late"], predicted, probabilities)
    prediction_path = RESULTS_DIR / "predictions" / f"knn_{timestamp}_test_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = test[["source_row_id", "order_id"]].copy()
    predictions["y_true"] = test["is_late"]
    predictions["y_pred"] = predicted
    predictions["y_score"] = probabilities
    predictions.to_csv(prediction_path, index=False)
    metrics_path = RESULTS_DIR / "metrics" / f"dc_ord_knn_final_{timestamp}_test.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "run_id": run_id, "experiment": "dc_ord_knn_final", "model": "knn",
        "prediction_time": "order", "split_column": "order_time_split",
        "threshold": threshold, "test_rows": len(test), **scores,
    }]).to_csv(metrics_path, index=False)
    figure_dir = RESULTS_DIR / "figures" / "knn" / run_id
    confusion_path = figure_dir / "test_confusion_matrix.png"
    precision_recall_path = figure_dir / "test_precision_recall.png"
    save_confusion_matrix(test["is_late"], predicted, confusion_path, "KNN Held-out Test Confusion Matrix")
    save_precision_recall_curve(test["is_late"], probabilities, precision_recall_path,
                               "KNN Held-out Test Precision-Recall Curve", "KNN")
    model_path = REPO_ROOT / "trained_models" / f"{run_id}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    manifest.update({
        "final_fit_rows": len(final_fit), "test_rows": len(test),
        "final_fit_through": fit_times.max().isoformat(),
        "test_from": test_times.min().isoformat(), "test_through": test_times.max().isoformat(),
        "fit_seconds": fit_seconds, "prediction_seconds": prediction_seconds,
        "test_metrics": scores, "model_file": str(model_path.relative_to(REPO_ROOT)),
        "artifacts": [str(path.relative_to(REPO_ROOT)) for path in
                      [diagnostics / "frozen_configuration.json", metrics_path, prediction_path,
                       confusion_path, precision_recall_path]],
    })
    save_json(manifest, RESULTS_DIR / "manifests" / f"{run_id}.json")
    save_json(manifest, diagnostics / "summary.json")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
