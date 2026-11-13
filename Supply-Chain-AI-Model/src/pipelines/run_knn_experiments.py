from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context

from src.evals.metrics import binary_classification_metrics
from src.evals.visualizations import save_confusion_matrix, save_precision_recall_curve
from src.models.baseline.knn import build_knn_pipeline
from src.pipelines.dataco_modeling import (
    DEFAULT_INPUT,
    REPO_ROOT,
    RESULTS_DIR,
    load_order_time_data,
    make_order_grouped_time_cv_splits,
    save_json,
    select_order_time_features,
    sha256_file,
)


GROUP_EXPERIMENTS = [
    ("baseline", [], []),
    ("destination", ["destination"], []),
    ("transactions", ["transactions"], []),
    ("customer_profile", ["customer_profile"], []),
    ("type", ["type"], []),
    ("destination_transactions", ["destination", "transactions"], []),
    ("destination_customer", ["destination", "customer_profile"], []),
    ("all_groups", ["destination", "transactions", "customer_profile", "type"], []),
    ("previous_configuration", ["destination", "transactions"], ["Sales"]),
]


def sample_order_rows(frame: pd.DataFrame, rows: np.ndarray, max_orders: int, seed: int) -> np.ndarray:
    """Sample whole orders inside an existing chronological fold."""
    selected = frame.iloc[rows]
    keys = selected["order_id"].astype("string")
    missing = keys.isna()
    keys.loc[missing] = "source:" + selected.loc[missing, "source_row_id"].astype(str)
    orders = keys.drop_duplicates().to_numpy()
    if len(orders) <= max_orders:
        return rows.copy()
    sampled = np.random.default_rng(seed).choice(orders, size=max_orders, replace=False)
    return rows[keys.isin(sampled).to_numpy()]


def neighbor_probabilities(distances: np.ndarray, targets: np.ndarray, weights: str) -> np.ndarray:
    """Calculate sklearn-equivalent binary votes from one exact neighbor query."""
    if weights == "uniform":
        return targets.mean(axis=1)
    if weights != "distance":
        raise ValueError("Unsupported neighbor weights.")
    votes = np.divide(1.0, distances, out=np.zeros_like(distances), where=distances != 0)
    exact = distances == 0
    exact_rows = exact.any(axis=1)
    votes[exact_rows] = exact[exact_rows].astype(float)
    return (votes * targets).sum(axis=1) / votes.sum(axis=1)


def evaluate_fold(frame: pd.DataFrame, features: list[str], indices: tuple, neighbors: int) -> list[dict]:
    """Fit fold-only preprocessing and share one query between weighting methods."""
    train_rows, validation_rows = indices
    train = frame.iloc[train_rows]
    validation = frame.iloc[validation_rows]
    y_train = train["is_late"].to_numpy(dtype=int)
    y_validation = validation["is_late"].to_numpy(dtype=int)
    if min(len(np.unique(y_train)), len(np.unique(y_validation))) != 2:
        raise ValueError("Both fold partitions must contain both classes.")
    if neighbors > len(train):
        raise ValueError("Neighbor count exceeds fold training rows.")
    pipeline = build_knn_pipeline(features, n_neighbors=neighbors)
    started = perf_counter()
    pipeline.fit(train[features], y_train)
    fit_seconds = perf_counter() - started
    transformed = pipeline.named_steps["preprocessor"].transform(validation[features])
    started = perf_counter()
    with config_context(working_memory=128):
        distances, positions = pipeline.named_steps["classifier"].kneighbors(transformed)
    query_seconds = perf_counter() - started
    targets = y_train[positions]
    rows = []
    for weights in ("uniform", "distance"):
        probabilities = neighbor_probabilities(distances, targets, weights)
        metrics = binary_classification_metrics(
            y_validation, (probabilities >= 0.5).astype(int), probabilities,
        )
        rows.append(
            {
                "n_neighbors": neighbors, "weights": weights,
                "train_rows": len(train), "validation_rows": len(validation),
                "fit_seconds": fit_seconds, "neighbor_query_seconds": query_seconds,
                **{f"cv_{name}": value for name, value in metrics.items()},
            }
        )
    return rows


def make_config(name: str, groups: list[str], exclusions: list[str], columns: set[str]) -> dict:
    features, selected_groups, excluded = select_order_time_features(columns, groups, exclusions)
    return {"name": name, "groups": groups, "selected_groups": selected_groups,
            "features": features, "exclusions": exclusions, "excluded_features": excluded}


def compare_configs(rows: pd.DataFrame, weights: str = "distance") -> pd.DataFrame:
    """Rank configurations on mean training-only CV average precision."""
    selected = rows.loc[rows["weights"].eq(weights)].copy()
    metrics = [column for column in selected if column.startswith("cv_")]
    result = selected.groupby(["config", "n_features", "n_neighbors", "weights"], as_index=False)[metrics].mean()
    spread = selected.groupby(["config", "n_neighbors", "weights"])["cv_average_precision"].std(ddof=0)
    result["cv_average_precision_std"] = [
        float(spread.loc[(row["config"], row["n_neighbors"], row["weights"])])
        for _, row in result.iterrows()
    ]
    return result.sort_values(
        ["cv_average_precision", "n_features", "config"], ascending=[False, True, True],
    ).reset_index(drop=True)


def save_comparison_plot(table: pd.DataFrame, path: Path, title: str) -> None:
    ordered = table.sort_values("cv_average_precision")
    figure, axis = plt.subplots(figsize=(10, max(4, len(table) * 0.35)))
    axis.barh(ordered["config"], ordered["cv_average_precision"], xerr=ordered["cv_average_precision_std"], color="steelblue")
    axis.set(title=title, xlabel="Mean chronological CV average precision (fold SD)")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DataCo-only KNN feature and tuning experiments.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--screen-train-orders", type=int, default=4000)
    parser.add_argument("--screen-validation-orders", type=int, default=1500)
    parser.add_argument("--n-neighbors", nargs="+", type=int, default=[15, 31, 61, 101])
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.screen_train_orders, args.screen_validation_orders, args.workers, *args.n_neighbors) < 1:
        raise ValueError("Sampling sizes, workers, and neighbors must be positive.")
    train, validation, manifest = load_order_time_data(args.input.resolve())
    columns = set(train.columns)
    full_folds = make_order_grouped_time_cv_splits(train, 3)
    screen_folds = [
        (sample_order_rows(train, left, args.screen_train_orders, 42 + fold),
         sample_order_rows(train, right, args.screen_validation_orders, 142 + fold))
        for fold, (left, right) in enumerate(full_folds)
    ]
    protocol = {
        "input_sha256": manifest["input_sha256"], "versions": manifest["package_versions"],
        "screen_train_orders": args.screen_train_orders,
        "screen_validation_orders": args.screen_validation_orders,
        "folds": 3, "fixed_screen_neighbors": 31, "fixed_screen_weights": "distance",
        "neighbor_candidates": sorted(set(args.n_neighbors + [31])),
        "group_experiments": GROUP_EXPERIMENTS,
        "feature_exclusions": "leave each selected feature out individually; also test combined drops improving sampled CV AP by more than 0.001",
        "full_confirmation": "baseline, winning group set, best single exclusion, and combined improving exclusions; deduplicate identical feature lists",
        "selection": "highest mean training CV average precision; fewer features and lexical name break exact ties",
        "threshold": 0.5, "test_evaluation": False,
        "source_hashes": {
            name: sha256_file(REPO_ROOT / name)
            for name in ["src/pipelines/run_knn_experiments.py", "src/pipelines/dataco_modeling.py",
                         "src/models/baseline/knn.py", "src/models/baseline/preprocessing.py",
                         "src/features/structured_features.py"]
        },
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.resume:
        run_dir = args.resume.resolve()
        state = json.loads((run_dir / "progress.json").read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume data, source, versions, or protocol differ from the saved run.")
        run_id = state["run_id"]
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"knn_experiments_order_{timestamp}"
        run_dir = RESULTS_DIR / "diagnostics" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        state = {"run_id": run_id, "fingerprint": fingerprint, "completed": {}}
        save_json({**manifest, "run_id": run_id, "protocol": protocol, "fingerprint": fingerprint}, run_dir / "plan.json")
    timestamp = run_id.split("order_")[1]
    figure_dir = RESULTS_DIR / "figures" / "knn" / run_id
    figure_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint() -> None:
        temporary = run_dir / "progress.tmp.json"
        save_json(state, temporary)
        temporary.replace(run_dir / "progress.json")

    checkpoint()
    fold_rows = []
    screen_ids = []
    for phase, folds in (("screen", screen_folds), ("full", full_folds)):
        for fold, (left, right) in enumerate(folds, 1):
            fold_rows.append({"phase": phase, "fold": fold, "train_rows": len(left), "validation_rows": len(right),
                              "train_through": train.iloc[left]["order_timestamp"].max(),
                              "validation_from": train.iloc[right]["order_timestamp"].min(),
                              "validation_through": train.iloc[right]["order_timestamp"].max()})
            if phase == "screen":
                for role, indices in (("train", left), ("validation", right)):
                    table = train.iloc[indices][["source_row_id", "order_id"]].copy()
                    table["fold"] = fold
                    table["role"] = role
                    screen_ids.append(table)
    pd.DataFrame(fold_rows).to_csv(run_dir / "folds.csv", index=False)
    pd.concat(screen_ids).to_csv(run_dir / "screen_source_rows.csv", index=False)

    def run_stage(configs: list[dict], phase: str, neighbors: list[int], stage: str) -> pd.DataFrame:
        folds = screen_folds if phase == "screen" else full_folds
        pending = {}
        task_keys = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for config in configs:
                for k in neighbors:
                    for fold, indices in enumerate(folds, 1):
                        key = hashlib.sha256(json.dumps([phase, config["features"], k, fold]).encode()).hexdigest()
                        task_keys.append((key, config, fold))
                        if key not in state["completed"] and key not in pending.values():
                            pending[executor.submit(evaluate_fold, train, config["features"], indices, k)] = key
            for future in as_completed(pending):
                key = pending[future]
                state["completed"][key] = future.result()
                checkpoint()
                print(f"{stage}: completed {len(state['completed'])} saved fold/neighbor queries", flush=True)
        rows = []
        for key, config, fold in task_keys:
            for row in state["completed"][key]:
                rows.append({"stage": stage, "config": config["name"], "n_features": len(config["features"]), "fold": fold, **row})
        result = pd.DataFrame(rows)
        result.to_csv(run_dir / f"{stage}_fold_metrics.csv", index=False)
        return result

    group_configs = [make_config(name, groups, exclusions, columns) for name, groups, exclusions in GROUP_EXPERIMENTS]
    group_rows = run_stage(group_configs, "screen", [31], "feature_groups")
    group_scores = compare_configs(group_rows)
    group_scores.to_csv(run_dir / "feature_group_comparison.csv", index=False)
    selected_group = next(config for config in group_configs if config["name"] == group_scores.iloc[0]["config"])
    save_comparison_plot(group_scores, figure_dir / "feature_groups.png", "KNN Feature Groups: Sampled Training-only CV")
    print(f"Screened group winner: {selected_group['name']}", flush=True)

    exclusion_configs = [selected_group]
    for index, feature in enumerate(selected_group["features"], 1):
        name = f"drop_{index:02d}_{feature.replace(' ', '_')}"
        exclusion_configs.append(make_config(name, selected_group["groups"], selected_group["exclusions"] + [feature], columns))
    exclusion_rows = run_stage(exclusion_configs, "screen", [31], "feature_exclusions")
    exclusion_scores = compare_configs(exclusion_rows)
    baseline_ap = float(group_scores.iloc[0]["cv_average_precision"])
    exclusions_to_combine = []
    for config in exclusion_configs[1:]:
        score = float(exclusion_scores.loc[exclusion_scores["config"].eq(config["name"]), "cv_average_precision"].iloc[0])
        if score > baseline_ap + 0.001:
            exclusions_to_combine.extend(set(config["exclusions"]) - set(selected_group["exclusions"]))
    if 1 < len(exclusions_to_combine) < len(selected_group["features"]):
        combined = make_config("combined_improving_exclusions", selected_group["groups"],
                               selected_group["exclusions"] + sorted(set(exclusions_to_combine)), columns)
        exclusion_configs.append(combined)
        extra = run_stage([combined], "screen", [31], "combined_exclusions")
        exclusion_rows = pd.concat([exclusion_rows, extra], ignore_index=True)
        exclusion_scores = compare_configs(exclusion_rows)
    exclusion_scores.to_csv(run_dir / "feature_exclusion_comparison.csv", index=False)
    save_comparison_plot(exclusion_scores, figure_dir / "feature_exclusions.png", "KNN Feature Exclusions: Sampled Training-only CV")

    best_single_name = compare_configs(exclusion_rows.loc[~exclusion_rows["config"].eq("combined_improving_exclusions")]).iloc[0]["config"]
    best_single = next(config for config in exclusion_configs if config["name"] == best_single_name)
    candidates = [group_configs[0], selected_group, best_single]
    candidates += [config for config in exclusion_configs if config["name"] == "combined_improving_exclusions"]
    finalists = []
    seen = set()
    for config in candidates:
        key = tuple(config["features"])
        if key not in seen:
            finalists.append(config)
            seen.add(key)
    full_rows = run_stage(finalists, "full", [31], "full_data_confirmation")
    full_scores = compare_configs(full_rows)
    full_scores.to_csv(run_dir / "full_data_comparison.csv", index=False)
    save_comparison_plot(full_scores, figure_dir / "full_data_confirmation.png", "KNN Finalists: Full Training-only CV")
    selected = next(config for config in finalists if config["name"] == full_scores.iloc[0]["config"])
    print(f"Full-data feature winner: {selected['name']}", flush=True)

    tuning_rows = run_stage([selected], "full", protocol["neighbor_candidates"], "hyperparameter_tuning")
    tuning_scores = pd.concat([compare_configs(tuning_rows, weights) for weights in ("uniform", "distance")]).sort_values(
        ["cv_average_precision", "n_neighbors", "weights"], ascending=[False, True, True],
    )
    tuning_scores.to_csv(run_dir / "hyperparameter_comparison.csv", index=False)
    best = tuning_scores.iloc[0]
    figure, axis = plt.subplots(figsize=(8, 5))
    for weights, group in tuning_scores.groupby("weights"):
        group = group.sort_values("n_neighbors")
        axis.errorbar(group["n_neighbors"], group["cv_average_precision"], yerr=group["cv_average_precision_std"], marker="o", capsize=4, label=weights)
    axis.set(title="KNN Tuning: Full Training-only Chronological CV", xlabel="Neighbors", ylabel="Average precision (fold SD)")
    axis.legend(title="Weights")
    figure.tight_layout()
    figure.savefig(figure_dir / "hyperparameter_tuning.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    model = build_knn_pipeline(selected["features"], int(best["n_neighbors"]), str(best["weights"]))
    started = perf_counter()
    model.fit(train[selected["features"]], train["is_late"].astype(int))
    fit_seconds = perf_counter() - started
    started = perf_counter()
    with config_context(working_memory=128):
        probabilities = model.predict_proba(validation[selected["features"]])[:, list(model.classes_).index(1)]
    prediction_seconds = perf_counter() - started
    predicted = (probabilities >= 0.5).astype(int)
    metrics = binary_classification_metrics(validation["is_late"], predicted, probabilities)
    prediction_path = RESULTS_DIR / "predictions" / f"knn_{timestamp}_val_predictions.csv"
    predictions = validation[["source_row_id", "order_id"]].copy()
    predictions["y_true"] = validation["is_late"]
    predictions["y_pred"] = predicted
    predictions["y_score"] = probabilities
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(prediction_path, index=False)
    metrics_path = RESULTS_DIR / "metrics" / f"dc_ord_knn_experiments_{timestamp}_validation.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "run_id": run_id, "experiment": "dc_ord_knn_experiments", "model": "knn",
        "feature_groups": ",".join(selected["selected_groups"]), "prediction_time": "order",
        "split_column": "order_time_split", "excluded_features": ",".join(selected["excluded_features"]),
        "threshold": 0.5, "n_neighbors": int(best["n_neighbors"]), "weights": best["weights"],
        **{f"validation_{name}": value for name, value in metrics.items()},
    }]).to_csv(metrics_path, index=False)
    save_confusion_matrix(validation["is_late"], predicted, figure_dir / "validation_confusion_matrix.png", "KNN Order-time Validation")
    save_precision_recall_curve(validation["is_late"], probabilities, figure_dir / "validation_precision_recall.png", "KNN Order-time Validation", "KNN")
    model_path = REPO_ROOT / "trained_models" / f"{run_id}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    artifacts = [*sorted(run_dir.glob("*.csv")), run_dir / "plan.json", run_dir / "progress.json",
                 *sorted(figure_dir.glob("*.png")), metrics_path, prediction_path]
    manifest.update({
        "run_id": run_id, "model": "knn", "protocol": protocol,
        "selected_configuration": selected["name"], "selected_groups": selected["selected_groups"],
        "selected_features": selected["features"], "excluded_features": selected["excluded_features"],
        "best_params": {"classifier__n_neighbors": int(best["n_neighbors"]), "classifier__weights": str(best["weights"])},
        "best_mean_cv_score": float(best["cv_average_precision"]), "validation_metrics": metrics,
        "threshold": 0.5, "threshold_rule": "y_score >= 0.5", "fit_seconds": fit_seconds,
        "prediction_seconds": prediction_seconds, "mlflow_logged": False,
        "model_file": str(model_path.relative_to(REPO_ROOT)),
        "selection_warning": "Repeated training-CV selection is exploratory; validation was also used in the earlier November 9 experiment. No test scores used.",
        "artifacts": [str(path.relative_to(REPO_ROOT)) for path in artifacts],
    })
    save_json(manifest, RESULTS_DIR / "manifests" / f"{run_id}.json")
    save_json(manifest, run_dir / "summary.json")
    print(json.dumps({"selected": selected, "best": manifest["best_params"], "validation": metrics}, indent=2), flush=True)
    print("The test split was not used.", flush=True)


if __name__ == "__main__":
    main()
