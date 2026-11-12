from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.data.leakage_checks import validate_feature_columns
from src.evals.clustering_metrics import save_fitted_kmeans_metrics
from src.evals.model_diagnostics import plot_cluster_labels, plot_kmeans_scores
from src.models.baseline.k_means import build_kmeans_pipeline
from src.pipelines.dataco_modeling import (
    DEFAULT_INPUT,
    REPO_ROOT,
    RESULTS_DIR,
    load_order_time_data,
    log_experiment,
    save_json,
)


DEFAULT_FEATURES = [
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Order Item Total",
]
NUMERIC_ORDER_FEATURES = [
    *DEFAULT_FEATURES,
    "Days for shipment (scheduled)",
    "Order Item Discount",
    "Sales",
    "order_month",
    "order_day_of_week",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and profile DataCo-only order-time K-means clusters."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--features", nargs="+", choices=NUMERIC_ORDER_FEATURES,
        default=DEFAULT_FEATURES,
    )
    parser.add_argument("--n-clusters", nargs="+", type=int, default=list(range(2, 9)))
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--stability-seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    return parser.parse_args()


def build_assignments(
        frame: pd.DataFrame,
        labels: np.ndarray,
        split_name: str,
) -> pd.DataFrame:
    """Keep cluster assignments aligned to source rows and post-fit labels."""
    if len(frame) != len(labels):
        raise ValueError("Cluster labels and source rows have different lengths.")
    result = frame[["source_row_id", "order_id", "is_late"]].copy()
    result["split"] = split_name
    result["cluster"] = np.asarray(labels)
    return result


def build_cluster_profiles(
        frame: pd.DataFrame,
        labels: np.ndarray,
        selected_features: list[str],
        split_name: str,
) -> pd.DataFrame:
    """Summarize clusters in original units; labels are descriptive only."""
    if len(frame) != len(labels):
        raise ValueError("Cluster labels and profile rows have different lengths.")
    selected = frame[selected_features + ["is_late"]].copy()
    selected["cluster"] = np.asarray(labels)
    rows = []
    for cluster, group in selected.groupby("cluster", sort=True):
        row = {
            "split": split_name,
            "cluster": int(cluster),
            "rows": len(group),
            "row_share": len(group) / len(selected),
            "late_rate": float(group["is_late"].mean()),
        }
        for column in selected_features:
            row[f"mean_{column}"] = float(group[column].mean())
            row[f"median_{column}"] = float(group[column].median())
        rows.append(row)
    return pd.DataFrame(rows)


def save_profile_plots(
        profiles: pd.DataFrame,
        selected_features: list[str],
        output_dir: Path,
        run_id: str,
) -> list[Path]:
    """Compare training and validation cluster sizes, rates, and profiles."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for column, axis, title in (
        ("row_share", axes[0], "Cluster Size"),
        ("late_rate", axes[1], "Late Shipment Share (Post-fit)"),
    ):
        profiles.pivot(index="cluster", columns="split", values=column).plot.bar(
            ax=axis, color=["steelblue", "darkorange"],
        )
        axis.set(title=title, xlabel="Cluster", ylabel="Share", ylim=(0, 1))
        axis.tick_params(axis="x", rotation=0)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("DataCo Order-time K-means: Training vs Validation")
    figure.tight_layout()
    sizes_path = output_dir / f"{run_id}_profiles.png"
    figure.savefig(sizes_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(
        1, len(selected_features), figsize=(4 * len(selected_features), 4.5),
        squeeze=False,
    )
    for column, axis in zip(selected_features, axes[0], strict=True):
        profiles.pivot(
            index="cluster", columns="split", values=f"mean_{column}",
        ).plot.bar(ax=axis, color=["steelblue", "darkorange"], legend=False)
        axis.set(title=column.replace("Order Item ", ""), xlabel="Cluster", ylabel="Mean")
        axis.tick_params(axis="x", rotation=0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right")
    figure.suptitle("DataCo Cluster Profiles in Original Units")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    means_path = output_dir / f"{run_id}_feature_means.png"
    figure.savefig(means_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return [sizes_path, means_path]


def main() -> None:
    args = parse_args()
    if min(args.n_clusters) < 2:
        raise ValueError("Each cluster count must be at least 2.")
    if args.sample_size < 3 or args.n_init < 1 or args.max_iter < 1:
        raise ValueError("Sample size, n_init, or max_iter is invalid.")
    if args.mlflow:
        import mlflow

    train_df, validation_df, manifest = load_order_time_data(args.input.resolve())
    selected_features = list(dict.fromkeys(args.features))
    validate_feature_columns(selected_features, set(train_df.columns))
    if max(args.n_clusters) >= min(len(train_df), args.sample_size):
        raise ValueError("Cluster counts must be smaller than the metric sample.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"kmeans_order_{timestamp}"
    diagnostics_dir = RESULTS_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = RESULTS_DIR / "figures" / "diagnostics" / "kmeans"
    figure_dir.mkdir(parents=True, exist_ok=True)
    scores_path = diagnostics_dir / f"{run_id}_scores.csv"

    pipeline = build_kmeans_pipeline(
        selected_features, random_state=args.random_state,
        n_init=args.n_init, max_iter=args.max_iter,
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    X_train = preprocessor.fit_transform(train_df[selected_features])
    fitted_models = []
    fit_seconds = []
    for k in sorted(set(args.n_clusters)):
        model = KMeans(
            n_clusters=k, random_state=args.random_state,
            n_init=args.n_init, max_iter=args.max_iter, algorithm="lloyd",
        )
        started = perf_counter()
        model.fit(X_train)
        elapsed = perf_counter() - started
        fitted_models.append(model)
        fit_seconds.append(elapsed)
        print(f"k={k}: inertia={model.inertia_:.2f}, fit_seconds={elapsed:.2f}", flush=True)

    save_fitted_kmeans_metrics(
        fitted_models, X_train, scores_path,
        sample_size=args.sample_size, random_state=args.random_state,
    )
    scores = pd.read_csv(scores_path)
    scores["fit_seconds"] = fit_seconds
    scores["n_iter"] = [model.n_iter_ for model in fitted_models]
    scores["smallest_cluster_rows"] = [
        int(np.bincount(model.labels_, minlength=model.n_clusters).min())
        for model in fitted_models
    ]
    scores.to_csv(scores_path, index=False)
    eligible = scores.dropna(subset=["silhouette_score"])
    if eligible.empty:
        raise ValueError("No candidate produced a valid silhouette score.")
    best_k = int(
        eligible.sort_values(["silhouette_score", "k"], ascending=[False, True]).iloc[0]["k"]
    )
    best_model = next(model for model in fitted_models if model.n_clusters == best_k)
    pipeline.set_params(clusterer=best_model)

    # Seed stability uses training predictors only, with a fixed audit sample.
    rng = np.random.default_rng(args.random_state)
    sample_rows = rng.choice(len(train_df), size=min(5000, len(train_df)), replace=False)
    seed_labels = {args.random_state: best_model.predict(X_train[sample_rows])}
    for seed in dict.fromkeys(args.stability_seeds):
        if seed in seed_labels:
            continue
        repeated = KMeans(
            n_clusters=best_k, random_state=seed,
            n_init=args.n_init, max_iter=args.max_iter, algorithm="lloyd",
        ).fit(X_train)
        seed_labels[seed] = repeated.predict(X_train[sample_rows])
    stability_rows = [
        {
            "k": best_k, "seed_a": first, "seed_b": second,
            "sample_rows": len(sample_rows),
            "adjusted_rand_index": adjusted_rand_score(seed_labels[first], seed_labels[second]),
        }
        for first, second in combinations(seed_labels, 2)
    ]
    stability_path = diagnostics_dir / f"{run_id}_stability.csv"
    pd.DataFrame(
        stability_rows,
        columns=["k", "seed_a", "seed_b", "sample_rows", "adjusted_rand_index"],
    ).to_csv(stability_path, index=False)

    # Labels are attached only after k and the fitted model have been selected.
    started = perf_counter()
    validation_labels = pipeline.predict(validation_df[selected_features])
    validation_prediction_seconds = perf_counter() - started
    X_validation = preprocessor.transform(validation_df[selected_features])
    validation_sample = np.random.default_rng(args.random_state).choice(
        len(validation_df), size=min(args.sample_size, len(validation_df)), replace=False,
    )
    sampled_labels = validation_labels[validation_sample]
    validation_metrics = {
        "silhouette_score": None,
        "calinski_harabasz_score": None,
        "davies_bouldin_score": None,
    }
    if 1 < len(np.unique(sampled_labels)) < len(sampled_labels):
        sampled_values = X_validation[validation_sample]
        validation_metrics = {
            "silhouette_score": float(silhouette_score(sampled_values, sampled_labels)),
            "calinski_harabasz_score": float(calinski_harabasz_score(sampled_values, sampled_labels)),
            "davies_bouldin_score": float(davies_bouldin_score(sampled_values, sampled_labels)),
        }
    validation_metrics_path = diagnostics_dir / f"{run_id}_validation_metrics.csv"
    pd.DataFrame(
        [{"k": best_k, "metric_sample_size": len(validation_sample), **validation_metrics}]
    ).to_csv(validation_metrics_path, index=False)
    train_assignments = build_assignments(train_df, best_model.labels_, "train")
    validation_assignments = build_assignments(validation_df, validation_labels, "validation")
    train_path = diagnostics_dir / f"{run_id}_train_assignments.csv"
    validation_path = diagnostics_dir / f"{run_id}_validation_assignments.csv"
    train_assignments.to_csv(train_path, index=False)
    validation_assignments.to_csv(validation_path, index=False)
    profiles = pd.concat(
        [
            build_cluster_profiles(train_df, best_model.labels_, selected_features, "train"),
            build_cluster_profiles(validation_df, validation_labels, selected_features, "validation"),
        ],
        ignore_index=True,
    )
    profile_path = diagnostics_dir / f"{run_id}_cluster_profiles.csv"
    profiles.to_csv(profile_path, index=False)
    center_path = diagnostics_dir / f"{run_id}_centers.csv"
    centers = preprocessor.named_transformers_["numeric"].named_steps["scaler"].inverse_transform(
        best_model.cluster_centers_
    )
    center_frame = pd.DataFrame(centers, columns=selected_features)
    center_frame.insert(0, "cluster", range(best_k))
    center_frame.to_csv(center_path, index=False)

    artifact_paths = [
        scores_path, stability_path, train_path, validation_path, profile_path, center_path,
        validation_metrics_path,
        plot_kmeans_scores(scores_path, figure_dir),
        plot_cluster_labels(train_path, figure_dir),
        *save_profile_plots(profiles, selected_features, figure_dir, run_id),
    ]
    manifest.update(
        {
            "run_id": run_id,
            "model": "kmeans",
            "selected_features": selected_features,
            "candidate_clusters": sorted(set(args.n_clusters)),
            "selected_k": best_k,
            "selection_metric": "highest_training_sample_silhouette; smaller_k_breaks_ties",
            "metric_sample_size": min(args.sample_size, len(train_df)),
            "inertia_rows": len(train_df),
            "metric_sample_random_state": args.random_state,
            "random_state": args.random_state,
            "n_init": args.n_init,
            "max_iter": args.max_iter,
            "stability_seeds": list(seed_labels),
            "label_used_for_fitting_or_selection": False,
            "validation_prediction_seconds": validation_prediction_seconds,
            "validation_metrics": validation_metrics,
            "training_late_rate": float(train_df["is_late"].mean()),
            "validation_late_rate": float(validation_df["is_late"].mean()),
            "artifacts": [str(path.relative_to(REPO_ROOT)) for path in artifact_paths],
            "mlflow_logged": False,
        }
    )
    if args.save_model:
        import joblib

        model_path = REPO_ROOT / "trained_models" / f"{run_id}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path, compress=3)
        manifest["model_file"] = str(model_path.relative_to(REPO_ROOT))
    if args.mlflow:
        selected_row = scores.loc[scores["k"].eq(best_k)].iloc[0]
        metrics = {
            name: float(selected_row[name])
            for name in ("inertia", "silhouette_score", "calinski_harabasz_score", "davies_bouldin_score")
            if np.isfinite(selected_row[name])
        }
        manifest["mlflow_run_id"] = log_experiment(manifest, metrics, artifact_paths, pipeline)
        manifest["mlflow_logged"] = True
    save_json(manifest, RESULTS_DIR / "manifests" / f"{run_id}.json")
    print(f"Selected k={best_k}")
    print(scores.to_string(index=False))
    print(profiles.to_string(index=False))
    print("The test split was not used.")


if __name__ == "__main__":
    main()
