from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from src.data.leakage_checks import validate_feature_columns
from src.models.advanced.dbscan import build_dbscan_pipeline
from src.models.baseline.preprocessing import NUMERIC_FEATURES
from src.pipelines.dataco_modeling import (
    DEFAULT_INPUT,
    REPO_ROOT,
    RESULTS_DIR,
    load_order_time_data,
    save_json,
)

DEFAULT_FEATURES = [
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Order Item Total",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run DBSCAN on a deterministic sample of DataCo order-time "
            "training rows."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--features",
        nargs="+",
        default=DEFAULT_FEATURES,
        help="Numeric modeling-table columns to cluster.",
    )

    parser.add_argument("--eps", type=float, default=0.8)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--metric-sample-size", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()

def calculate_silhouette(
    transformed: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int,
    random_state: int,
) -> tuple[float | None, int]:

    """Calculate silhouette on non-noise rows if at least two clusters remain."""
    non_noise_indices = np.flatnonzero(labels != -1)
    non_noise_labels = labels[non_noise_indices]

    if len(np.unique(non_noise_labels)) < 2:
        return None, 0

    rng = np.random.default_rng(random_state)
    if len(non_noise_indices) > sample_size:
        selected = rng.choice(
            non_noise_indices,
            size=sample_size,
            replace=False,
        )
    else:
        selected = non_noise_indices

    selected_labels = labels[selected]
    unique_labels = np.unique(selected_labels)
    if len(unique_labels) < 2 or len(selected_labels) <= len(unique_labels):
        return None, len(selected)

    score = float(silhouette_score(transformed[selected], selected_labels))
    return score, len(selected)


def build_cluster_profiles(
    frame: pd.DataFrame,
    labels: np.ndarray,
    features: list[str],
) -> pd.DataFrame:
    """Describe fitted clusters; lateness rates are post-fit only."""
    if len(frame) != len(labels):
        raise ValueError("Cluster labels and sampled rows have different lengths.")

    selected = frame[[*features, "is_late"]].copy()
    selected["cluster"] = labels

    records = []
    for cluster, group in selected.groupby("cluster", sort=True):
        record: dict[str, int | float] = {
            "cluster": int(cluster),
            "rows": int(len(group)),
            "row_share": float(len(group) / len(selected)),
            "late_rate": float(group["is_late"].mean()),
        }

        for feature in features:
            record[f"mean_{feature}"] = float(group[feature].mean())
            record[f"median_{feature}"] = float(group[feature].median())

        records.append(record)

    return pd.DataFrame(records)


def main() -> None:
    args = parse_args()

    if not np.isfinite(args.eps) or args.eps <= 0:
        raise ValueError("--eps must be a finite positive number.")
    if args.min_samples < 1:
        raise ValueError("--min-samples must be positive.")
    if args.sample_size < 3:
        raise ValueError("--sample-size must be at least 3.")
    if args.metric_sample_size < 3:
        raise ValueError("--metric-sample-size must be at least 3.")

    features = list(dict.fromkeys(args.features))
    non_numeric = sorted(set(features) - NUMERIC_FEATURES)

    if non_numeric:
        raise ValueError(
            "This DBSCAN runner currently accepts numeric features only: "
            f"{non_numeric}"
        )

    train_df, _validation_df, manifest = load_order_time_data(
        args.input.resolve()
    )
    validate_feature_columns(features, set(train_df.columns))

    rng = np.random.default_rng(args.random_state)
    sample_indices = rng.choice(
        len(train_df),
        size=min(args.sample_size, len(train_df)),
        replace=False,
    )
    sample_df = train_df.iloc[sample_indices].reset_index(drop=True)

    pipeline = build_dbscan_pipeline(
        features,
        eps=args.eps,
        min_samples=args.min_samples,
    )
    labels = np.asarray(pipeline.fit_predict(sample_df[features]))
    transformed = pipeline.named_steps["preprocessor"].transform(
        sample_df[features]
    )

    cluster_labels, cluster_sizes = np.unique(
        labels[labels != -1],
        return_counts=True,
    )
    noise_rows = int(np.count_nonzero(labels == -1))

    silhouette, silhouette_rows = calculate_silhouette(
        transformed,
        labels,
        sample_size=min(args.metric_sample_size, len(labels)),
        random_state=args.random_state,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"dbscan_order_{timestamp}"

    output_dir = RESULTS_DIR / "diagnostics" / "dbscan"
    output_dir.mkdir(parents=True, exist_ok=True)

    assignments = sample_df[["source_row_id", "order_id", "is_late"]].copy()
    assignments["cluster"] = labels
    assignments_path = output_dir / f"{run_id}_assignments.csv"
    assignments.to_csv(assignments_path, index=False)

    profiles = build_cluster_profiles(sample_df, labels, features)
    profiles_path = output_dir / f"{run_id}_cluster_profiles.csv"
    profiles.to_csv(profiles_path, index=False)

    metrics = {
        "run_id": run_id,
        "eps": args.eps,
        "min_samples": args.min_samples,
        "metric": "euclidean",
        "sample_rows": int(len(sample_df)),
        "cluster_count_excluding_noise": int(len(cluster_labels)),
        "noise_rows": noise_rows,
        "noise_rate": float(noise_rows / len(labels)),
        "smallest_cluster_rows": (
            int(cluster_sizes.min()) if len(cluster_sizes) else None
        ),
        "largest_cluster_rows": (
            int(cluster_sizes.max()) if len(cluster_sizes) else None
        ),
        "silhouette_non_noise": silhouette,
        "silhouette_sample_rows": silhouette_rows,
    }

    metrics_path = output_dir / f"{run_id}_metrics.json"
    save_json(metrics, metrics_path)

    manifest.update(
        {
            "run_id": run_id,
            "model": "dbscan",
            "selected_features": features,
            "eps": args.eps,
            "min_samples": args.min_samples,
            "metric": "euclidean",
            "random_state": args.random_state,
            "sample_rows": int(len(sample_df)),
            "selection_target_used": False,
            "validation_used": False,
            "test_split_used": False,
            "cluster_metrics": metrics,
            "artifacts": [
                str(path.relative_to(REPO_ROOT))
                for path in (
                    assignments_path,
                    profiles_path,
                    metrics_path,
                )
            ],
        }
    )

    manifest_path = RESULTS_DIR / "manifests" / f"{run_id}.json"
    save_json(manifest, manifest_path)

    print(f"Saved DBSCAN metrics: {metrics_path}")
    print(f"Saved cluster assignments: {assignments_path}")
    print(f"Saved cluster profiles: {profiles_path}")
    print(f"Saved run manifest: {manifest_path}")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(
        "DBSCAN does not provide predict for unseen rows; "
        "validation and test were not scored."
    )


if __name__ == "__main__":
    main()
