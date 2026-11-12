from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.data.leakage_checks import (
    validate_feature_columns,
    validate_split_table,
)
from src.features.structured_features import feature_groups


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    REPO_ROOT / "data" / "processed" / "DataCo" / "dataco_modeling_table.csv"
)
RESULTS_DIR = REPO_ROOT / "results"
DISPATCH_ONLY_FEATURES = {
    "dispatch_month",
    "dispatch_day_of_week",
    "order_to_dispatch_hours",
}
DATACO_GROUPS = [
    "destination",
    "transactions",
    "customer_profile",
    "type",
]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hash of an input or output file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(value: dict, path: Path) -> None:
    """Save run metadata using the repository's JSON format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )


def load_order_time_data(
        input_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load DataCo and check order grouping and forward-time boundaries."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Modeling table not found: {input_path}")

    frame = pd.read_csv(input_path, low_memory=False)
    validate_split_table(frame, split_column="order_time_split")
    if frame["order_time_split"].isna().any():
        raise ValueError("order_time_split contains missing values.")

    timestamps = pd.to_datetime(frame["order_timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("order_timestamp contains missing or invalid times.")

    split_ranges = {}
    previous_max = None
    for split_name in ("train", "validation", "test"):
        selected = timestamps.loc[frame["order_time_split"].eq(split_name)]
        if selected.empty:
            raise ValueError(f"The {split_name} split is empty.")
        if previous_max is not None and selected.min() <= previous_max:
            raise ValueError("Order-time splits overlap chronologically.")
        split_ranges[split_name] = {
            "first_order_timestamp": selected.min().isoformat(),
            "last_order_timestamp": selected.max().isoformat(),
            "rows": len(selected),
        }
        previous_max = selected.max()

    train_df = frame.loc[frame["order_time_split"].eq("train")].copy()
    validation_df = frame.loc[
        frame["order_time_split"].eq("validation")
    ].copy()
    for selected in (train_df, validation_df):
        if selected["is_late"].nunique() != 2:
            raise ValueError("Train and validation must both contain two classes.")

    manifest = {
        "dataset": "DataCo",
        "input_file": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "prediction_time": "order",
        "split_column": "order_time_split",
        "split_ranges": split_ranges,
        "external_data_used": False,
        "test_split_used_for_selection": False,
        "test_predictions_generated": False,
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")
        },
    }
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True), manifest


def select_order_time_features(
        available_columns: set[str],
        add_groups: list[str],
        exclude_features: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Select DataCo-only predictors using the existing feature groups."""
    unknown_groups = set(add_groups) - set(DATACO_GROUPS)
    if unknown_groups:
        raise ValueError(f"Unsupported DataCo groups: {sorted(unknown_groups)}")
    available_groups = feature_groups(available_columns)
    selected_groups = list(dict.fromkeys(["baseline", "order_timing", *add_groups]))
    selected_features = []
    for group_name in selected_groups:
        columns = available_groups.get(group_name, [])
        if not columns:
            raise ValueError(f"Feature group '{group_name}' has no available columns.")
        for column in columns:
            if column not in selected_features:
                selected_features.append(column)

    requested_exclusions = set(exclude_features)
    unknown_exclusions = requested_exclusions - set(selected_features)
    if unknown_exclusions:
        raise ValueError(f"Cannot exclude unselected features: {sorted(unknown_exclusions)}")
    excluded_features = requested_exclusions | DISPATCH_ONLY_FEATURES.intersection(
        selected_features
    )
    selected_features = [
        column for column in selected_features
        if column not in excluded_features
    ]
    validate_feature_columns(selected_features, available_columns)
    if not selected_features:
        raise ValueError("No features remain after exclusions.")
    return selected_features, selected_groups, sorted(excluded_features)


def make_order_grouped_time_cv_splits(
        train_df: pd.DataFrame,
        n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding chronological folds without splitting an order."""
    frame = train_df.reset_index(drop=True)
    timestamps = pd.to_datetime(frame["order_timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("CV requires valid order timestamps.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    group_keys = frame["order_id"].astype("string")
    missing_order = group_keys.isna()
    group_keys.loc[missing_order] = (
        "source:" + frame.loc[missing_order, "source_row_id"].astype(str)
    )
    group_frame = pd.DataFrame({"group": group_keys, "timestamp": timestamps})
    order_times = group_frame.groupby("group")["timestamp"].max().sort_values()
    unique_times = np.sort(order_times.unique())
    if len(unique_times) <= n_splits:
        raise ValueError("Not enough distinct order times for CV.")

    splits = []
    for train_times, validation_times in TimeSeriesSplit(n_splits=n_splits).split(
        unique_times
    ):
        train_orders = order_times.index[order_times.isin(unique_times[train_times])]
        validation_orders = order_times.index[
            order_times.isin(unique_times[validation_times])
        ]
        train_rows = np.flatnonzero(group_keys.isin(train_orders).to_numpy())
        validation_rows = np.flatnonzero(group_keys.isin(validation_orders).to_numpy())
        if timestamps.iloc[train_rows].max() >= timestamps.iloc[validation_rows].min():
            raise ValueError("CV fold timestamps overlap; review order timestamps.")
        if any(
            frame.iloc[indices]["is_late"].nunique() != 2
            for indices in (train_rows, validation_rows)
        ):
            raise ValueError("Each CV train/validation fold must contain both classes.")
        splits.append((train_rows, validation_rows))
    return splits


def log_experiment(
        manifest: dict,
        metrics: dict,
        artifact_paths: list[Path],
        model,
) -> str:
    """Optionally log a completed local experiment to the team's MLflow store."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("supply-chain-dataco-knn-kmeans")
    with mlflow.start_run(run_name=manifest["run_id"]) as run:
        mlflow.log_params(
            {
                "model": manifest["model"],
                "prediction_time": "order",
                "input_sha256": manifest["input_sha256"],
                "selected_features": ",".join(manifest["selected_features"]),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(manifest, "feature_manifest.json")
        for path in artifact_paths:
            mlflow.log_artifact(str(path))
        mlflow.sklearn.log_model(model, artifact_path="model")
        return run.info.run_id
