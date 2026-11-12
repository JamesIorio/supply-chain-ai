from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from src.data.clean_data import clean_dataco
from src.data.load_data import load_dataco
from src.data.targets import build_dataco_targets
from src.features.structured_features import build_dataco_features

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "DataCo"
    / "DataCoSupplyChainDataset.csv"
)
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "DataCo"

TARGET_COLUMNS = ["is_late", "delay_days"]
DISPATCH_COLUMN = "Shipping date (DateOrders)"
ORDER_COLUMN = "Order Id"

def sha256_file(path: Path) -> str:
    """Return a stable content hash for the input file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()

def package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None

def make_grouped_time_split(
    metadata: pd.DataFrame,
    timestamp_column: str,
    split_column: str,
) -> tuple[pd.Series, dict[str, str]]:
    """
    Split chronologically by a timestamp while keeping each order together.

    Split ratios are approximately 70% train, 15% validation, and 15% test,
    measured over distinct timestamps in the selected column.
    """

    order_ids = metadata["order_id"].astype("string")
    source_ids = metadata["source_row_id"].astype("string")

    group_keys = order_ids.copy()
    missing_order = group_keys.isna()
    group_keys.loc[missing_order] = (
        "missing-order-row-" + source_ids.loc[missing_order]
    )

    group_frame = pd.DataFrame(
        {
            "group_key": group_keys,
            "timestamp": metadata[timestamp_column],
        },
        index=metadata.index,
    )

    # If an order has multiple rows, assign all its rows using its latest
    # timestamp for the selected prediction scenario.

    group_times = (
        group_frame.groupby("group_key", sort=False)["timestamp"]
        .max()
        .dropna()
        .sort_values()
    )

    distinct_timestamps = pd.Index(
        group_times.drop_duplicates().sort_values()
    )

    if len(distinct_timestamps) < 3:
        raise ValueError(
            f"Need at least three distinct {timestamp_column} values for "
            f"train/validation/test time splitting"
        )

    timestamp_count = len(distinct_timestamps)
    train_count = max(1, min(int(timestamp_count * 0.70), timestamp_count - 2))
    validation_count = max(
        train_count + 1,
        min(int(timestamp_count * 0.85), timestamp_count - 1),
    )

    train_cutoff = distinct_timestamps[train_count - 1]
    validation_cutoff = distinct_timestamps[validation_count - 1]

    group_split = pd.Series(index=group_times.index, dtype="object")
    group_split.loc[group_times <= train_cutoff] = "train"
    group_split.loc[
        (group_times > train_cutoff)
        & (group_times <= validation_cutoff)
    ] = "validation"
    group_split.loc[group_times > validation_cutoff] = "test"

    row_split = group_keys.map(group_split)

    if row_split.isna().any():
        raise ValueError(
            "Some rows could not be assigned to a split. "
            f"Check missing {timestamp_column} values and order IDs."
        )

    cutoffs = {
        "train_through": pd.Timestamp(train_cutoff).isoformat(),
        "validation_through": pd.Timestamp(validation_cutoff).isoformat(),
        "test_after": pd.Timestamp(validation_cutoff).isoformat(),
    }

    return row_split.rename(split_column), cutoffs

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataco(RAW_PATH)
    clean_df, cleaning_report = clean_dataco(raw_df)

    delivery_status = (
        clean_df["Delivery Status"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )
    """
    Remove 7,754 Canceled Shipments
    """

    canceled_mask = delivery_status.eq("shipping canceled").fillna(False)
    canceled_rows = int(canceled_mask.sum())
    clean_df = clean_df.loc[~canceled_mask].copy()
    

    target_df, target_report = build_dataco_targets(clean_df)

    dispatch_valid = clean_df[DISPATCH_COLUMN].notna()
    target_valid = target_df["delay_days"].notna()
    usable = dispatch_valid & target_valid

    exclude_rows = {
        "missing_or_invalid_dispatch_timestamp": int((~dispatch_valid).sum()),
        "canceled_shipping_rows": canceled_rows,
        "missing_target_component": int(
            (dispatch_valid & ~target_valid).sum()
        ),
        "usable_rows": int(usable.sum()),
    }

    clean_df = clean_df.loc[usable].copy()
    target_df = target_df.loc[usable].copy()

    features, metadata, groups = build_dataco_features(clean_df)
    dispatch_split, dispatch_cutoffs = make_grouped_time_split(
        metadata,
        timestamp_column="dispatch_timestamp",
        split_column="split",
    )
    order_split, order_cutoffs = make_grouped_time_split(
        metadata,
        timestamp_column="order_timestamp",
        split_column="order_time_split",
    )

    modeling_table = pd.concat(
        [
            features,
            target_df[TARGET_COLUMNS],
            metadata,
            dispatch_split,
            order_split,
        ],
        axis=1,
    )

    # Safety checks: the outcome-derived fields must never appear as features.
    forbidden_features = {
        "Days for shipping (real)",
        "Late_delivery_risk",
        "Delivery Status",
        "Order Status",
    }

    accidental = forbidden_features.intersection(features.columns)
    if accidental:
        raise ValueError(
            f"Outcome/leakage fields found in features: {sorted(accidental)}"
        )

    output_path = OUTPUT_DIR / "dataco_modeling_table.csv"
    quality_path = OUTPUT_DIR / "data_quality_report.json"
    manifest_path = OUTPUT_DIR / "run_manifest.json"

    modeling_table.to_csv(output_path, index=False)

    quality_report = {
        "cleaning": cleaning_report,
        "targets": target_report,
        "row_filtering": exclude_rows,
        "dispatch_split_counts": {
            str(name): int(count)
            for name, count in dispatch_split.value_counts().items()
        },
        "order_time_split_counts": {
            str(name): int(count)
            for name, count in order_split.value_counts().items()
        },
        "dispatch_split_cutoffs": dispatch_cutoffs,
        "order_time_split_cutoffs": order_cutoffs,
    }

    manifest = {
        "dataset": "DataCo",
        "source_file": str(RAW_PATH.relative_to(REPO_ROOT)),
        "source_sha256": sha256_file(RAW_PATH),
        "encoding": "latin-1",
        "prediction_times": ["order placement", "shipment dispatch"],
        "target_definitions": {
            "is_late": (
                "1 when Days for shipping (real) > "
                "Days for shipment (scheduled); otherwise 0"
            ),
            "delay_days": (
                "Days for shipping (real) - Days for shipment (scheduled)"
            ),
            "sample_eligibility": {
                "excluded_delivery_status": ["Shipping canceled"],
                "reason": "Canceled Shipments have no arrival outcome.",
            },
        },
        "feature_groups": groups,
        "metadata_columns": metadata.columns.tolist(),
        "split_strategy": (
            "separate chronological order-time and dispatch-time splits, "
            "each grouped by Order Id"
        ),
        "dispatch_split_cutoffs": dispatch_cutoffs,
        "order_time_split_cutoffs": order_cutoffs,
        "python_version": platform.python_version(),
        "pandas_version": package_version("pandas"),
        "scikit_learn_version": package_version("scikit-learn"),
        "output_file": str(output_path.relative_to(REPO_ROOT)),
    }

    quality_path.write_text(
        json.dumps(quality_report, indent=2, default=str),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"Saved modeling table: {output_path}")
    print(f"Saved quality report: {quality_path}")
    print(f"Saved run manifest: {manifest_path}")
    print("Dispatch-time split:")
    print(modeling_table["split"].value_counts().to_string())
    print("Order-time split:")
    print(modeling_table["order_time_split"].value_counts().to_string())


if __name__ == "__main__":
    main()
