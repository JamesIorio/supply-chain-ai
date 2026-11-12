from __future__ import annotations

import pandas as pd

FORBIDDEN_FEATURES = {
    "is_late",
    "delay_days",
    "Days for shipping (real)",
    "Late_delivery_risk",
    "Delivery Status",
    "Order Status",
    "order_id",
    "Order Id",
    "source_row_id",
    "_source_row_id",
    "split",
    "dispatch_timestamp",
    "dispatch_timestamp_utc",
    "observation_timestamp",
    "order date (DateOrders)",
    "order_timestamp",
    "order_time_split",
    "Shipping date (DateOrders)",
    "location_timezone",
    "time_conversion_status",
    "station_id",
    "latitude",
    "longitude",
    "Latitude",
    "Longitude",
}

def validate_split_table(df: pd.DataFrame, split_column: str = "split") -> None:
    """Check required modeling columns and saved split integrity."""
    required = {split_column, "is_late", "delay_days", "source_row_id"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Modeling table is missing required columns: {missing}")

    if df["source_row_id"].isna().any():
        raise ValueError("source_row_id contains missing values.")
    if df["source_row_id"].duplicated().any():
        raise ValueError("source_row_id must uniquely identify each row.")

    expected_splits = {"train", "validation", "test"}
    actual_splits = set(df[split_column].dropna().astype(str))
    if actual_splits != expected_splits:
        raise ValueError(f"Expected split values {expected_splits}, found {actual_splits}.")

    order_split_counts = (
        df.dropna(subset=["order_id"])
        .groupby("order_id", dropna=False)[split_column]
        .nunique()
    )
    if (order_split_counts > 1).any():
        raise ValueError("At least one order_id appears in multiple splits.")

    target_values = set(pd.to_numeric(df["is_late"], errors="raise").unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"is_late must be binary; found {target_values}.")

def validate_feature_columns(
        feature_columns: list[str],
        available_columns: set[str],
) -> None:
    """Reject missing, duplicate, or explicitly forbidden model inputs."""
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature allowlist contains duplicate column names.")

    missing = sorted(set(feature_columns) - available_columns)
    if missing:
        raise ValueError(f"Selected feature columns are missing: {missing}")

    forbidden_normalized = {name.casefold() for name in FORBIDDEN_FEATURES}
    forbidden_selected = [
        name for name in feature_columns
        if name.casefold() in forbidden_normalized
    ]

    if forbidden_selected:
        raise ValueError(f"Forbidden predictor columns were selected: {forbidden_selected}")

    if not feature_columns:
        raise ValueError("Feature allowlist is empty.")
